#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <climits>
#include <vector>

#include "px2_bridge.h"

namespace {
using at::Tensor;
using namespace lite_raster::px2;

void check(int status) {
    TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(static_cast<cudaError_t>(status)));
}

enum Workspace {
    Ranges, Plan, TileBuckets, BucketTile, BucketOrder, Image, Contributors, FullLast,
    MaxLast, Checkpoints, Transmittance, WorkspaceSize,
};

template<class Args>
void bind_inputs(Args& a, const Tensor& xy, const Tensor& conics, const Tensor& opacity,
                 const Tensor& colors, const std::optional<Tensor>& bg, const Tensor& ids, int width, int height) {
    a.cameras = xy.size(0);
    a.n_per_cam = xy.size(1);
    a.W = width;
    a.H = height;
    a.tw = (width - 1) / kTileW + 1;
    a.th = (height - 1) / kTileH + 1;
    a.pixel_offset = .5f;
    a.xy = reinterpret_cast<const float2*>(xy.data_ptr<float>());
    a.conics = conics.data_ptr<float>();
    a.colors = colors.data_ptr<float>();
    a.opacities = opacity.data_ptr<float>();
    a.bg_color = bg ? bg->data_ptr<float>() : nullptr;
    a.pair_ids = ids.data_ptr<int>();
}

std::tuple<Tensor, Tensor, Tensor, std::vector<Tensor>> render(
    const Tensor& xy, const Tensor& conics, const Tensor& opacity, const Tensor& colors,
    const std::optional<Tensor>& bg, const Tensor& offsets, const Tensor& ids,
    int width, int height, int source_tile_height, bool return_hit) {
    c10::cuda::CUDAGuard guard(xy.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    Px2ForwardArgs a{};
    bind_inputs(a, xy, conics, opacity, colors, bg, ids, width, height);
    a.alpha_cap = kMaxAlpha;
    const int64_t tiles = int64_t(a.cameras) * a.tw * a.th;
    const int64_t pairs = ids.numel() * (source_tile_height / kTileH);
    TORCH_CHECK(tiles < INT_MAX && pairs < INT_MAX, "PX2 list exceeds its CUDA indexing limits");
    // Use the same selector as the GPU plan. Every nonempty tile can round
    // up by at most bucket_length - 1, including duplicated source tiles.
    const int bucket_length = 1 << bucket_shift_for(int(tiles), int(pairs));
    const int64_t buckets = std::max<int64_t>(1, (pairs + (bucket_length - 1) * std::min(tiles, pairs)) / bucket_length);
    TORCH_CHECK(buckets * kTilePixels < (int64_t{1} << 32), "PX2 checkpoints exceed CUDA indexing limits");
    const int64_t rows = px2_rows(height);
    TORCH_CHECK(int64_t(a.cameras) * 3 * height * width < INT_MAX,
                "PX2 image exceeds its CUDA indexing limits");
    auto i32 = xy.options().dtype(at::kInt);
    std::vector<Tensor> saved(WorkspaceSize);
    saved[Ranges] = at::empty({tiles, 2}, i32);
    saved[Plan] = at::empty({sizeof(BucketPlan) / sizeof(uint32_t)}, i32);
    saved[TileBuckets] = at::empty({tiles + 1}, i32);
    saved[BucketTile] = at::empty({buckets}, i32);
    saved[BucketOrder] = at::empty({8192}, i32);
    saved[Image] = at::empty({a.cameras, 3, height, width}, xy.options());
    saved[Contributors] = at::empty({a.cameras, rows, width, 2}, i32);
    saved[FullLast] = at::empty_like(saved[Contributors]);
    saved[MaxLast] = at::empty({tiles}, i32);
    saved[Checkpoints] = at::empty({buckets, kTilePixels, 2}, i32);
    saved[Transmittance] = at::empty({a.cameras, 1, height, width}, xy.options());
    Tensor alpha = at::empty_like(saved[Transmittance]);
    Tensor hit = return_hit ? at::zeros({a.cameras, a.n_per_cam}, i32) : Tensor();
    auto scratch = at::empty({int64_t(parallel_plan_blocks(int(tiles))) + 1}, xy.options().dtype(at::kLong));

    auto ranges = reinterpret_cast<uint2*>(saved[Ranges].data_ptr<int>());
    a.tile_ranges = ranges;
    a.plan = reinterpret_cast<BucketPlan*>(saved[Plan].data_ptr<int>());
    a.tile_bucket_off = reinterpret_cast<uint32_t*>(saved[TileBuckets].data_ptr<int>());
    a.bucket_to_tile = reinterpret_cast<uint32_t*>(saved[BucketTile].data_ptr<int>());
    a.bucket_order = reinterpret_cast<uint32_t*>(saved[BucketOrder].data_ptr<int>());
    a.max_buckets = int(buckets);
    a.rgb_image = saved[Image].data_ptr<float>();
    a.alpha_image = alpha.data_ptr<float>();
    a.transmittance = saved[Transmittance].data_ptr<float>();
    a.n_contrib = reinterpret_cast<uint32_t*>(saved[Contributors].data_ptr<int>());
    a.last_full = reinterpret_cast<uint32_t*>(saved[FullLast].data_ptr<int>());
    a.max_contrib = reinterpret_cast<uint32_t*>(saved[MaxLast].data_ptr<int>());
    a.checkpoints = reinterpret_cast<uint2*>(saved[Checkpoints].data_ptr<int>());
    a.hit = return_hit ? hit.data_ptr<int>() : nullptr;

    check(offsets_to_ranges(offsets.data_ptr<int>(), ranges, a.cameras, a.tw, a.th, offsets.size(1),
                            source_tile_height, ids.numel(), stream));
    check(px2_plan_parallel(&a, nullptr, int(pairs), false, reinterpret_cast<uint64_t*>(scratch.data_ptr<int64_t>()), stream));
    check(px2_forward_only(&a, false, stream));
    check(px2_reorder_and_clear_work(&a, nullptr, stream));
    return {saved[Image], alpha, return_hit ? hit.ne(0) : Tensor(), std::move(saved)};
}

std::vector<Tensor> adjoint(const Tensor& xy, const Tensor& conics, const Tensor& opacity, const Tensor& colors,
                            const std::optional<Tensor>& bg, const Tensor& ids, const std::vector<Tensor>& saved,
                            const std::optional<Tensor>& rgb, const std::optional<Tensor>& alpha, bool absgrad,
                            bool moments, bool background_gradient) {
    c10::cuda::CUDAGuard guard(xy.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    const auto& transmittance = saved.at(Transmittance);
    const int width = transmittance.size(3), height = transmittance.size(2);
    Px2BackwardArgs a{};
    bind_inputs(a, xy, conics, opacity, colors, bg, ids, width, height);
    a.tile_ranges = reinterpret_cast<const uint2*>(saved[Ranges].data_ptr<int>());
    a.plan = reinterpret_cast<const BucketPlan*>(saved[Plan].data_ptr<int>());
    a.tile_bucket_off = reinterpret_cast<const uint32_t*>(saved[TileBuckets].data_ptr<int>());
    a.bucket_to_tile = reinterpret_cast<const uint32_t*>(saved[BucketTile].data_ptr<int>());
    a.bucket_order = reinterpret_cast<const uint32_t*>(saved[BucketOrder].data_ptr<int>());
    a.rgb_image = saved[Image].data_ptr<float>();
    a.n_contrib = reinterpret_cast<const uint32_t*>(saved[Contributors].data_ptr<int>());
    a.last_full = reinterpret_cast<const uint32_t*>(saved[FullLast].data_ptr<int>());
    a.max_contrib = reinterpret_cast<const uint32_t*>(saved[MaxLast].data_ptr<int>());
    a.checkpoints = reinterpret_cast<const uint2*>(saved[Checkpoints].data_ptr<int>());

    Tensor dxy = at::zeros_like(xy), dc = at::zeros_like(conics), dop = at::zeros_like(opacity),
           dcolor = at::zeros_like(colors), dbg, absolute, position_moments;
    if (background_gradient) dbg = rgb ? (*rgb * transmittance).sum({2, 3}) : at::zeros_like(*bg);
    if (absgrad) absolute = at::zeros_like(xy);
    if (moments) position_moments = at::zeros({xy.size(0), xy.size(1), 6}, xy.options());
    a.d_xy = dxy.data_ptr<float>();
    a.d_conic = dc.data_ptr<float>();
    a.d_opacity = dop.data_ptr<float>();
    a.d_color = dcolor.data_ptr<float>();
    a.d_absgrad = absolute.defined() ? absolute.data_ptr<float>() : nullptr;
    a.d_moments = position_moments.defined() ? position_moments.data_ptr<float>() : nullptr;

    if (rgb || alpha) {
        const auto option = xy.options();
        auto maximum = rgb ? rgb->abs().max() : alpha->abs().max();
        if (rgb && alpha) maximum = at::maximum(maximum, alpha->abs().max());
        auto inverse_scale = at::empty({}, option);
        auto work = at::empty({1}, option.dtype(at::kInt));
        auto packed = at::empty({a.cameras, 3, px2_rows(height), width, 2}, option.dtype(at::kHalf));
        Tensor alpha_packed;
        if (alpha) alpha_packed = at::empty({a.cameras, px2_rows(height), width, 2}, option.dtype(at::kHalf));
        auto packed_ptr = reinterpret_cast<__half2*>(packed.data_ptr<at::Half>());
        auto alpha_ptr = alpha ? reinterpret_cast<__half2*>(alpha_packed.data_ptr<at::Half>()) : nullptr;
        a.dL_dpx2 = packed_ptr;
        a.dL_dalpha = alpha_ptr;
        a.work_counter = reinterpret_cast<uint32_t*>(work.data_ptr<int>());
        a.device_inv_grad_scale = inverse_scale.data_ptr<float>();
        check(pack_adjoint(rgb ? rgb->data_ptr<float>() : nullptr, alpha ? alpha->data_ptr<float>() : nullptr,
                           maximum.data_ptr<float>(), packed_ptr, alpha_ptr, inverse_scale.data_ptr<float>(),
                           a.cameras, width, height, stream));
        check(px2_backward(&a, absgrad, moments, false, bg.has_value(), 0, stream));
    }
    return {dxy, dc, dop, dcolor, dbg, absolute, position_moments};
}

}  // namespace

PYBIND11_MODULE(_lite_raster_px2_raster_host, m) {
    m.def("render", &render, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("adjoint", &adjoint, pybind11::call_guard<pybind11::gil_scoped_release>());
}
