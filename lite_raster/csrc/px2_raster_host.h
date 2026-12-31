#pragma once

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <climits>
#include <vector>
#include <array>
#include <memory>
#include <mutex>

#include "px2_bridge.h"

namespace {
using at::Tensor;
using namespace lite_raster::px2;

void check(int status) {
    TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(static_cast<cudaError_t>(status)));
}

enum Workspace {
    Ranges, Plan, TileBuckets, BucketTile, BucketOrder, Image, Contributors, FullLast,
    MaxLast, Checkpoints, Transmittance, Splats, PlanScratch, OrderedTiles,
    LossDerivative0, LossDerivative1, LossDerivative2, LossTiles,
    PackedGradient, GradientInverse, LossGradient, WorkCounter, WorkspaceSize,
};

struct FixedArena {
    std::array<Tensor, WorkspaceSize> slots;
    std::optional<c10::cuda::CUDAStream> owner;
    std::weak_ptr<int> in_flight;
    std::mutex mutex;

    std::shared_ptr<int> acquire(c10::cuda::CUDAStream stream) {
        std::lock_guard<std::mutex> lock(mutex);
        if ((owner && *owner != stream) || !in_flight.expired()) return {};
        owner = stream;
        auto lease = std::make_shared<int>(0);
        in_flight = lease;
        return lease;
    }
};

Tensor reserve_fixed(FixedArena* arena, Workspace slot, at::IntArrayRef sizes, at::TensorOptions options) {
    if (!arena) return at::empty(sizes, options);
    auto& buffer = arena->slots[slot];
    if (!buffer.defined() || buffer.sizes() != sizes) buffer = at::empty(sizes, options);
    return buffer;
}

template<class Args>
void bind_inputs(Args& a, const Tensor& xy, const Tensor& conics, const Tensor& opacity,
                 const std::optional<Tensor>& colors, const std::optional<Tensor>& bg, const Tensor& ids, int width, int height) {
    a.cameras = xy.size(0);
    a.n_per_cam = xy.size(1);
    a.W = width;
    a.H = height;
    a.tw = (width - 1) / kTileW + 1;
    a.th = (height - 1) / kTileH + 1;
    a.pixel_offset = .5f;
    a.xy = reinterpret_cast<const float2*>(xy.data_ptr<float>());
    a.conics = conics.data_ptr<float>();
    a.colors = colors ? colors->data_ptr<float>() : nullptr;
    a.opacities = opacity.data_ptr<float>();
    a.bg_color = bg ? bg->data_ptr<float>() : nullptr;
    a.pair_ids = ids.data_ptr<int>();
}

std::tuple<Tensor, Tensor, Tensor, std::vector<Tensor>> render(
    const Tensor& xy, const Tensor& conics, const Tensor& opacity, const std::optional<Tensor>& colors,
    const std::optional<Tensor>& bg, const Tensor& offsets, const Tensor& ids,
    int width, int height, int source_tile_height, bool return_hit, bool rgb_only,
    const std::optional<Tensor>& splats, FixedArena* arena = nullptr, bool order_tiles = false) {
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
    std::vector<Tensor> saved(Splats + 1);
    saved[Splats]=at::empty({0},i32);
    if (splats) {
        TORCH_CHECK(splats->sizes()==at::IntArrayRef({a.cameras,a.n_per_cam,int64_t(sizeof(Px2Splat))}) &&
                    splats->scalar_type()==at::kByte && splats->is_contiguous() && splats->device()==xy.device() &&
                    reinterpret_cast<uintptr_t>(splats->data_ptr())%alignof(Px2Splat)==0,
                    "Invalid packed PX2 splats");
        saved[Splats]=*splats;
        a.splats=reinterpret_cast<const Px2Splat*>(splats->data_ptr());
    }
    TORCH_CHECK(colors || splats, "PX2 requires either RGB colors or packed splats");
    saved[Ranges] = reserve_fixed(arena, Ranges, {tiles, 2}, i32);
    saved[Plan] = reserve_fixed(arena, Plan, {sizeof(BucketPlan) / sizeof(uint32_t)}, i32);
    saved[TileBuckets] = reserve_fixed(arena, TileBuckets, {tiles + 1}, i32);
    saved[BucketTile] = at::empty({buckets}, i32);
    saved[BucketOrder] = reserve_fixed(arena, BucketOrder, {8192}, i32);
    saved[Image] = at::empty({a.cameras, 3, height, width}, xy.options());
    saved[Contributors] = reserve_fixed(arena, Contributors, {a.cameras, rows, width, 2}, i32);
    saved[FullLast] = reserve_fixed(arena, FullLast, saved[Contributors].sizes(), i32);
    saved[MaxLast] = reserve_fixed(arena, MaxLast, {tiles}, i32);
    saved[Checkpoints] = at::empty({buckets, kTilePixels, 2}, i32);
    Tensor alpha;
    saved[Transmittance]=at::empty({0},xy.options());
    if (!rgb_only) {
        saved[Transmittance] = at::empty({a.cameras, 1, height, width}, xy.options());
        alpha = at::empty_like(saved[Transmittance]);
    }
    Tensor hit = return_hit ? at::zeros({a.cameras, a.n_per_cam}, i32) : Tensor();
    auto scratch = reserve_fixed(arena, PlanScratch, {int64_t(parallel_plan_blocks(int(tiles))) + 1},
                                 xy.options().dtype(at::kLong));

    auto ranges = reinterpret_cast<uint2*>(saved[Ranges].data_ptr<int>());
    a.tile_ranges = ranges;
    a.plan = reinterpret_cast<BucketPlan*>(saved[Plan].data_ptr<int>());
    a.tile_bucket_off = reinterpret_cast<uint32_t*>(saved[TileBuckets].data_ptr<int>());
    a.bucket_to_tile = reinterpret_cast<uint32_t*>(saved[BucketTile].data_ptr<int>());
    a.bucket_order = reinterpret_cast<uint32_t*>(saved[BucketOrder].data_ptr<int>());
    a.max_buckets = int(buckets);
    a.rgb_image = saved[Image].data_ptr<float>();
    a.alpha_image = !rgb_only ? alpha.data_ptr<float>() : nullptr;
    a.transmittance = !rgb_only ? saved[Transmittance].data_ptr<float>() : nullptr;
    a.n_contrib = reinterpret_cast<uint32_t*>(saved[Contributors].data_ptr<int>());
    a.last_full = reinterpret_cast<uint32_t*>(saved[FullLast].data_ptr<int>());
    a.max_contrib = reinterpret_cast<uint32_t*>(saved[MaxLast].data_ptr<int>());
    a.checkpoints = reinterpret_cast<uint2*>(saved[Checkpoints].data_ptr<int>());
    a.hit = return_hit ? hit.data_ptr<int>() : nullptr;

    check(offsets_to_ranges(offsets.data_ptr<int>(), ranges, a.cameras, a.tw, a.th, offsets.size(1),
                            source_tile_height, ids.numel(), stream));
    check(px2_plan_parallel(&a, nullptr, int(pairs), false, reinterpret_cast<uint64_t*>(scratch.data_ptr<int64_t>()), stream));
    Tensor tile_order;
    if (order_tiles && a.cameras == 1 && tiles <= 8192 && pairs >= 2000000) {
        tile_order = reserve_fixed(arena, OrderedTiles, {tiles + 1}, i32);
        auto* order = reinterpret_cast<uint32_t*>(tile_order.data_ptr<int>());
        check(px2_sort_training_tiles(a.tile_ranges, order, tiles, stream));
        a.tile_order = order;
        a.tile_order_read = tile_order.data_ptr<int>() + tiles;
    }
    check(px2_forward_only(&a, false, stream));
    check(px2_reorder_and_clear_work(&a, nullptr, stream));
    return {saved[Image], alpha, return_hit ? hit.ne(0) : Tensor(), std::move(saved)};
}

std::vector<Tensor> adjoint(const Tensor& xy, const Tensor& conics, const Tensor& opacity, const std::optional<Tensor>& colors,
                            const std::optional<Tensor>& bg, const Tensor& ids, const std::vector<Tensor>& saved,
                            const std::optional<Tensor>& rgb, const std::optional<Tensor>& alpha, bool absgrad,
                            bool moments, bool background_gradient, double frequency_threshold = -1.,
                            const std::optional<Tensor>& rgb_packed = {}, const std::optional<Tensor>& rgb_inverse = {},
                            const std::optional<Tensor>& private_gradients = {}, FixedArena* arena = nullptr) {
    c10::cuda::CUDAGuard guard(xy.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    const auto& image = saved.at(Image);
    const int width = image.size(3), height = image.size(2);
    Px2BackwardArgs a{};
    bind_inputs(a, xy, conics, opacity, colors, bg, ids, width, height);
    if (saved[Splats].numel()) a.splats=reinterpret_cast<const Px2Splat*>(saved[Splats].data_ptr());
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

    TORCH_CHECK(!rgb_packed || (!rgb && !alpha && !background_gradient && rgb_inverse &&
                rgb_inverse->device()==xy.device() && rgb_inverse->scalar_type()==at::kFloat &&
                rgb_inverse->numel()==1 && rgb_packed->device()==xy.device() && rgb_packed->is_contiguous() &&
                rgb_packed->scalar_type()==at::kHalf &&
                rgb_packed->sizes()==at::IntArrayRef({a.cameras,3,px2_rows(height),width,2})),
                "Unexpected packed PX2 RGB adjoint");
    const int64_t rows=int64_t(a.cameras)*a.n_per_cam;
    Tensor storage, dxy;
    int64_t private_start=0;
    if (private_gradients) {
        TORCH_CHECK(private_gradients->is_contiguous() && private_gradients->numel()==7*rows &&
                    private_gradients->scalar_type()==at::kFloat && private_gradients->device()==xy.device(),
                    "Unexpected PX2 private gradient workspace");
        // XY is observable by density hooks and must never alias reused storage.
        dxy=at::zeros_like(xy);
        storage=*private_gradients;
    } else {
        storage=at::zeros({9*rows},xy.options());
        dxy=storage.narrow(0,0,2*rows).view(xy.sizes());
        private_start=2*rows;
    }
    Tensor dc=storage.narrow(0,private_start,3*rows).view(conics.sizes());
    Tensor dop=storage.narrow(0,private_start+3*rows,rows).view(opacity.sizes());
    Tensor dcolor=storage.narrow(0,private_start+4*rows,3*rows).view({a.cameras,a.n_per_cam,3});
    Tensor dbg, absolute, position_moments;
    if (background_gradient) {
        const auto& transmittance = saved.at(Transmittance);
        TORCH_CHECK(transmittance.numel(),"PX2 background gradient requires forward transmittance");
        dbg = rgb ? (*rgb * transmittance).sum({2, 3}) : at::zeros_like(*bg);
    }
    if (absgrad) absolute = at::zeros_like(xy);
    if (moments) position_moments = at::zeros({xy.size(0), xy.size(1), 6}, xy.options());
    a.d_xy = dxy.data_ptr<float>();
    a.d_conic = dc.data_ptr<float>();
    a.d_opacity = dop.data_ptr<float>();
    a.d_color = dcolor.data_ptr<float>();
    a.d_absgrad = absolute.defined() ? absolute.data_ptr<float>() : nullptr;
    a.d_moments = position_moments.defined() ? position_moments.data_ptr<float>() : nullptr;

    Tensor frequency_hit, frequency_gradient, frequency_inverse_scale;
    const bool frequency = frequency_threshold >= 0.;
    if (frequency) {
        TORCH_CHECK(absgrad && !moments && (rgb || rgb_packed),
                    "PX2 frequency observations require RGB and absolute gradients");
        frequency_hit = at::zeros_like(opacity);
        a.freq_max_t = frequency_hit.data_ptr<float>();
        a.max_t_threshold = static_cast<float>(frequency_threshold);
    }
    if (rgb_packed) {
        auto work = reserve_fixed(arena, WorkCounter, {1}, xy.options().dtype(at::kInt));
        a.dL_dpx2 = reinterpret_cast<const __half2*>(rgb_packed->data_ptr<at::Half>());
        a.work_counter = reinterpret_cast<uint32_t*>(work.data_ptr<int>());
        a.device_inv_grad_scale = rgb_inverse->data_ptr<float>();
        check(px2_backward(&a, absgrad, moments, frequency, bg.has_value(), 0, stream));
        if (frequency) {
            frequency_gradient = *rgb_packed;
            frequency_inverse_scale = *rgb_inverse;
        }
    } else if (rgb || alpha) {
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
        check(px2_backward(&a, absgrad, moments, frequency, bg.has_value(), 0, stream));
        if (frequency) {
            frequency_gradient = std::move(packed);
            frequency_inverse_scale = std::move(inverse_scale);
        }
    }
    std::vector<Tensor> result{dxy, dc, dop, dcolor, dbg, absolute, position_moments};
    if (frequency) {
        result.insert(result.end(), {frequency_hit, frequency_gradient, frequency_inverse_scale});
    }
    return result;
}

}  // namespace
