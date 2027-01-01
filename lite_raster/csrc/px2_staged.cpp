// Submit private PX2 rendering and its RGB loss through the shared CUDA entry points.
#include "px2_raster_host.h"

#include <atomic>

#include "target_prefetch.h"

extern "C" int sh32_colors(void**, void*, int, int, int, int, int, cudaStream_t);
extern "C" int joint_loss(float**, int, int, int, float, float, bool, cudaStream_t);
extern "C" int joint_loss_px2_adjoint(float**, int, int, int, float, float, float, cudaStream_t);

namespace {
using Optional = std::optional<Tensor>;

struct Replay {
    TargetPrefetch prefetch;
    c10::cuda::CUDAStream stream;
    Tensor xy, conic, opacity, pair_ids;
    Optional colors, background;
    std::vector<Tensor> saved;
    std::array<Tensor, 5> loss_inputs;
    float weight = 0.0f;
    float lambda_l2 = 0.0f;
    std::shared_ptr<FixedArena> arena;
    std::shared_ptr<int> lease;
    std::atomic<bool> consumed{false};

    explicit Replay(c10::cuda::CUDAStream stream_) : stream(stream_) {}
};

float *ptr(const Tensor& t) {
    return t.defined() ? t.data_ptr<float>() : nullptr;
}

std::vector<Tensor> make_loss(Replay& cache, const Tensor& pixels, const Tensor& target,
                              float weight, float lambda_l2) {
    TORCH_CHECK(target.device() == pixels.device() && target.sizes() == pixels.sizes() &&
                (target.scalar_type() == at::kFloat || target.scalar_type() == at::kByte) && target.is_contiguous(),
                "Direct loss expects a matching contiguous float or byte image");
    const int h = pixels.size(2), w = pixels.size(3), c = 3 * pixels.size(0);
    TORCH_CHECK(c <= 65535 && (h - 1) / 16 + 1 <= 65535 && pixels.numel() < INT_MAX,
                "Direct loss image exceeds the existing CUDA limits");
    cache.loss_inputs[0] = pixels.view({c, h, w});
    cache.loss_inputs[1] = target.view({c, h, w});
    for (size_t i = 2; i < cache.loss_inputs.size(); ++i)
        cache.loss_inputs[i] = reserve_fixed(cache.arena.get(), Workspace(LossDerivative0 + i - 2),
                                             {c, h, w}, pixels.options());
    cache.weight = weight;
    cache.lambda_l2 = lambda_l2;
    const auto tiles = reserve_fixed(cache.arena.get(), LossTiles,
                                     {c, (h + 15) / 16, (w + 15) / 16, 2}, pixels.options());
    std::vector<Tensor> metrics{at::empty({}, pixels.options()), at::empty({}, pixels.options()),
                                at::empty({}, pixels.options())};
    float *args[]{ptr(cache.loss_inputs[0]), static_cast<float*>(cache.loss_inputs[1].data_ptr()),
                  ptr(cache.loss_inputs[2]), ptr(cache.loss_inputs[3]), ptr(cache.loss_inputs[4]),
                  ptr(tiles), ptr(metrics[0]), ptr(metrics[1]), ptr(metrics[2]), nullptr};
    auto loss = target.scalar_type() == at::kByte ? joint_loss_u8 : joint_loss;
    check(loss(args, h, w, c, weight, lambda_l2, false, cache.stream.stream()));
    return metrics;
}

std::tuple<Tensor, Tensor, Tensor, Tensor, std::vector<Tensor>, std::shared_ptr<Replay>, bool> render_cached(
    const Tensor& xy, const Tensor& conic, const Tensor& opacity, const Tensor& radii,
    const Tensor& directions, const Tensor& dc, const Tensor& sh32_values, const Tensor& rows,
    const Tensor& offsets, const Tensor& pair_ids, const Optional& background,
    int width, int height, int tile_height, int degree, int capacity, bool packed_splats,
    bool return_hit, const Optional& target, float weight, float lambda_l2,
    const std::shared_ptr<FixedArena>& arena,
    const TargetPrefetch::Args& prefetch) {
    c10::cuda::CUDAGuard guard(xy.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(xy.get_device());
    const int64_t cameras = xy.size(0), n = xy.size(1);
    TORCH_CHECK(cameras > 0 && n <= INT_MAX && cameras*n <= INT_MAX, "Invalid projected dimensions");
    TORCH_CHECK(xy.sizes() == at::IntArrayRef({cameras, n, 2}) &&
                directions.sizes() == at::IntArrayRef({cameras, n, 3}) &&
                conic.sizes() == directions.sizes() &&
                radii.sizes() == at::IntArrayRef({cameras, n}) && opacity.sizes() == radii.sizes() &&
                rows.sizes() == at::IntArrayRef({n}), "Incompatible stage inputs");
    for (const auto& tensor : {xy, conic, opacity, directions, dc, radii, sh32_values, rows, offsets, pair_ids}) {
        TORCH_CHECK(tensor.device() == xy.device() && tensor.is_contiguous(),
                    "Stage tensors must be contiguous and reside on the same device");
    }
    TORCH_CHECK(radii.scalar_type() == at::kInt && rows.scalar_type() == at::kLong &&
                offsets.scalar_type() == at::kInt && pair_ids.scalar_type() == at::kInt &&
                sh32_values.scalar_type() == at::kByte, "Incompatible stage index or SH data type");

    const auto visible = packed_splats ? at::empty_like(radii, radii.options().dtype(at::kBool)) : radii.gt(0);
    const auto gate = at::empty_like(radii, radii.options().dtype(at::kByte));
    Optional colors, splats;
    if (packed_splats)
        splats = at::empty({cameras, n, int64_t(sizeof(Px2Splat))}, radii.options().dtype(at::kByte));
    else
        colors = at::empty_like(directions);
    void *args[]{directions.data_ptr(), dc.data_ptr(), nullptr, visible.data_ptr(),
                 colors ? colors->data_ptr() : nullptr, gate.data_ptr(), rows.data_ptr(),
                 packed_splats ? xy.data_ptr() : nullptr, packed_splats ? conic.data_ptr() : nullptr,
                 packed_splats ? opacity.data_ptr() : nullptr,
                 splats ? splats->data_ptr() : nullptr, packed_splats ? radii.data_ptr() : nullptr};
    check(sh32_colors(args, sh32_values.data_ptr(), int(n), degree, capacity, int(cameras),
                       packed_splats ? 3 : 0, stream.stream()));
    if (packed_splats) {
        visible.unsafeGetTensorImpl()->bump_version();
        splats->unsafeGetTensorImpl()->bump_version();
    }
    auto cache = std::make_shared<Replay>(stream);
    if (arena) {
        cache->lease = arena->acquire(stream);
        if (cache->lease) cache->arena = arena;
    }
    cache->prefetch.args = prefetch;
    check(cache->prefetch.submit());
    auto [image, alpha, hit, saved] = render(xy, conic, opacity, colors, background, offsets, pair_ids,
                                             width, height, tile_height, return_hit, true, splats,
                                             cache->arena.get(), /*order_tiles=*/true);
    cache->xy = xy;
    cache->conic = conic;
    cache->opacity = opacity;
    cache->pair_ids = pair_ids;
    cache->colors = colors;
    cache->background = background;
    cache->saved = std::move(saved);
    check(cache->prefetch.wait(stream.stream()));
    auto metrics = target ? make_loss(*cache, image, *target, weight, lambda_l2) : std::vector<Tensor>{};
    bool reused_arena = static_cast<bool>(cache->arena);
    return {image, hit, visible, gate, std::move(metrics), std::move(cache), reused_arena};
}

std::vector<Tensor> backward_cached(const std::shared_ptr<Replay>& cache, const Optional& grad_image,
                                    const Optional& grad_loss, bool absgrad, bool pack_loss, const Optional& scratch = {}) {
    c10::cuda::CUDAGuard guard(cache->xy.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(cache->xy.get_device());
    TORCH_CHECK(stream == cache->stream, "Replay must be consumed on its rendering CUDA stream");
    TORCH_CHECK(grad_image.has_value() != grad_loss.has_value(), "Provide exactly one RGB or loss adjoint");
    if (grad_loss)
        TORCH_CHECK(cache->loss_inputs[0].defined() && grad_loss->device() == cache->xy.device() &&
                    grad_loss->scalar_type() == at::kFloat && grad_loss->numel() == 1,
                    "Loss gradient requires the direct 11x11 loss and a scalar on the rendering device");
    const auto& image = cache->saved[Image];
    if (grad_image)
        TORCH_CHECK(grad_image->device() == image.device() && grad_image->sizes() == image.sizes() &&
                    grad_image->scalar_type() == at::kFloat, "Invalid raw RGB gradient");
    TORCH_CHECK(!cache->consumed.exchange(true), "PX2 replay was already consumed");
    // Same-stream ordering covers CUDA work enqueued before this local lease is released.
    auto lease = std::move(cache->lease);
    Optional rgb, packed, inverse;
    if (grad_image) {
        rgb = grad_image->contiguous();
    } else {
        const int cameras = image.size(0), c = 3 * cameras, h = image.size(2), w = image.size(3);
        const auto& p = cache->loss_inputs;
        const bool bytes = p[1].scalar_type() == at::kByte;
        auto* target = static_cast<float*>(p[1].data_ptr());
        if (pack_loss) {
            packed = reserve_fixed(cache->arena.get(), PackedGradient,
                                   {cameras, 3, px2_rows(h), w, 2}, image.options().dtype(at::kHalf));
            inverse = reserve_fixed(cache->arena.get(), GradientInverse, {}, image.options());
            // Exactly the same scaling as loss._JointLoss.px2_adjoint.
            float scale = 1.0f;
            const auto count = int64_t(h) * w;
            for (int64_t value = count; value > 1; value >>= 1) scale *= 2.0f;
            float *args[]{ptr(p[0]), target, ptr(p[2]), ptr(p[3]), ptr(p[4]), ptr(*grad_loss),
                          reinterpret_cast<float*>(packed->data_ptr()), ptr(*inverse)};
            check((bytes ? joint_loss_px2_adjoint_u8 : joint_loss_px2_adjoint)(args, h, w, c, cache->weight, cache->lambda_l2,
                                        scale, stream.stream()));
        } else {
            rgb = reserve_fixed(cache->arena.get(), LossGradient, image.sizes(), image.options());
            float *args[]{ptr(p[0]), target, ptr(p[2]), ptr(p[3]), ptr(p[4]),
                          ptr(*grad_loss), nullptr, nullptr, ptr(*rgb), nullptr};
            check((bytes ? joint_loss_u8 : joint_loss)(args, h, w, c, cache->weight, cache->lambda_l2, true, stream.stream()));
        }
    }
    if (grad_loss) check(cache->prefetch.release());
    auto gradients = adjoint(cache->xy, cache->conic, cache->opacity, cache->colors, cache->background,
                              cache->pair_ids, cache->saved, rgb, {}, absgrad, false, false, -1.0, packed, inverse, scratch, cache->arena.get());
    cache->saved.clear();
    cache->loss_inputs = {};
    return gradients;
}

}  // namespace

PYBIND11_MODULE(_lite_raster_px2_staged, m) {
    m.attr("supports_byte_targets") = true;
    pybind11::class_<FixedArena, std::shared_ptr<FixedArena>>(m, "FixedArena", pybind11::module_local()).def(pybind11::init<>());
    pybind11::class_<Replay, std::shared_ptr<Replay>>(m, "Replay", pybind11::module_local());
    m.def("render_cached", &render_cached,
          pybind11::arg("xy"), pybind11::arg("conic"), pybind11::arg("opacity"), pybind11::arg("radii"),
          pybind11::arg("directions"), pybind11::arg("dc"), pybind11::arg("sh32_values"), pybind11::arg("rows"),
          pybind11::arg("offsets"), pybind11::arg("pair_ids"), pybind11::arg("background"), pybind11::arg("width"),
          pybind11::arg("height"), pybind11::arg("tile_height"), pybind11::arg("degree"), pybind11::arg("capacity"),
          pybind11::arg("packed_splats"), pybind11::arg("return_hit"), pybind11::arg("target"), pybind11::arg("weight"),
          pybind11::arg("lambda_l2"), pybind11::arg("arena"),
          pybind11::arg("prefetch") = TargetPrefetch::Args{},
          pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("backward_cached", &backward_cached, pybind11::call_guard<pybind11::gil_scoped_release>());
}
