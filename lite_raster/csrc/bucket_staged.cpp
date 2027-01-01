// Native grouped forward/loss/backward submission and reusable arena for Bucket RGB.
// Supports both lossless FP32 (half2=false, alpha_cap=0.999) and Half2 variants by
// dynamically dispatching to the exact cached bucket_rgb specialization via dlopen.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "bucket_api.cuh"

using at::Tensor;
using Optional = std::optional<Tensor>;

#include "target_prefetch.h"

extern "C" int sh32_colors(void**, void*, int, int, int, int, int, cudaStream_t);
extern "C" int joint_loss(float**, int, int, int, float, float, bool, cudaStream_t);

namespace {
inline void check(int status) {
    TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(static_cast<cudaError_t>(status)));
}
inline void* raw_ptr(const Tensor& t) {
    return t.defined() && t.numel() ? t.data_ptr() : nullptr;
}
inline float* fptr(const Tensor& t) {
    return static_cast<float*>(raw_ptr(t));
}
inline int* iptr(const Tensor& t) {
    return static_cast<int*>(raw_ptr(t));
}

using BucketLaunchFn = int(*)(const BucketArgs*, cudaStream_t, bool);

class LibCache {
    std::mutex mu_;
    std::unordered_map<std::string, BucketLaunchFn> libs_;
public:
    BucketLaunchFn get(const std::string& path) {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = libs_.find(path);
        if (it != libs_.end()) return it->second;
        void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        TORCH_CHECK(h != nullptr, "dlopen failed for ", path, ": ", dlerror());
        auto fn = reinterpret_cast<BucketLaunchFn>(dlsym(h, "bucket_launch"));
        TORCH_CHECK(fn != nullptr, "dlsym(bucket_launch) failed for ", path, ": ", dlerror());
        libs_[path] = fn;
        return fn;
    }
};

LibCache& lib_cache() {
    static LibCache c;
    return c;
}

enum Slot {
    kStates, kTasks, kOrder, kPacked, kColors, kImage, kLast, kTrans, kCounter,
    kLossD0, kLossD1, kLossD2, kLossTiles, kLossGrad, kFlatGrads, kAbsGrad, kSlotCount
};

struct BucketArena {
    std::array<Tensor, kSlotCount> slots;
    std::array<int64_t, kSlotCount> caps{};
    std::optional<c10::cuda::CUDAStream> owner;
    std::atomic<bool> in_flight{false};

    Tensor reserve_exact(Slot s, at::IntArrayRef sizes, at::TensorOptions opts) {
        auto& buf = slots[s];
        if (!buf.defined() || buf.sizes() != sizes || buf.scalar_type() != opts.dtype().toScalarType() ||
            buf.device() != opts.device()) {
            buf = at::empty(sizes, opts);
        }
        return buf;
    }

    Tensor reserve_grow(Slot s, int64_t need, at::TensorOptions opts) {
        auto& buf = slots[s];
        auto dt = opts.dtype().toScalarType();
        if (!buf.defined() || buf.scalar_type() != dt || buf.device() != opts.device() || caps[s] < need) {
            int64_t cap = std::max<int64_t>(need, caps[s] > 0 ? caps[s] + (caps[s] >> 1) : need);
            cap = ((cap + 4095) / 4096) * 4096;
            buf = at::empty({cap}, opts);
            caps[s] = cap;
        }
        return buf.narrow(0, 0, need);
    }

    void check_stream(c10::cuda::CUDAStream stream) {
        if (!owner) owner = stream;
        TORCH_CHECK(*owner == stream, "BucketArena must be used on its owner CUDA stream");
    }
};

struct Replay {
    TargetPrefetch prefetch;
    c10::cuda::CUDAStream stream;
    BucketLaunchFn launch = nullptr;
    int tile_w = 16, tile_h = 16;
    int bucket_size = 128;
    int width = 0, height = 0, cameras = 1, count = 0;
    int64_t rows = 0;
    bool return_hit = false;
    Tensor xy, conic, opacity, bg, offsets, ids, target;
    Tensor image, last, trans, states, tasks, order, packed, counter, hit;
    Tensor d0, d1, d2, tiles_loss;
    float weight = 0.f, lambda_l2 = 0.f;
    std::shared_ptr<BucketArena> arena;
    std::atomic<bool> consumed{false};

    explicit Replay(c10::cuda::CUDAStream s) : stream(s) {}
    ~Replay() {
        if (!consumed.load() && arena) arena->in_flight.store(false);
    }
};

void fill_bucket_args(BucketArgs& out, const Replay& r) {
    out = BucketArgs{};
    Args& a = out.raster;
    a.in[XY] = raw_ptr(r.xy);
    a.in[Conic] = raw_ptr(r.conic);
    a.in[Opacity] = raw_ptr(r.opacity);
    a.in[Background] = raw_ptr(r.bg);
    a.in[Offsets] = raw_ptr(r.offsets);
    a.in[Ids] = raw_ptr(r.ids);
    a.out[RGB] = raw_ptr(r.image);
    a.cache[Last] = raw_ptr(r.last);
    a.cache[Trans] = raw_ptr(r.trans);
    a.cache[Hit] = r.return_hit ? raw_ptr(r.hit) : nullptr;
    a.width = r.width;
    a.height = r.height;
    a.count = r.count;
    a.cameras = r.cameras;
    out.states = raw_ptr(r.states);
    out.tasks = iptr(r.tasks);
    out.packed = raw_ptr(r.packed);
    out.order = r.order.defined() && r.order.numel() ? iptr(r.order) : nullptr;
    out.counter = r.counter.defined() ? iptr(r.counter) : nullptr;
}

std::vector<Tensor> run_loss_fwd(Replay& r, float weight, float lambda_l2) {
    const int cameras = r.cameras, c = 3 * cameras, h = r.height, w = r.width;
    auto f = r.xy.options();
    r.d0 = r.arena->reserve_exact(kLossD0, {c, h, w}, f);
    r.d1 = r.arena->reserve_exact(kLossD1, {c, h, w}, f);
    r.d2 = r.arena->reserve_exact(kLossD2, {c, h, w}, f);
    r.tiles_loss = r.arena->reserve_exact(kLossTiles, {c, (h + 15) / 16, (w + 15) / 16, 2}, f);
    r.weight = weight;
    r.lambda_l2 = lambda_l2;
    Tensor v0 = at::empty({}, f), v1 = at::empty({}, f), v2 = at::empty({}, f);
    float* args[]{fptr(r.image), fptr(r.target), fptr(r.d0), fptr(r.d1), fptr(r.d2),
                  fptr(r.tiles_loss), fptr(v0), fptr(v1), fptr(v2), nullptr};
    check((r.target.scalar_type() == at::kByte ? joint_loss_u8 : joint_loss)(args, h, w, c, weight, lambda_l2, false, r.stream.stream()));
    return {v0, v1, v2};
}

std::tuple<Tensor, Optional, Tensor, Tensor, std::vector<Tensor>, std::shared_ptr<Replay>>
forward_sh32(const std::shared_ptr<BucketArena>& arena, const std::string& lib_path,
             const Tensor& xy, const Tensor& conic, const Tensor& opacity, const Tensor& radii,
             const Tensor& dirs, const Tensor& dc, const Tensor& sh32_values, const Tensor& row_ids,
             const Tensor& offsets, const Tensor& pair_ids, const Tensor& bg,
             int width, int height, int tile_w, int tile_h, int bucket_size, int degree, int capacity,
             bool packed_half2, bool lpt, bool return_hit,
             const Tensor& target, float weight, float lambda_l2,
    const TargetPrefetch::Args& prefetch) {
    c10::cuda::CUDAGuard guard(xy.device());
    auto stream = c10::cuda::getCurrentCUDAStream(xy.get_device());
    arena->check_stream(stream);
    TORCH_CHECK(!arena->in_flight.exchange(true), "BucketArena is already in flight");
    try {
        const int cameras = xy.size(0), n = xy.size(1);
        const int64_t rows = int64_t(cameras) * n;
        const int64_t tw = (width + tile_w - 1) / tile_w, th = (height + tile_h - 1) / tile_h;
        const int64_t tiles = tw * th * cameras;
        const int64_t slots = pair_ids.numel() / bucket_size;
        const int64_t task_slots = slots + tiles;
        TORCH_CHECK(task_slots * 4 < INT32_MAX - 511, "Bucket task table exceeds CUDA indexing limits");
        auto f = xy.options(), i32 = f.dtype(at::kInt);

        Tensor visible = at::empty(radii.sizes(), f.dtype(at::kBool));
        Tensor gate = at::empty(radii.sizes(), f.dtype(at::kByte));
        Tensor packed = arena->reserve_grow(kPacked, rows * 12, f);
        Tensor colors = arena->reserve_grow(kColors, rows * 3, f);
        const int pack_code = packed_half2 ? 2 : 1;
        void* cargs[]{raw_ptr(dirs), raw_ptr(dc), nullptr, raw_ptr(visible),
                      raw_ptr(colors), raw_ptr(gate), raw_ptr(row_ids),
                      raw_ptr(xy), raw_ptr(conic), raw_ptr(opacity),
                      raw_ptr(packed), raw_ptr(radii)};
        check(sh32_colors(cargs, raw_ptr(sh32_values), n, degree, capacity, cameras, pack_code, stream.stream()));

        auto r = std::make_shared<Replay>(stream);
        r->arena = arena;
        r->launch = lib_cache().get(lib_path);
        r->tile_w = tile_w; r->tile_h = tile_h; r->bucket_size = bucket_size;
        r->width = width; r->height = height; r->cameras = cameras;
        r->count = int(pair_ids.numel()); r->rows = rows; r->return_hit = return_hit;
        r->xy = xy; r->conic = conic; r->opacity = opacity; r->bg = bg;
        r->offsets = offsets; r->ids = pair_ids; r->target = target;
        r->packed = packed;
        r->image = at::empty({cameras, 3, height, width}, f);
        r->last = arena->reserve_exact(kLast, {cameras, 1, height, width}, i32);
        r->trans = arena->reserve_exact(kTrans, {cameras, 1, height, width}, f);
        r->states = arena->reserve_grow(kStates, slots * int64_t(tile_w * tile_h) * 4, f);
        r->tasks = arena->reserve_grow(kTasks, task_slots, i32);
        const bool do_lpt = lpt && tiles <= 32768 && pair_ids.numel() >= 64LL * tiles;
        r->order = do_lpt ? arena->reserve_grow(kOrder, tiles, i32) : Tensor();
        r->counter = arena->reserve_exact(kCounter, {}, i32);
        r->hit = return_hit ? at::zeros({cameras, n}, f.dtype(at::kBool)) : Tensor();

        BucketArgs bargs{};
        fill_bucket_args(bargs, *r);
        bargs.rows = 0;
        TORCH_CHECK(target.device() == xy.device() && target.is_contiguous() &&
                    (target.scalar_type() == at::kFloat || target.scalar_type() == at::kByte) &&
                    target.sizes() == r->image.sizes(), "Invalid RGB target");
        r->prefetch.args = prefetch;
        check(r->prefetch.submit());
        check(r->launch(&bargs, stream.stream(), false));
        check(r->prefetch.wait(stream.stream()));
        auto metrics = run_loss_fwd(*r, weight, lambda_l2);
        return {r->image, return_hit ? Optional(r->hit) : Optional{}, visible, gate, metrics, r};
    } catch (...) {
        arena->in_flight.store(false);
        throw;
    }
}

std::vector<Tensor> backward_sh32(const std::shared_ptr<Replay>& r, const Tensor& d_loss, bool absgrad) {
    c10::cuda::CUDAGuard guard(r->xy.device());
    auto stream = c10::cuda::getCurrentCUDAStream(r->xy.get_device());
    TORCH_CHECK(stream == r->stream, "Replay must be consumed on its forward CUDA stream");
    TORCH_CHECK(!r->consumed.exchange(true), "Bucket replay already consumed");
    auto arena = r->arena;
    try {
        const int c = 3 * r->cameras, h = r->height, w = r->width;
        auto f = r->xy.options(), i32 = f.dtype(at::kInt);
        Tensor grad_image = arena->reserve_exact(kLossGrad, {c, h, w}, f);
        float* largs[]{fptr(r->image), fptr(r->target), fptr(r->d0), fptr(r->d1), fptr(r->d2),
                       fptr(d_loss), nullptr, nullptr, fptr(grad_image), nullptr};
        check((r->target.scalar_type() == at::kByte ? joint_loss_u8 : joint_loss)(largs, h, w, c, r->weight, r->lambda_l2, true, stream.stream()));

        check(r->prefetch.release());
        const int64_t rows = r->rows;
        Tensor storage = arena->reserve_grow(kFlatGrads, 9 * rows, f);
        storage.zero_();
        Tensor dxy = storage.narrow(0, 0, 2 * rows).view(r->xy.sizes());
        Tensor dconic = storage.narrow(0, 2 * rows, 3 * rows).view(r->conic.sizes());
        Tensor dopacity = storage.narrow(0, 5 * rows, rows).view(r->opacity.sizes());
        Tensor dcolor = storage.narrow(0, 6 * rows, 3 * rows).view(r->conic.sizes());
        Tensor absolute = absgrad ? arena->reserve_grow(kAbsGrad, 2 * rows, f) : Tensor();
        if (absgrad) absolute.zero_();
        if (!r->counter.defined()) r->counter = arena->reserve_exact(kCounter, {}, i32);

        BucketArgs bargs{};
        fill_bucket_args(bargs, *r);
        bargs.raster.dout[RGB] = raw_ptr(grad_image);
        bargs.raster.din[XY] = raw_ptr(dxy);
        bargs.raster.din[Conic] = raw_ptr(dconic);
        bargs.raster.din[Opacity] = raw_ptr(dopacity);
        bargs.raster.din[Color] = raw_ptr(dcolor);
        bargs.raster.absgrad = absgrad ? raw_ptr(absolute) : nullptr;
        bargs.counter = iptr(r->counter);
        check(r->launch(&bargs, stream.stream(), true));

        arena->in_flight.store(false);
        r->d0 = Tensor(); r->d1 = Tensor(); r->d2 = Tensor(); r->tiles_loss = Tensor();
        return {dxy.squeeze(0), dconic.squeeze(0), dopacity.squeeze(0), dcolor.squeeze(0),
                absgrad ? absolute.view({r->cameras, r->xy.size(1), 2}).squeeze(0) : Tensor()};
    } catch (...) {
        arena->in_flight.store(false);
        throw;
    }
}

}  // namespace

PYBIND11_MODULE(_lite_raster_bucket_staged, m) {
    m.attr("supports_byte_targets") = true;
    pybind11::class_<BucketArena, std::shared_ptr<BucketArena>>(m, "BucketArena", pybind11::module_local())
        .def(pybind11::init<>());
    pybind11::class_<Replay, std::shared_ptr<Replay>>(m, "Replay", pybind11::module_local());
    m.def("forward_sh32", &forward_sh32,
          pybind11::arg("arena"), pybind11::arg("lib_path"), pybind11::arg("xy"), pybind11::arg("conic"),
          pybind11::arg("opacity"), pybind11::arg("radii"), pybind11::arg("dirs"), pybind11::arg("dc"),
          pybind11::arg("sh32_values"), pybind11::arg("row_ids"), pybind11::arg("offsets"), pybind11::arg("pair_ids"),
          pybind11::arg("bg"), pybind11::arg("width"), pybind11::arg("height"), pybind11::arg("tile_w"),
          pybind11::arg("tile_h"), pybind11::arg("bucket_size"), pybind11::arg("degree"), pybind11::arg("capacity"),
          pybind11::arg("packed_half2"), pybind11::arg("lpt"), pybind11::arg("return_hit"), pybind11::arg("target"),
          pybind11::arg("weight"), pybind11::arg("lambda_l2"),
          pybind11::arg("prefetch") = TargetPrefetch::Args{},
          pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("backward_sh32", &backward_sh32, pybind11::call_guard<pybind11::gil_scoped_release>());
}

