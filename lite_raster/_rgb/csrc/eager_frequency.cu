// Feed standard PX2 tensors to the same frequency/probe observer as the native session.
#include <algorithm>
#define LITE_RASTER_RGB_SPECIALIZED_PROJECTION
#include "pinhole.cuh"
#include "fast_session_api.h"

namespace lite_raster::fast {
static_assert(sizeof(px2::Px2Splat) == 32, "PX2 frequency scratch stride changed");
struct Inputs {
    const int64_t* ids;
    const float *xy, *conic, *depth, *gradient, *view, *intrinsics;
    const float *scales, *rotations, *opacity, *inverse_scale;
    float* hit;
    const __half2* pixel_gradient;
    const __half* maps[kMaxViews];
    int64_t model_rows;
};

struct Outputs {
    float *views, *high, *low, *eta;
    uint16_t *probe_seen, *probe_high;
    float* probe_loss;
    uint8_t* visible;
    px2::Px2Splat* splats;
};

namespace {
using namespace gsplat;
using V3 = vec3<float>;
using V4 = vec4<float>;
using M3 = mat3<float>;

__device__ float sigmoidf_fast(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }
__device__ V3 load_model_triplet(const float* a) { return {a[0], a[1], a[2]}; }
__device__ V4 load_model_rotation(const float* a) { return {a[0], a[1], a[2], a[3]}; }
__device__ int probe_slot(const SessionBuffers&, int row) { return row; }
__device__ bool gradients_are_ready(const SessionBuffers&, int64_t, const StepControl*) { return true; }

template<int B>
__device__ uint8_t visibility_mask(const SessionBuffers& buf, int row) {
    return buf.vis_bits[row];
}

#include "fast_frequency_impl.cuh"

template<int B>
__global__ void prepare(Inputs inputs, Outputs outputs, int rows, float sx, float sy, float threshold2) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < rows; i += blockDim.x * gridDim.x) {
        const int64_t id = inputs.ids[i];
        if (id < 0 || id >= inputs.model_rows) {
            outputs.visible[i] = 0;
            continue;
        }
        uint8_t visible = 0;
        for (int c = 0; c < B; ++c) {
            const int64_t row = int64_t(c) * rows + i;
            if (inputs.hit[row] <= 0.f) continue;
            const float gx = sx * inputs.gradient[row * 2], gy = sy * inputs.gradient[row * 2 + 1];
            if (!(gx * gx + gy * gy > threshold2)) {
                inputs.hit[row] = 0.f;
                continue;
            }
            visible |= 1u << c;
            auto& splat = outputs.splats[row];
            splat.xy = make_float2(inputs.xy[2 * row], inputs.xy[2 * row + 1]);
            splat.c0 = inputs.conic[3 * row];
            splat.c1 = inputs.conic[3 * row + 1];
            splat.c2 = inputs.conic[3 * row + 2];
        }
        outputs.visible[i] = visible;
    }
}

template<int B>
__global__ __launch_bounds__(128) void observe(Inputs inputs, Outputs outputs, StepControl step) {
    SessionBuffers buf{};
    buf.vis_bits = outputs.visible;
    buf.splats = outputs.splats;
    buf.z_view = const_cast<float*>(inputs.depth);
    buf.scales = const_cast<float*>(inputs.scales);
    buf.rotations = const_cast<float*>(inputs.rotations);
    buf.opacities = const_cast<float*>(inputs.opacity);
    buf.all_views = inputs.view;
    buf.all_K = inputs.intrinsics;
    buf.freq_max_t = inputs.hit;
    buf.dL_dpx2 = const_cast<__half2*>(inputs.pixel_gradient);
    buf.accum_view_count = outputs.views;
    buf.eta_high_count = outputs.high;
    buf.eta_low_count = outputs.low;
    buf.max_eta_3ch = outputs.eta;
    buf.probe_seen = outputs.probe_seen;
    buf.probe_high = outputs.probe_high;
    buf.probe_loss = outputs.probe_loss;
    observe_frequency_rows<B, true, true>(buf, &step, inputs.ids, inputs.inverse_scale);
}

template<int B>
void launch(Inputs inputs, Outputs outputs, StepControl step, cudaStream_t stream) {
    const int blocks = std::min((step.n + 127) / 128, 2048);
    prepare<B><<<blocks, 128, 0, stream>>>(inputs, outputs, step.n,
        .5f * step.W, .5f * step.H, step.freq_grad_thresh2);
    observe<B><<<blocks, 128, 0, stream>>>(inputs, outputs, step);
}
}

extern "C" int eager_observe_frequency(const Inputs* inputs, const Outputs* outputs, int rows, int cameras,
                                      int width, int height, int iteration, unsigned seed,
                                      float grad, float opacity, float high, float low, float radius,
                                      cudaStream_t stream) {
    if (rows == 0) return cudaSuccess;
    StepControl step{};
    step.n = step.raster_stride = rows;
    step.W = width;
    step.H = height;
    step.step = iteration;
    step.freq_seed = seed;
    step.freq_grad_thresh2 = grad * grad;
    step.freq_op_thresh = opacity;
    step.eta_high = high;
    step.eta_low = low;
    step.probe_radius = radius;
    for (int i = 0; i < cameras; ++i) {
        step.cam_idx[i] = i;
        step.freq_maps[i] = inputs->maps[i];
    }
    switch (cameras) {
        case 1: launch<1>(*inputs, *outputs, step, stream); break;
        case 2: launch<2>(*inputs, *outputs, step, stream); break;
        case 3: launch<3>(*inputs, *outputs, step, stream); break;
        case 4: launch<4>(*inputs, *outputs, step, stream); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
}
