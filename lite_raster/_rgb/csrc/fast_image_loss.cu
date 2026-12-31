// Sliding 3x3 SSIM adjoint for a public FP32 image and resident uint8 targets.
#include <cuda_runtime.h>
#include <cstdint>

namespace {

struct Input {
    const float* rgb;
    const uint8_t* targets[8];
    int64_t n_stride, c_stride, h_stride, w_stride;
    int h, w, strips_x, strip_rows;
    float l1, l2, dssim;
};

__device__ __forceinline__ float roll(float (&state)[2], float value, float mid) {
    float result = state[1] + value;
    state[1] = state[0] + mid * value;
    state[0] = value;
    return result;
}

template <bool Measure>
__global__ __launch_bounds__(64)
void rolling_loss(Input input, float* __restrict__ gradient, float2* __restrict__ stats, float inv_n) {
    constexpr int columns = 28;
    constexpr float edge = 0.307801329123f;
    constexpr float ratio = 0.384397341753f / edge;
    constexpr float edge_sq = edge * edge;
    constexpr float c1 = 0.0001f;
    constexpr float scaled_c2 = 0.0009f / edge_sq;
    const int lane = threadIdx.x & 31;
    const int strip = 2 * blockIdx.x + (threadIdx.x >> 5);
    const int strip_y = strip / input.strips_x;
    const int y0 = strip_y * input.strip_rows;
    if (y0 >= input.h) return;
    const int x = columns * (strip - strip_y * input.strips_x) + lane - 2;
    const int w = input.w, h = input.h;
    const int h_end = min(y0 + input.strip_rows, h);
    const bool reads = unsigned(x) < unsigned(w);
    const bool writes = lane < columns && x + 2 < w;
    const int view = blockIdx.z / 3, channel = blockIdx.z % 3;
    const float* rgb = input.rgb + view * input.n_stride + channel * input.c_stride;
    const uint8_t* target = input.targets[view] + channel * h * w;
    float* out = gradient + blockIdx.z * h * w;
    const float w_ssim = -2.f * input.dssim * inv_n;
    const float w_l1 = (1.f - input.dssim) * input.l1 * inv_n;
    const float w_l2 = 2.f * (1.f - input.dssim) * input.l2 * inv_n;
    float state[5][2] = {};
    float filter[3][2] = {};
    float2 center[2] = {};
    float ssim_sum = 0.f, rgb_sum = 0.f;

    for (int y = y0 - 2; y < (h_end + 1) / 2 * 2 + 2; y += 2) {
        #pragma unroll
        for (int o = 0; o < 2; ++o) {
            const int pixel_y = y + o;
            float a0 = 0.f, b0 = 0.f;
            if (reads && unsigned(pixel_y) < unsigned(h)) {
                a0 = rgb[pixel_y * input.h_stride + x * input.w_stride];
                b0 = float(target[pixel_y * w + x]) * (1.f / 255.f);
            }
            const float a1 = __shfl_down_sync(0xffffffffu, a0, 1);
            const float b1 = __shfl_down_sync(0xffffffffu, b0, 1);
            const float a2 = __shfl_down_sync(0xffffffffu, a0, 2);
            const float b2 = __shfl_down_sync(0xffffffffu, b0, 2);
            const float ra1 = ratio * a1, rb1 = ratio * b1;
            const float sx = roll(state[0], a0 + a2 + ra1, ratio);
            const float sxx = roll(state[1], a0 * a0 + a2 * a2 + ra1 * a1, ratio);
            const float sy = roll(state[2], b0 + b2 + rb1, ratio);
            const float syy = roll(state[3], b0 * b0 + b2 * b2 + rb1 * b1, ratio);
            const float sxy = roll(state[4], a0 * b0 + a2 * b2 + ra1 * b1, ratio);

            const float mu1 = edge_sq * sx, mu2 = edge_sq * sy;
            const float c = 2.f * mu1 * mu2 + c1;
            const float d = 2.f * (sxy - mu1 * sy) + scaled_c2;
            const float a = mu1 * mu1 + mu2 * mu2 + c1;
            const float b = (sxx - mu1 * sx) + (syy - mu2 * sy) + scaled_c2;
            const float inv_ab = __frcp_rn(a * b);
            const float cd_inv_ab2 = c * d * inv_ab * inv_ab;
            const bool valid = unsigned(x + 1) < unsigned(w) && unsigned(pixel_y - 1) < unsigned(h);
            const float derivative[3] = {
                valid ? mu2 * fmaf(edge_sq, d, -c) * inv_ab - mu1 * cd_inv_ab2 * fmaf(edge_sq, b, -a) : 0.f,
                valid ? -cd_inv_ab2 * a : 0.f,
                valid ? c * inv_ab : 0.f,
            };
            float window[3];
            #pragma unroll
            for (int dim = 0; dim < 3; ++dim) {
                const float v = derivative[dim];
                const float hsum = v + __shfl_down_sync(0xffffffffu, v, 2)
                    + ratio * __shfl_down_sync(0xffffffffu, v, 1);
                window[dim] = roll(filter[dim], hsum, ratio);
            }

            if constexpr (Measure) {
                if (valid && lane >= 1 && lane <= columns && pixel_y - 1 >= y0 && pixel_y - 1 < h_end)
                    ssim_sum += c * d * inv_ab;
            }
            const int out_y = pixel_y - 2;
            const float p = center[o].x, t = center[o].y;
            const float diff = p - t;
            if (writes && out_y >= y0 && out_y < h_end) {
                const float ssim_grad = w_ssim * (window[0] + p * window[1] + t * window[2]);
                const float l1_grad = w_l1 * (float(diff > 0.f) - float(diff < 0.f));
                out[out_y * w + x + 2] = fmaf(w_l2, diff, ssim_grad + l1_grad);
                if constexpr (Measure) rgb_sum += input.l1 * fabsf(diff) + input.l2 * diff * diff;
            }
            center[o] = make_float2(a2, b2);
        }
    }
    if constexpr (Measure) {
        for (int offset = 16; offset; offset >>= 1) {
            rgb_sum += __shfl_down_sync(0xffffffffu, rgb_sum, offset);
            ssim_sum += __shfl_down_sync(0xffffffffu, ssim_sum, offset);
        }
        if (lane == 0) stats[blockIdx.z * gridDim.x * 2 + strip] = make_float2(rgb_sum, ssim_sum);
    }
}

__global__ void mean_loss(const float2* partial, int strips, int valid_strips, int planes,
                          float inv_n, float weight, float* values) {
    __shared__ float2 reduced[256];
    float2 total{};
    for (int item = threadIdx.x; item < planes * valid_strips; item += blockDim.x) {
        float2 value = partial[(item / valid_strips) * strips + item % valid_strips];
        total.x += value.x;
        total.y += value.y;
    }
    reduced[threadIdx.x] = total;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (threadIdx.x < stride) {
            reduced[threadIdx.x].x += reduced[threadIdx.x + stride].x;
            reduced[threadIdx.x].y += reduced[threadIdx.x + stride].y;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        values[1] = reduced[0].x * inv_n;
        values[2] = reduced[0].y * inv_n;
        values[0] = (1.f - weight) * values[1] + weight * (1.f - values[2]);
    }
}

}  // namespace

extern "C" int instant_image_loss(const float* rgb, const uint8_t* const* targets, const int64_t* strides,
                                  float* gradient, float* partial, float* metrics, int batch, int h, int w,
                                  float l1, float l2, float dssim, cudaStream_t stream) {
    constexpr int strip_rows = 16;
    const int strips_x = (w + 27) / 28;
    const int strips = strips_x * ((h + strip_rows - 1) / strip_rows);
    const int blocks = (strips + 1) / 2;
    const int planes = 3 * batch;
    Input input{rgb, {}, strides[0], strides[1], strides[2], strides[3], h, w, strips_x, strip_rows, l1, l2, dssim};
    if (batch <= 0 || batch > int(sizeof(input.targets) / sizeof(input.targets[0]))) return cudaErrorInvalidValue;
    for (int i = 0; i < batch; ++i) input.targets[i] = targets[i];
    const float inv_n = 1.f / float(planes * h * w);
    const dim3 grid(blocks, 1, planes);
    if (metrics) {
        auto* stats = reinterpret_cast<float2*>(partial);
        rolling_loss<true><<<grid, 64, 0, stream>>>(input, gradient, stats, inv_n);
        mean_loss<<<1, 256, 0, stream>>>(stats, blocks * 2, strips, planes, inv_n, dssim, metrics);
    } else {
        rolling_loss<false><<<grid, 64, 0, stream>>>(input, gradient, nullptr, inv_n);
    }
    return cudaGetLastError();
}
