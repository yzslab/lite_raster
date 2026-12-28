#include <cuda_runtime.h>
#include <math_constants.h>

namespace {

constexpr int Threads = 256;

struct LossArgs {
    const float* prediction;
    const float* target;
    const float* pixel_weight;
    const float* gradient_weight;
    const float* mask;
    const float* depth_scale;
    float* derivative;
    double* sum;
    int pixels;
    float scale;
    float constant_weight;
    float applicable;
    bool normal;
    bool normalize;
};

__device__ __forceinline__ float value_or_one(const float* data, int index) {
    return data ? data[index] : 1.f;
}

__device__ __forceinline__ float sign_of(float value) {
    return float(value > 0.f) - float(value < 0.f);
}

__global__ void pixel_loss(LossArgs a) {
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    float loss = 0.f;
    if (pixel < a.pixels) {
        const float mask = value_or_one(a.mask, pixel);
        const float weight = a.constant_weight * value_or_one(a.pixel_weight, pixel) *
                             value_or_one(a.gradient_weight, pixel);
        if (a.normal) {
            float3 normal;
            if (a.normalize) {
                normal = make_float3(a.prediction[pixel], a.prediction[pixel + a.pixels],
                                     a.prediction[pixel + 2 * a.pixels]);
            } else {
                normal = reinterpret_cast<const float3*>(a.prediction)[pixel];
            }
            const float3 target = reinterpret_cast<const float3*>(a.target)[pixel];
            const float length = a.normalize ? sqrtf(normal.x * normal.x + normal.y * normal.y + normal.z * normal.z) : 1.f;
            const float denominator = fmaxf(length, 1e-12f);
            const float inverse = 1.f / denominator;
            const float3 unit = make_float3(normal.x / denominator, normal.y / denominator, normal.z / denominator);
            const float dot = target.x * unit.x + target.y * unit.y + target.z * unit.z;
            loss = fabsf(dot) * weight * mask;
            const float jacobian = sign_of(dot) * weight * mask * inverse;
            const float direction = a.normalize && length >= 1e-12f ? dot : 0.f;
            const float3 grad = make_float3(jacobian * (target.x - unit.x * direction),
                                            jacobian * (target.y - unit.y * direction),
                                            jacobian * (target.z - unit.z * direction));
            if (a.normalize) {
                a.derivative[pixel] = grad.x;
                a.derivative[pixel + a.pixels] = grad.y;
                a.derivative[pixel + 2 * a.pixels] = grad.z;
            } else {
                reinterpret_cast<float3*>(a.derivative)[pixel] = grad;
            }
        } else {
            const float prediction = a.prediction[pixel];
            const float scale = a.depth_scale ? *a.depth_scale : a.scale;
            const float applied = a.applicable <= 0.f || prediction < a.applicable ? 1.f : 0.f;
            const float difference = (a.target[pixel] * mask - prediction / scale * mask * applied) * weight;
            loss = fabsf(difference);
            a.derivative[pixel] = -(sign_of(difference) * weight * applied * mask) / scale;
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) loss += __shfl_down_sync(0xffffffffu, loss, offset);
    if (threadIdx.x % 32 == 0) atomicAdd(a.sum, double(loss));
}

}  // namespace

extern "C" int handhold_pixel_loss(const float* prediction, const float* target, const float* pixel_weight,
                                   const float* gradient_weight, const float* mask, const float* depth_scale,
                                   float* derivative, double* sum,
                                   int pixels, float scale, float constant_weight, float applicable,
                                   bool normal, bool normalize, cudaStream_t stream) {
    if (pixels == 0) return cudaSuccess;
    const LossArgs args{prediction, target, pixel_weight, gradient_weight, mask, depth_scale, derivative, sum,
                        pixels, scale, constant_weight, applicable, normal, normalize};
    pixel_loss<<<(pixels - 1) / Threads + 1, Threads, 0, stream>>>(args);
    return cudaGetLastError();
}
