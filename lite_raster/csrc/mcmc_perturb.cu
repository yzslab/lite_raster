#include <cuda_runtime.h>
#include <cstdint>
#include <glm/gtc/quaternion.hpp>

namespace {

__device__ float sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}

__global__ void perturb(float3* means, const float3* log_scales, const float* quats,
                        const float* logits, const float3* noise, int64_t count,
                        float noise_lr, float means_lr) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;

    const float* q = quats + 4 * i;
    float w = q[0], x = q[1], y = q[2], z = q[3];
    float norm = fmaxf(sqrtf((w * w + x * x) + (y * y + z * z)), 1.e-12f);
    glm::mat3 rotation = glm::mat3_cast(glm::quat(w / norm, x / norm, y / norm, z / norm));

    float3 logs = log_scales[i];
    glm::vec3 scales(expf(logs.x), expf(logs.y), expf(logs.z));
    float opacity = sigmoid(logits[i]);
    float gate = sigmoid(100.f * ((1.f - opacity) - .995f));
    float3 sample = noise[i];
    glm::vec3 weighted = glm::vec3(sample.x, sample.y, sample.z) * gate * noise_lr * means_lr;
    // Apply R diag(scales^2) R^T to the noise without storing a covariance tensor.
    glm::vec3 displacement = rotation * ((scales * scales) * (glm::transpose(rotation) * weighted));
    float3 mean = means[i];
    means[i] = make_float3(mean.x + displacement.x, mean.y + displacement.y, mean.z + displacement.z);
}

} // namespace

extern "C" int mcmc_perturb(float3* means, const float3* log_scales, const float* quats,
                            const float* logits, const float3* noise, int64_t count,
                            float noise_lr, float means_lr, cudaStream_t stream) {
    constexpr int threads = 256;
    perturb<<<(count + threads - 1) / threads, threads, 0, stream>>>(
        means, log_scales, quats, logits, noise, count, noise_lr, means_lr);
    return cudaGetLastError();
}
