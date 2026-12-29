#include <cuda_runtime.h>
#include <cstdint>

// SplitMix64's integer mixing function, used for reproducible simulation draws.
__device__ __forceinline__ uint64_t mix(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void weighted_keys(const float* weights, const uint64_t* ids, int64_t* keys,
                              int n, uint64_t seed, uint64_t step) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float weight = weights[i];
    if (!(weight > 0.f) || !isfinite(weight)) {
        keys[i] = INT64_MAX;
        return;
    }
    uint64_t draw = mix(ids[i] ^ mix(seed + step * 0x9e3779b97f4a7c15ULL));
    // Midpoints of 2^23 intervals, exactly representable and strictly inside (0,1).
    float u = (float(draw >> 41) + .5f) * 0x1p-23f;
    uint32_t bits = __float_as_uint(logf(-logf(u)) - logf(weight));
    uint32_t ordered = bits ^ ((bits >> 31) ? 0xffffffffU : 0x80000000U);
    keys[i] = int64_t((uint64_t(ordered ^ 0x80000000U) << 32) | uint32_t(draw));
}

__global__ void child_ids(const uint64_t* parents, const int64_t* ordinal,
                          uint64_t* children, int n, uint64_t step) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        children[i] = mix(parents[i] ^ mix((step << 16) + ordinal[i] + 0xd1b54a32d192ed03ULL));
}

extern "C" int launch_sample(const float* weights, const uint64_t* ids, int64_t* keys,
                             int n, uint64_t seed, uint64_t step, cudaStream_t stream) {
    if (n) weighted_keys<<<(n + 255) / 256, 256, 0, stream>>>(weights, ids, keys, n, seed, step);
    return cudaGetLastError();
}

extern "C" int launch_children(const uint64_t* parents, const int64_t* ordinal,
                               uint64_t* children, int n, uint64_t step, cudaStream_t stream) {
    if (n) child_ids<<<(n + 255) / 256, 256, 0, stream>>>(parents, ordinal, children, n, step);
    return cudaGetLastError();
}
