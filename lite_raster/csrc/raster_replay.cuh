// Shared ordinary-blend replay primitives. Include inside the raster kernel namespace.
#pragma once

struct SplatData {
    float2 xy;
    float3 q, rgb;
    float opacity;
    int id;
};

__device__ float warp_sum(float x) {
#pragma unroll
    for (int shift = 16; shift > 0; shift >>= 1)
        x += __shfl_down_sync(All, x, shift);
    return x;
}

template <bool MaxT, bool Weight> struct BlendStats {
    float max_t = 0.f, weight = 0.f;

    __device__ void visit(float t, float w) {
        if constexpr (MaxT)
            max_t = fmaxf(max_t, t);
        if constexpr (Weight)
            weight += w;
    }

    __device__ void flush(const Args &a, int id) {
        if constexpr (MaxT) {
#pragma unroll
            for (int shift = 16; shift > 0; shift >>= 1)
                max_t = fmaxf(max_t, __shfl_down_sync(All, max_t, shift));
            if (threadIdx.x == 0 && max_t > 0.f) {
                // Positive float bits are ordered as unsigned ints. Limit
                // rounding overshoot from reconstructing T in reverse.
                atomicMax(reinterpret_cast<unsigned *>(a.max_transmittance + id),
                          __float_as_uint(fminf(max_t, 1.f)));
            }
        }
        if constexpr (Weight) {
            weight = warp_sum(weight);
            if (threadIdx.x == 0 && weight > 0.f)
                atomicAdd(a.blend_weight + id, weight);
        }
    }
};

__device__ float sigma_at(float3 q, float dx, float dy) {
    float yy = __fmul_rn(__fmul_rn(q.z, dy), dy);
    float diag = __fmaf_rn(__fmul_rn(q.x, dx), dx, yy);
    return __fmaf_rn(__fmul_rn(q.y, dx), dy, __fmul_rn(.5f, diag));
}
