#pragma once
#include <cuda_bf16.h>
#include <cstdint>

// Counter-keyed stochastic BF16 rounding. The optimizer stores the counter
// in its checkpoint so resumed updates use the next rounding sequence.
__device__ inline unsigned mix32(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    return x ^ (x >> 16);
}
__device__ inline __nv_bfloat16 stochastic(float x, unsigned u) {
    unsigned bits = __float_as_uint(x);
    if ((bits & 0x7f800000U) == 0x7f800000U) return __float2bfloat16_rn(x);
    return __ushort_as_bfloat16((bits + (u & 65535U)) >> 16);
}
