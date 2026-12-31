#pragma once

#include "px2_common.cuh"

namespace lite_raster::px2 {

__device__ __forceinline__ unsigned w2_nonfinite_mask(__half2 value) {
    const unsigned bits = half2_bits(value);
    return ((bits & 0x7c00u) == 0x7c00u ? 0xffffu : 0u) |
           ((bits & 0x7c000000u) == 0x7c000000u ? 0xffff0000u : 0u);
}

__device__ __forceinline__ __half2 w2_select(unsigned mask, __half2 yes, __half2 no) {
    return bits_half2((half2_bits(yes) & mask) | (half2_bits(no) & ~mask));
}

__device__ __forceinline__ void w2_accumulate(__half2& sum, unsigned& scaled,
                                               __half2 rows2, __half2 weighted) {
    const __half2 factor = __float2half2_rn(0x1p-7f);
    const __half2 rows2_scaled = __hmul2(rows2, factor);
    const __half2 next = __hfma2(w2_select(scaled, rows2_scaled, rows2), weighted, sum);
    // A finite half input can still overflow when weighted by a local y squared.
    // Rescale this component at the first overflow, before the rounded sum is lost.
    const unsigned overflow = w2_nonfinite_mask(next) & ~(scaled | w2_nonfinite_mask(weighted));
    if (overflow) {
        const __half2 repaired = __hfma2(rows2_scaled, weighted, __hmul2(sum, factor));
        sum = w2_select(overflow, repaired, next);
        scaled |= overflow;
    } else {
        sum = next;
    }
}

__device__ __forceinline__ bool w2_is_finite(__half2 sum) {
    return __hble2(__habs2(sum), __float2half2_rn(65504.f));
}

template <bool FirstPairInitializes>
__device__ __forceinline__ __half2 w2_repair(
    const __half2 (&weighted)[4], __half2 original, unsigned& scaled, unsigned& upstream) {
    // This is called only after a non-finite ordinary accumulation. Leave a
    // bad input visible and repair only the affected output halfwords.
    upstream = w2_nonfinite_mask(weighted[0]) | w2_nonfinite_mask(weighted[1]) |
               w2_nonfinite_mask(weighted[2]) | w2_nonfinite_mask(weighted[3]);
    __half2 sum = __float2half2_rn(0.f);
    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const int lo = 2 * pair, hi = lo + 1;
        const __half2 rows2 = __floats2half2_rn(lo * lo, hi * hi);
        if (FirstPairInitializes && pair == 0) {
            sum = __hmul2(rows2, weighted[0]);
        } else {
            w2_accumulate(sum, scaled, rows2, weighted[pair]);
        }
    }
    scaled &= ~upstream;
    return w2_select(scaled, sum, original);
}

}  // namespace lite_raster::px2
