#pragma once

#include "planar_adam.cuh"

namespace lite_raster::planar_adam {

struct GeometryStep {
    float rate, beta1, beta2, inverse_bias_root, epsilon;
    uint32_t step, stream;
};

// One warp owns a group of 32 Gaussian rows. Each round visits consecutive
// components in both the parameter and moment buffers.
template <int Components, class Commit>
__device__ __forceinline__ uint16_t update_geometry_group(
    uint16_t* __restrict__ moments, const float* __restrict__ gradients, int first_row, int n,
    int lane, uint32_t active_rows, uint16_t previous_exponent, GeometryStep config, Commit commit) {
    static_assert(Components == 3 || Components == 4);
    float first[Components], root[Components];
    float maximum_first[Components]{}, maximum_root[Components]{};
    uint16_t old_exponent[Components], old_word[Components];
    const int elements = max(0, min(n - first_row, 32)) * Components;
    #pragma unroll
    for (int round = 0; round < Components; ++round) {
        const int index = lane + 32 * round;
        const int component = index % Components;
        const uint16_t exponent = __shfl_sync(kFullMask, uint32_t(previous_exponent), component);
        old_exponent[round] = exponent;
        const int em = int(int8_t(exponent & 0xffu));
        const int ev = int(int8_t(exponent >> 8));
        const uint16_t word = index < elements ? moments[index] : 0u;
        old_word[round] = word;
#ifdef LITE_PARITY_ADAM_GEOMETRY_FP8
        const float2 decoded = decode_geometry_fp8(word, int8_t(em), int8_t(ev));
        float m = decoded.x;
        float v = decoded.y;
#else
        float m = float(int8_t(word & 0xffu)) * pow2_fast(em - 7);
        float v = float(uint8_t(word >> 8)) * pow2_fast(ev - 8);
#endif
        if (index < elements && (active_rows & (1u << (index / Components)))) {
            const float gradient = gradients[index];
            m = fmaf(config.beta1, m, (1.f - config.beta1) * gradient);
            v = sqrtf(fmaf(config.beta2, v * v, (1.f - config.beta2) * gradient * gradient));
            const float delta = -config.rate * m * adam_reciprocal(fmaf(v, config.inverse_bias_root, config.epsilon));
            commit(index, delta, v);
        }
        first[round] = m;
        root[round] = v;
        #pragma unroll
        for (int d = 0; d < Components; ++d) {
            if (index < elements && d == component) {
                maximum_first[d] = fmaxf(maximum_first[d], fabsf(m));
                maximum_root[d] = fmaxf(maximum_root[d], v);
            }
        }
    }

    int8_t new_first[Components], new_root[Components];
    uint16_t lane_exponent = previous_exponent;
    #pragma unroll
    for (int d = 0; d < Components; ++d) {
#ifdef LITE_PARITY_ADAM_GEOMETRY_FP8
        new_first[d] = moment_fp8_exponent(warp_max_nonneg(maximum_first[d]));
        new_root[d] = moment_fp8_exponent(warp_max_nonneg(maximum_root[d]));
#else
        new_first[d] = block_exponent_from_max(warp_max_nonneg(maximum_first[d]));
        new_root[d] = block_exponent_from_max(warp_max_nonneg(maximum_root[d]));
#endif
        if (lane == d) lane_exponent = pack_exp_pair(new_first[d], new_root[d]);
    }

    #pragma unroll
    for (int round = 0; round < Components; ++round) {
        const int index = lane + 32 * round;
        if (index >= elements) continue;
        const int component = index % Components;
        const int row = index / Components;
        const bool active = (active_rows & (1u << row)) != 0u;
        int8_t em = new_first[0], ev = new_root[0];
        #pragma unroll
        for (int d = 1; d < Components; ++d) {
            if (d == component) {
                em = new_first[d];
                ev = new_root[d];
            }
        }
        const uint16_t old = old_exponent[round];
        const bool write_first = active || em != int8_t(old & 0xffu);
        const bool write_root = active || ev != int8_t(old >> 8);
        if (!write_first && !write_root) continue;
        const float noise = sr_noise(config.step, uint32_t(first_row + row), config.stream + component);
        const uint16_t word = old_word[round];
#ifdef LITE_PARITY_ADAM_GEOMETRY_FP8
        const uint16_t next = encode_geometry_fp8(first[round], root[round], em, ev, noise + 0.5f);
#else
        const int8_t mq = write_first ? quantize_i8_sr(first[round], pow2_fast(7 - int(em)), noise)
                                      : int8_t(word & 0xffu);
        uint8_t vq = write_root ? quantize_u8_sr(root[round], pow2_fast(8 - int(ev)), -noise)
                               : uint8_t(word >> 8);
        if (write_root && root[round] > 0.f && vq == 0u) vq = 1u;
        const uint16_t next = uint16_t(uint8_t(mq)) | (uint16_t(vq) << 8);
#endif
        if (next != word) moments[index] = next;
    }
    return lane_exponent;
}

}  // namespace lite_raster::planar_adam
