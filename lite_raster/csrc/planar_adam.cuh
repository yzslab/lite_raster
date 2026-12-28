#pragma once
// Stage 4B: Unified Step 1-999 warp-coalesced planar block-32 int8 SH codec +
// warp-32 grouped-exponent quantized Adam moments with L2 prefetch, block-major
// packed exponent tables (3 coalesced warp loads instead of 69 scalar loads!),
// packed uint16_t (r,g) + int8_t b SH rest storage, stochastic rounding, and
// unchanged-code write-skip.

#include <cuda_runtime.h>
#if defined(LITE_PARITY_ADAM_GEOMETRY_FP8) || defined(LITE_PARITY_ADAM_SH_FP8)
#include <cuda_fp8.h>
#endif
#include <cstdint>

namespace lite_raster {
namespace planar_adam {

constexpr uint32_t kFullMask = 0xffffffffu;
constexpr int kBlockSize = 32;
constexpr int kGeomExpStride = 12;   // 11 channels padded to 12 uint16_t (24 bytes/block)
constexpr int kShExpStride = 16;     // 16 planes (0=DC, 1..15=rest) * uint16_t (32 bytes/block)
constexpr int kShRestExpStride = 16; // 15 coefficients and one padding slot.
#ifdef LITE_PARITY_SH_REST_RGB_EXPONENTS
using ShRestExponent = uint32_t;
constexpr ShRestExponent kEmptyShRestExponent = 0x00828282u;
#else
using ShRestExponent = int8_t;
constexpr ShRestExponent kEmptyShRestExponent = -126;
#endif

__device__ __forceinline__ void prefetch_l2(const void* ptr) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
}

__device__ __forceinline__ uint32_t pcg_permutation(uint32_t x) {
    const uint32_t word = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return (word >> 22u) ^ word;
}

__device__ __forceinline__ uint32_t rounding_step_key(uint32_t step) {
#ifdef LITE_PARITY_AFFINE_CODEC_ROUNDING
    return pcg_permutation(step * 747796405u + 2891336453u);
#else
    return step;
#endif
}

__device__ __forceinline__ float2 sr_noise2(uint32_t step_key, uint32_t idx, uint32_t stream_id) {
#ifdef LITE_PARITY_AFFINE_CODEC_ROUNDING
    const uint32_t word = step_key + idx * 2882110345u + stream_id * 2360945575u;
    const uint32_t second = word + 2654435769u;
    return make_float2(float(word >> 8) * 0x1p-24f - 0.5f,
                       float(second >> 8) * 0x1p-24f - 0.5f);
#else
    const uint32_t x = (idx * 747796405u + 2891336453u) ^ (step_key * 2654435761u + stream_id * 2246822519u);
    const uint32_t h = pcg_permutation(x);
    return make_float2(float(h & 0xffffu) * 0x1p-16f - 0.5f,
                       float(h >> 16) * 0x1p-16f - 0.5f);
#endif
}

__device__ __forceinline__ float sr_noise(uint32_t step, uint32_t idx, uint32_t stream_id) {
    return sr_noise2(step, idx, stream_id).x;
}

__device__ __forceinline__ float warp_max_nonneg(float v) {
    const uint32_t u = __float_as_uint(fmaxf(v, 0.f));
    const uint32_t m = __reduce_max_sync(kFullMask, u);
    return __uint_as_float(m);
}

__device__ __forceinline__ int8_t block_exponent_from_max(float max_abs) {
#ifdef LITE_PARITY_DIRECT_ADAM_EXPONENTS
    // All callers supply a nonnegative warp maximum. Biased zero also
    // covers subnormals and yields the same minimum storage exponent.
    return static_cast<int8_t>(min(120, int((__float_as_uint(max_abs) >> 23) & 255u) - 126));
#else
    if (!(max_abs > 0.f)) return int8_t(-126);
    const int biased = int((__float_as_uint(max_abs) >> 23) & 255u);
    int e = biased - 127 + 1;
    if (e < -126) e = -126;
    if (e > 120) e = 120;
    return static_cast<int8_t>(e);
#endif
}

__device__ __forceinline__ float pow2_fast(int p) {
    const int biased = max(0, min(127, p) + 127);
    return __uint_as_float(static_cast<uint32_t>(biased) << 23);
}

template <int FractionBits>
__device__ __forceinline__ float block_scale(int8_t exponent) {
#ifdef LITE_PARITY_DIRECT_ADAM_EXPONENTS
    static_assert(FractionBits == 7 || FractionBits == 8);
    return __uint_as_float(uint32_t(max(0, 127 - FractionBits + int(exponent))) << 23);
#else
    return pow2_fast(int(exponent) - FractionBits);
#endif
}

template <int FractionBits>
__device__ __forceinline__ float block_inverse_scale(int8_t exponent) {
#ifdef LITE_PARITY_DIRECT_ADAM_EXPONENTS
    static_assert(FractionBits == 7 || FractionBits == 8);
    return __uint_as_float(uint32_t(min(254, 127 + FractionBits - int(exponent))) << 23);
#else
    return pow2_fast(FractionBits - int(exponent));
#endif
}

__device__ __forceinline__ int8_t quantize_i8_rne(float v, float inv_scale) {
    const int q = __float2int_rn(v * inv_scale);
    return static_cast<int8_t>(max(-127, min(127, q)));
}

__device__ __forceinline__ int8_t quantize_i8_sr(float v, float inv_scale, float noise) {
    const int q = __float2int_rn(fmaf(v, inv_scale, noise));
    return static_cast<int8_t>(max(-127, min(127, q)));
}

__device__ __forceinline__ uint8_t quantize_u8_sr(float v, float inv_scale, float noise) {
    const int q = __float2int_rn(fmaf(v, inv_scale, noise));
    return static_cast<uint8_t>(max(0, min(255, q)));
}

__device__ __forceinline__ uint16_t pack_exp_pair(int8_t em, int8_t ev) {
    return static_cast<uint16_t>(static_cast<uint8_t>(em))
         | (static_cast<uint16_t>(static_cast<uint8_t>(ev)) << 8);
}

__device__ __forceinline__ float adam_reciprocal(float value) {
#ifdef LITE_PARITY_ADAM_APPROX_RCP
    float reciprocal;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(reciprocal) : "f"(value));
    return reciprocal;
#else
    return __frcp_rn(value);
#endif
}

#if defined(LITE_PARITY_ADAM_GEOMETRY_FP8) || defined(LITE_PARITY_ADAM_SH_FP8)
__device__ __forceinline__ int8_t moment_fp8_exponent(float maximum) {
    const uint32_t bits = __float_as_uint(maximum);
    const int exponent = int(bits >> 23) - 127;
    const int shift = ((bits & 0x7fffffu) <= 0x600000u) ? 8 : 7;
    return static_cast<int8_t>(max(-126, exponent - shift));
}

__device__ __forceinline__ float2 decode_geometry_fp8(uint16_t word, int8_t em, int8_t ev) {
    const auto values = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(word, __NV_E4M3)));
    return make_float2(values.x * pow2_fast(em), values.y * pow2_fast(ev));
}

__device__ __forceinline__ float round_fp8_root(float value, float uniform) {
    if (value <= 0.f) return 0.f;
    const int step_exp = max(-9, int(__float_as_uint(value) >> 23) - 130);
    const float snapped = floorf(__fmaf_rd(value, pow2_fast(-step_exp), uniform)) * pow2_fast(step_exp);
    return fminf(448.f, fmaxf(0x1p-9f, snapped));
}

__device__ __forceinline__ uint16_t encode_geometry_fp8(float m, float root, int8_t em, int8_t ev, float uniform) {
    const float scaled_m = m * pow2_fast(-em);
    const float scaled_root = round_fp8_root(root * pow2_fast(-ev), uniform);
    return __nv_cvt_float2_to_fp8x2(make_float2(scaled_m, scaled_root), __NV_SATFINITE, __NV_E4M3);
}
#endif

__device__ __forceinline__ uint16_t pack_rg(int8_t r, int8_t g) {
    return static_cast<uint16_t>(static_cast<uint8_t>(r))
         | (static_cast<uint16_t>(static_cast<uint8_t>(g)) << 8);
}

// ============================================================================
// 1. Packed Planar Block-32 int8 SH Rest Codec
// Layout:
//   sh_rest_rg:  uint16_t[15, cap]        (lo=int8 r, hi=int8 g -> 64B/warp coalesced!)
//   sh_rest_b:   int8_t[15, cap]          (32B/warp coalesced!)
//   sh_rest_exp: ShRestExponent[exp_stride, 16], one record per coefficient in a row group.
// ============================================================================
__device__ __forceinline__ int sh_rest_channel_exponent(ShRestExponent exp, int channel) {
#ifdef LITE_PARITY_SH_REST_RGB_EXPONENTS
    return static_cast<int8_t>(exp >> (8 * channel));
#else
    return exp;
#endif
}

__device__ __forceinline__ int8_t sh_rest_exponent(float maximum) {
#ifdef LITE_PARITY_BOUNDED_SH_ROUNDING
    const uint32_t bits = __float_as_uint(maximum);
    // Leave headroom for stochastic rounding when the magnitude approaches 128.
    const int exponent = int(bits >> 23) - 126 + int((bits & 0x7fffffu) > 0x7e0000u);
    return static_cast<int8_t>(min(120, max(-119, exponent)));
#else
    return block_exponent_from_max(maximum);
#endif
}

__device__ __forceinline__ ShRestExponent sh_rest_group_exponent(float3 value, bool valid) {
#ifdef LITE_PARITY_SH_REST_RGB_EXPONENTS
    const auto red = sh_rest_exponent(warp_max_nonneg(valid ? fabsf(value.x) : 0.f));
    const auto green = sh_rest_exponent(warp_max_nonneg(valid ? fabsf(value.y) : 0.f));
    const auto blue = sh_rest_exponent(warp_max_nonneg(valid ? fabsf(value.z) : 0.f));
    return uint32_t(uint8_t(red)) | (uint32_t(uint8_t(green)) << 8) | (uint32_t(uint8_t(blue)) << 16);
#else
    const float maximum = valid ? fmaxf(fabsf(value.x), fmaxf(fabsf(value.y), fabsf(value.z))) : 0.f;
    return sh_rest_exponent(warp_max_nonneg(maximum));
#endif
}

__device__ __forceinline__ int8_t quantize_sh_rest_channel(float value, int exponent, float noise) {
#ifdef LITE_PARITY_BOUNDED_SH_ROUNDING
    const float scale = __uint_as_float(uint32_t(134 - exponent) << 23);
    const int rounded = __float2int_rd(__fmaf_rd(value, scale, noise + 0.5f));
    // The highest storage exponent may have been clamped.
    return static_cast<int8_t>(exponent == 120 ? max(-127, min(127, rounded)) : rounded);
#else
    return quantize_i8_sr(value, block_inverse_scale<7>(int8_t(exponent)), noise);
#endif
}

__device__ __forceinline__ char3 quantize_sh_rest_components(float3 value, ShRestExponent exp, float3 noise) {
    return make_char3(quantize_sh_rest_channel(value.x, sh_rest_channel_exponent(exp, 0), noise.x),
                      quantize_sh_rest_channel(value.y, sh_rest_channel_exponent(exp, 1), noise.y),
                      quantize_sh_rest_channel(value.z, sh_rest_channel_exponent(exp, 2), noise.z));
}

__device__ __forceinline__ float sh_rest_scale(int exponent) {
#ifdef LITE_PARITY_BOUNDED_SH_ROUNDING
    return __uint_as_float(uint32_t(max(0, exponent + 120)) << 23);
#else
    return block_scale<7>(int8_t(exponent));
#endif
}

__device__ __forceinline__ float3 decode_sh_rest_coeff(uint16_t rg, int8_t b, ShRestExponent exp) {
    const float sr = sh_rest_scale(sh_rest_channel_exponent(exp, 0));
    const float sg = sh_rest_scale(sh_rest_channel_exponent(exp, 1));
    const float sb = sh_rest_scale(sh_rest_channel_exponent(exp, 2));
    const int8_t qr = static_cast<int8_t>(rg & 0xffu);
    const int8_t qg = static_cast<int8_t>((rg >> 8) & 0xffu);
    return make_float3(float(qr) * sr, float(qg) * sg, float(b) * sb);
}

__device__ __forceinline__ float3 load_sh_rest_coeff_exp(
    const uint16_t* __restrict__ sh_rg, const int8_t* __restrict__ sh_b,
    int64_t cap, int k, int idx, ShRestExponent exp) {
    const int64_t off = int64_t(k) * cap + idx;
    return decode_sh_rest_coeff(sh_rg[off], sh_b[off], exp);
}

// Returns new_exp for this coefficient k; caller updates warp-register exponent and stores once!
__device__ __forceinline__ ShRestExponent store_sh_rest_coeff_warp_reg(
    uint16_t* __restrict__ sh_rg, int8_t* __restrict__ sh_b,
    int64_t cap, int k, int idx, int n, bool active,
    float3 val, uint16_t old_rg, int8_t old_b, ShRestExponent old_exp, uint32_t step) {
    const bool valid = (idx < n);
    const ShRestExponent new_exp = sh_rest_group_exponent(val, valid);
    const bool exp_changed = (new_exp != old_exp);

    uint16_t new_rg = old_rg;
    int8_t new_b = old_b;
    if (valid && (active || exp_changed)) {
        const float2 ns = sr_noise2(step, uint32_t(idx), uint32_t(32 + k));
#ifdef LITE_PARITY_BOUNDED_SH_ROUNDING
        const float third = sr_noise(step, uint32_t(idx), uint32_t(64 + k));
        const char3 encoded = quantize_sh_rest_components(val, new_exp, make_float3(ns.x, ns.y, third));
#else
        const char3 encoded = quantize_sh_rest_components(val, new_exp, make_float3(ns.x, -ns.x, ns.y));
#endif
        new_rg = pack_rg(encoded.x, encoded.y);
        new_b = encoded.z;
    }

    if (valid) {
        const int64_t off = int64_t(k) * cap + idx;
        if (new_rg != old_rg) sh_rg[off] = new_rg;
        if (new_b != old_b) sh_b[off] = new_b;
    }
    return new_exp;
}

// ============================================================================
// 2. Warp-32 Grouped-Exponent Scalar Adam (Register-Exponent Version!)
// ============================================================================
__device__ __forceinline__ float geom_adam_step_warp_reg(
    uint16_t* __restrict__ mv_plane,
    uint16_t old_exp_pair, uint16_t& new_exp_pair,
    int idx, int n, bool active, float grad,
    float lr, float beta1, float beta2, float inv_root_b2, float eps_raw,
    uint32_t step, uint32_t stream_id, float* out_v_root = nullptr) {
    const bool valid = (idx < n);
    const int8_t old_em = static_cast<int8_t>(old_exp_pair & 0xffu);
    const int8_t old_ev = static_cast<int8_t>((old_exp_pair >> 8) & 0xffu);
    const uint16_t old_word = valid ? mv_plane[idx] : 0u;
#ifdef LITE_PARITY_ADAM_GEOMETRY_FP8
    const auto decoded = decode_geometry_fp8(old_word, old_em, old_ev);
    float m = decoded.x;
    float vr = decoded.y;
#else
    const int8_t old_mq = static_cast<int8_t>(old_word & 0xffu);
    const uint8_t old_vq = static_cast<uint8_t>((old_word >> 8) & 0xffu);
    float m = float(old_mq) * block_scale<7>(old_em);
    float vr = float(old_vq) * block_scale<8>(old_ev);
#endif
    float delta = 0.f;

    if (active && valid) {
        m = fmaf(beta1, m, (1.f - beta1) * grad);
        vr = sqrtf(fmaf(beta2, vr * vr, (1.f - beta2) * grad * grad));
        delta = -lr * m * adam_reciprocal(fmaf(vr, inv_root_b2, eps_raw));
    }
    if (out_v_root) *out_v_root = vr;

#ifdef LITE_PARITY_ADAM_GEOMETRY_FP8
    const int8_t new_em = moment_fp8_exponent(warp_max_nonneg(valid ? fabsf(m) : 0.f));
    const int8_t new_ev = moment_fp8_exponent(warp_max_nonneg(valid ? vr : 0.f));
#else
    const int8_t new_em = block_exponent_from_max(warp_max_nonneg(valid ? fabsf(m) : 0.f));
    const int8_t new_ev = block_exponent_from_max(warp_max_nonneg(valid ? vr : 0.f));
#endif
    new_exp_pair = pack_exp_pair(new_em, new_ev);

    if (valid) {
        const bool m_upd = active || (new_em != old_em);
        const bool v_upd = active || (new_ev != old_ev);
        if (m_upd || v_upd) {
            const float ns = sr_noise(step, uint32_t(idx), stream_id);
#ifdef LITE_PARITY_ADAM_GEOMETRY_FP8
            const uint16_t new_word = encode_geometry_fp8(m, vr, new_em, new_ev, ns + 0.5f);
#else
            const int8_t new_mq = m_upd ? quantize_i8_sr(m, block_inverse_scale<7>(new_em), ns) : old_mq;
            uint8_t new_vq = v_upd ? quantize_u8_sr(vr, block_inverse_scale<8>(new_ev), -ns) : old_vq;
            if (v_upd && vr > 0.f && new_vq == 0u) new_vq = 1u;
            const uint16_t new_word = static_cast<uint16_t>(static_cast<uint8_t>(new_mq))
                                    | (static_cast<uint16_t>(new_vq) << 8);
#endif
            if (new_word != old_word) mv_plane[idx] = new_word;
        }
    }
    return delta;
}

// ============================================================================
// 3. Warp-32 Grouped-Exponent RGB Adam (Register-Exponent Version!)
// ============================================================================
#ifdef LITE_PARITY_ADAM_SH_FP8
using ShMomentExponent = uint32_t;

__device__ __forceinline__ float4 decode_sh_moments(uint32_t word, ShMomentExponent exps) {
    const auto rg = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(uint16_t(word), __NV_E4M3)));
    const auto bv = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(uint16_t(word >> 16), __NV_E4M3)));
    return make_float4(rg.x * pow2_fast(int8_t(exps)), rg.y * pow2_fast(int8_t(exps >> 8)),
                       bv.x * pow2_fast(int8_t(exps >> 16)), bv.y * pow2_fast(int8_t(exps >> 24)));
}

__device__ __forceinline__ ShMomentExponent sh_moment_exponents(float4 m, bool valid) {
    const auto er = uint8_t(moment_fp8_exponent(warp_max_nonneg(valid ? fabsf(m.x) : 0.f)));
    const auto eg = uint8_t(moment_fp8_exponent(warp_max_nonneg(valid ? fabsf(m.y) : 0.f)));
    const auto eb = uint8_t(moment_fp8_exponent(warp_max_nonneg(valid ? fabsf(m.z) : 0.f)));
    const auto ev = uint8_t(moment_fp8_exponent(warp_max_nonneg(valid ? m.w : 0.f)));
    return uint32_t(er) | (uint32_t(eg) << 8) | (uint32_t(eb) << 16) | (uint32_t(ev) << 24);
}

__device__ __forceinline__ uint32_t encode_sh_moments(float4 m, ShMomentExponent exps, float uniform) {
    const auto rg = make_float2(m.x * pow2_fast(-int8_t(exps)), m.y * pow2_fast(-int8_t(exps >> 8)));
    const auto bv = make_float2(m.z * pow2_fast(-int8_t(exps >> 16)),
                                round_fp8_root(m.w * pow2_fast(-int8_t(exps >> 24)), uniform));
    return uint32_t(__nv_cvt_float2_to_fp8x2(rg, __NV_SATFINITE, __NV_E4M3))
        | (uint32_t(__nv_cvt_float2_to_fp8x2(bv, __NV_SATFINITE, __NV_E4M3)) << 16);
}

#else
using ShMomentExponent = uint16_t;
#endif

__device__ __forceinline__ ShMomentExponent initial_sh_moment_exponents() {
    return static_cast<ShMomentExponent>(0x82828282u);
}

template <bool Preloaded = false>
__device__ __forceinline__ float3 sh_rgb_adam_step_warp_reg(
    uint32_t* __restrict__ mv_plane,
    ShMomentExponent old_exp_pair, ShMomentExponent& new_exp_pair,
    int idx, int n, bool active, float3 g,
    float lr, float beta1, float beta2, float inv_root_b2, float eps_raw,
    uint32_t step, uint32_t stream_id, uint32_t preloaded_moment = 0u) {
    const bool valid = (idx < n);
    const uint32_t old_word = Preloaded ? preloaded_moment : (valid ? mv_plane[idx] : 0u);
#ifdef LITE_PARITY_ADAM_SH_FP8
    const auto m = decode_sh_moments(old_word, old_exp_pair);
    float mr = m.x, mg = m.y, mb = m.z, vr = m.w;
#else
    const int8_t old_em = static_cast<int8_t>(old_exp_pair & 0xffu);
    const int8_t old_ev = static_cast<int8_t>((old_exp_pair >> 8) & 0xffu);

    const float sc_m = block_scale<7>(old_em);
    const float sc_v = block_scale<8>(old_ev);
    float mr = float(static_cast<int8_t>(old_word & 0xffu)) * sc_m;
    float mg = float(static_cast<int8_t>((old_word >> 8) & 0xffu)) * sc_m;
    float mb = float(static_cast<int8_t>((old_word >> 16) & 0xffu)) * sc_m;
    float vr = float(static_cast<uint8_t>((old_word >> 24) & 0xffu)) * sc_v;
#endif

    float3 delta = make_float3(0.f, 0.f, 0.f);
    if (active && valid) {
        const float one_m_b1 = 1.f - beta1;
        const float w_b2 = (1.f - beta2) * (1.f / 3.f);
        mr = fmaf(beta1, mr, one_m_b1 * g.x);
        mg = fmaf(beta1, mg, one_m_b1 * g.y);
        mb = fmaf(beta1, mb, one_m_b1 * g.z);
        const float g2 = g.x * g.x + g.y * g.y + g.z * g.z;
        vr = sqrtf(fmaf(beta2, vr * vr, w_b2 * g2));
        const float step_inv = -lr * adam_reciprocal(fmaf(vr, inv_root_b2, eps_raw));
        delta = make_float3(step_inv * mr, step_inv * mg, step_inv * mb);
    }

#ifdef LITE_PARITY_ADAM_SH_FP8
    const auto updated = make_float4(mr, mg, mb, vr);
    new_exp_pair = sh_moment_exponents(updated, valid);
    if (valid && (active || new_exp_pair != old_exp_pair)) {
        const float uniform = sr_noise(step, uint32_t(idx), stream_id) + 0.5f;
        const uint32_t word = encode_sh_moments(updated, new_exp_pair, uniform);
        if (word != old_word) mv_plane[idx] = word;
    }
#else
    const float lane_max_m = valid ? fmaxf(fabsf(mr), fmaxf(fabsf(mg), fabsf(mb))) : 0.f;
    const int8_t new_em = block_exponent_from_max(warp_max_nonneg(lane_max_m));
    const int8_t new_ev = block_exponent_from_max(warp_max_nonneg(valid ? vr : 0.f));
    new_exp_pair = pack_exp_pair(new_em, new_ev);

    if (valid) {
        const bool m_upd = active || (new_em != old_em);
        const bool v_upd = active || (new_ev != old_ev);
        if (m_upd || v_upd) {
            const float inv_m = block_inverse_scale<7>(new_em);
            const float2 ns = sr_noise2(step, uint32_t(idx), stream_id);
            const uint32_t b0 = m_upd ? static_cast<uint8_t>(quantize_i8_sr(mr, inv_m, ns.x)) : (old_word & 0xffu);
            const uint32_t b1 = m_upd ? static_cast<uint8_t>(quantize_i8_sr(mg, inv_m, -ns.x)) : ((old_word >> 8) & 0xffu);
            const uint32_t b2 = m_upd ? static_cast<uint8_t>(quantize_i8_sr(mb, inv_m, ns.y)) : ((old_word >> 16) & 0xffu);
            uint8_t vq = v_upd ? quantize_u8_sr(vr, block_inverse_scale<8>(new_ev), -ns.y) : static_cast<uint8_t>((old_word >> 24) & 0xffu);
            if (v_upd && vr > 0.f && vq == 0u) vq = 1u;
            const uint32_t b3 = static_cast<uint32_t>(vq);
            const uint32_t new_word = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            if (new_word != old_word) mv_plane[idx] = new_word;
        }
    }
#endif
    return delta;
}

}  // namespace planar_adam
}  // namespace lite_raster
