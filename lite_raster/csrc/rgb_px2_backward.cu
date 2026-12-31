// Stage 3: Clean-room 1-warp (32-thread) persistent columnar MMA backward rasterizer
// for lite_raster's vertical __half2 (px2) pipeline.
// - Two independent 16-lane half-warps per warp; each lane owns one 8-pixel column (4 __half2 pairs).
// - Coalesced cp.async staging of up to 64 Px2Splat records (4,096 B smem/warp).
// - Half-warp partner work-stealing on queue exhaustion.
// - Tensor Core mma.sync.aligned.m16n8k16 / m16n8k8 column reduction (<= 80 regs, 0 spill).
// - Native template<bool AbsGrad, bool Moments, bool FreqStats, bool Background> preserving
//   lite_raster's absgrad, 6-scalar second-moment (moments), and frequency max-T statistics.
#include <cuda_fp16.h>
#include <cuda/atomic>
#include <cuda_pipeline.h>
#include <cuda_runtime.h>
#include <type_traits>
#include "px2_w2.cuh"

namespace lite_raster {
namespace px2 {
namespace {

constexpr uint32_t kFullMask = 0xffffffffu;
constexpr uint32_t kLowHalfMask = 0x0000ffffu;
constexpr uint32_t kHighHalfMask = 0xffff0000u;

__device__ __forceinline__ void prefetch_l2(const void* addr) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(addr));
}

template <uint32_t Bit>
__device__ __forceinline__ float lane_select(uint32_t lane, float a, float b) {
    uint32_t r;
    asm("{ .reg .pred p; .reg .b32 t; and.b32 t, %1, %2; setp.ne.b32 p, t, 0; selp.b32 %0, %3, %4, p; }"
        : "=r"(r)
        : "r"(lane), "n"(Bit), "r"(__float_as_uint(a)), "r"(__float_as_uint(b)));
    return __uint_as_float(r);
}

__device__ __forceinline__ float4 mma_16x8x16(__half2 a0, __half2 a1, __half2 a2, __half2 a3,
                                              uint32_t b0, uint32_t b1) {
    float4 d;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
        : "=f"(d.x), "=f"(d.y), "=f"(d.z), "=f"(d.w)
        : "r"(half2_bits(a0)), "r"(half2_bits(a1)), "r"(half2_bits(a2)), "r"(half2_bits(a3)),
          "r"(b0), "r"(b1), "f"(0.0f));
    return d;
}

__device__ __forceinline__ float4 mma_16x8x8(__half2 a0, __half2 a1, uint32_t b) {
    float4 d;
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};"
        : "=f"(d.x), "=f"(d.y), "=f"(d.z), "=f"(d.w)
        : "r"(half2_bits(a0)), "r"(half2_bits(a1)), "r"(b), "f"(0.0f));
    return d;
}

struct ReduceLaneCfg {
    char* base;
    uint32_t stride_bytes;
    float scale;
    uint32_t color_w;
    uint32_t moment_w;
    uint32_t quad_w;
    uint8_t is_opacity;
    uint8_t enabled;
};

template <bool AbsGrad, bool LogConic>
__device__ __forceinline__ ReduceLaneCfg make_reduce_cfg(uint32_t lane, const Px2BackwardArgs& a) {
    ReduceLaneCfg cfg{};
    const int n = int(lane >> 2);
    const int j = n >> 1;
    const int jd = int(lane & 3u);
    auto w16 = [](int v) -> uint32_t { return half2_bits(__float2half2_rn(float(v))); };
    cfg.color_w = w16(n == 6 ? 1 : 0);
    cfg.moment_w = w16(n == 6 ? 0 : ((n & 1) == 0 || n == 7 ? 1 : (j - jd)));
    cfg.quad_w = w16((n & 1) == 0 ? (jd - j) * (jd - j) : 1);

    const float base_s = kHalfColorInvScale * a.inv_grad_scale;
    const float xy_mul_x = a.xy_grad_ndc ? (0.5f * float(a.W)) : 1.0f;
    const float xy_mul_y = a.xy_grad_ndc ? (0.5f * float(a.H)) : 1.0f;
    constexpr float mean_units = LogConic ? -1.0f / kHalfLog2e : 1.0f;
    constexpr float abs_units = LogConic ? 1.0f / kHalfLog2e : 1.0f;

    const uint32_t c = lane & 15u;
    cfg.enabled = 1u;
    cfg.is_opacity = 0u;
    const bool packed = (a.d_packed != nullptr);
    float* const pbase = reinterpret_cast<float*>(a.d_packed);
    switch (c) {
        case 0:  // d_xy.x
            cfg.base = reinterpret_cast<char*>(packed ? (pbase + 0) : a.d_xy);
            cfg.stride_bytes = packed ? 32u : 8u;
            cfg.scale = -base_s * xy_mul_x * mean_units;
            break;
        case 8:  // d_xy.y
            cfg.base = reinterpret_cast<char*>(packed ? (pbase + 1) : (a.d_xy + 1));
            cfg.stride_bytes = packed ? 32u : 8u;
            cfg.scale = -base_s * xy_mul_y * mean_units;
            break;
        case 4:  // d_conic.x (A): -0.5 * sum(d_ln_alpha * dx^2)
            cfg.base = reinterpret_cast<char*>(packed ? (pbase + 2) : a.d_conic);
            cfg.stride_bytes = packed ? 32u : 12u;
            cfg.scale = -0.5f * base_s;
            break;
        case 12: // d_conic.y (B): -1.0 * sum(d_ln_alpha * dx * dy) (lite_raster convention)
            cfg.base = reinterpret_cast<char*>(packed ? (pbase + 3) : (a.d_conic + 1));
            cfg.stride_bytes = packed ? 32u : 12u;
            cfg.scale = -1.0f * base_s;
            break;
        case 1:  // d_conic.z (C): -0.5 * sum(d_ln_alpha * dy^2)
            cfg.base = reinterpret_cast<char*>(packed ? (pbase + 4) : (a.d_conic + 2));
            cfg.stride_bytes = packed ? 32u : 12u;
            cfg.scale = -0.5f * base_s;
            break;
        case 7:  // d_opacity: sum(d_ln_alpha) / opacity
            cfg.base = reinterpret_cast<char*>(a.d_opacity);
            cfg.stride_bytes = 4u;
            cfg.scale = base_s;
            cfg.is_opacity = 1u;
            break;
        case 3:  // d_color.r
            cfg.base = reinterpret_cast<char*>(packed ? (pbase + 5) : a.d_color);
            cfg.stride_bytes = packed ? 32u : 12u;
            cfg.scale = base_s;
            break;
        case 11: // d_color.g
            cfg.base = reinterpret_cast<char*>(packed ? (pbase + 6) : (a.d_color + 1));
            cfg.stride_bytes = packed ? 32u : 12u;
            cfg.scale = base_s;
            break;
        case 15: // d_color.b
            cfg.base = reinterpret_cast<char*>(packed ? (pbase + 7) : (a.d_color + 2));
            cfg.stride_bytes = packed ? 32u : 12u;
            cfg.scale = base_s;
            break;
        case 2:  // d_absgrad.x
            cfg.enabled = (AbsGrad && a.d_absgrad) ? 1u : 0u;
            cfg.base = reinterpret_cast<char*>(a.d_absgrad);
            cfg.stride_bytes = 8u;
            cfg.scale = base_s * xy_mul_x * abs_units;
            break;
        case 10: // d_absgrad.y
            cfg.enabled = (AbsGrad && a.d_absgrad) ? 1u : 0u;
            cfg.base = reinterpret_cast<char*>(a.d_absgrad + 1);
            cfg.stride_bytes = 8u;
            cfg.scale = base_s * xy_mul_y * abs_units;
            break;
        default:
            cfg.enabled = 0u;
            break;
    }
    return cfg;
}

__device__ __forceinline__ __half2 rgb_dot(const __half2 c[3], const __half2 dlp[3], __half2 init) {
    __half2 d = __hfma2(c[0], dlp[0], init);
    d = __hfma2(c[1], dlp[1], d);
    return __hfma2(c[2], dlp[2], d);
}

struct ColSums {
    __half2 grad_c[3];
    __half2 w0, w1, w2;
    __half2 weighted[4];
    __half2 s_ax, s_ay;
    uint32_t maxt_hit;
};

struct MomentSums {
    float xx, xy, yy, samples;
};

#ifdef LITE_PARITY_BACKWARD_FIRST_PAIR_INIT
constexpr bool kFirstPairInitializesGradients = true;
#else
constexpr bool kFirstPairInitializesGradients = false;
#endif

#ifdef LITE_PARITY_BACKWARD_SHARED_HALF_INPUTS
constexpr bool kShareHalfInputs = true;
#else
constexpr bool kShareHalfInputs = false;
#endif

struct AbsoluteGradientHalfInputs {
    __half2 conic_y, conic_z, x0, y0;
};

__device__ __forceinline__ __half2 rgb_dot_packed(__half2 sp_rg, __half2 sp_bo, const __half2 dlp[3], __half2 init) {
    __half2 d = __hfma2(__half2half2(__low2half(sp_rg)), dlp[0], init);
    d = __hfma2(__half2half2(__high2half(sp_rg)), dlp[1], d);
    return __hfma2(__half2half2(__low2half(sp_bo)), dlp[2], d);
}

template <bool AbsGrad, bool Moments, bool FreqStats, int P, bool ReferenceMath = false>
__device__ __forceinline__ void eval_pair(
    float p0_base, float diff1, float qz, float dx, float dy0, float3 conic,
    float abs_x0, float abs_y0, float mom_scale, const AbsoluteGradientHalfInputs& abs_inputs,
    __half2 sp_rg, __half2 sp_bo, const __half2 color[3], const __half2 dlp[3],
    __half2& T, __half2& rec, uint32_t live_mask,
    __half2 h_maxt_thresh,
    ColSums& sums, MomentSums& ms) {

    float pw0, pw1;
    if constexpr (P == 0) {
        pw0 = p0_base;
        pw1 = p0_base + diff1;
    } else {
        constexpr float n = float(2 * P);
        pw0 = fmaf(n * (n - 1.f), qz, fmaf(n, diff1, p0_base));
        pw1 = pw0 + fmaf(2.f * n, qz, diff1);
    }
    const __half2 pw = __floats2half2_rn(pw0, pw1);
#ifdef LITE_RASTER_PX2_AUTOGRAD
    // Rounding at log2(1/255) expands the support of large, shallow splats.
    const uint32_t above_minimum = (pw0 >= kMinAlphaLog2 ? kLowHalfMask : 0u) |
                                   (pw1 >= kMinAlphaLog2 ? kHighHalfMask : 0u);
    const uint32_t valid = live_mask & above_minimum;
#else
    const uint32_t valid = live_mask & h2_ge_mask(pw, __float2half2_rn(kMinAlphaLog2));
#endif
    constexpr bool InitializeGradients = kFirstPairInitializesGradients && P == 0;
    if constexpr ((!ReferenceMath && !InitializeGradients) || P != 0)
        if (!__any_sync(kFullMask, valid != 0u)) return;

#ifdef LITE_RASTER_PX2_AUTOGRAD
    const __half2 alpha = half2_mask(__hmin2(h2_exp2(pw), __float2half2_rn(kMaxAlpha)), valid);
#else
    const __half2 alpha = half2_mask(h2_exp2(pw), valid);
#endif
    const __half2 reci = h2_rcp(__hsub2(__float2half2_rn(1.f), alpha));
    T = __hmul2(T, reci);
    if constexpr (ReferenceMath) T = __hmin2(__float2half2_rn(kHalfColorScale), T);
    const __half2 w = __hmul2(alpha, T);

    #pragma unroll
    for (int channel = 0; channel < 3; ++channel) {
        if constexpr (InitializeGradients)
            sums.grad_c[channel] = __hmul2(w, dlp[channel]);
        else if constexpr (ReferenceMath)
            sums.grad_c[channel] = __hadd2(sums.grad_c[channel], __hmul2(w, dlp[channel]));
        else
            sums.grad_c[channel] = __hfma2(w, dlp[channel], sums.grad_c[channel]);
    }

    const __half2 delta = (ReferenceMath || kShareHalfInputs) ? rgb_dot(color, dlp, __hneg2(rec))
                                                             : rgb_dot_packed(sp_rg, sp_bo, dlp, __hneg2(rec));
    rec = __hfma2(alpha, delta, rec);
#ifdef LITE_RASTER_PX2_AUTOGRAD
    const float log_cap = __log2f(kMaxAlpha);
    const uint32_t below_cap = (pw0 <= log_cap ? kLowHalfMask : 0u) | (pw1 <= log_cap ? kHighHalfMask : 0u);
    const __half2 d_ln = half2_mask(__hmul2(w, delta), below_cap);
#else
    const __half2 d_ln = __hmul2(w, delta);
#endif

    sums.weighted[P] = d_ln;
    const __half2 rows = __floats2half2_rn(float(2 * P), float(2 * P + 1));
    const __half2 rows2 = __floats2half2_rn(float(4 * P * P), float((2 * P + 1) * (2 * P + 1)));
    if constexpr (InitializeGradients) {
        sums.w0 = d_ln;
        sums.w1 = __hmul2(rows, d_ln);
        sums.w2 = sums.w1;
    } else {
        sums.w0 = __hadd2(sums.w0, d_ln);
        sums.w1 = __hfma2(rows, d_ln, sums.w1);
        sums.w2 = __hfma2(rows2, d_ln, sums.w2);
    }

    if constexpr (AbsGrad) {
        const __half2 ad = __habs2(d_ln);
        const __half2 cy = kShareHalfInputs ? abs_inputs.conic_y : __float2half2_rn(conic.y);
        const __half2 cz = kShareHalfInputs ? abs_inputs.conic_z : __float2half2_rn(conic.z);
        const __half2 x0 = kShareHalfInputs ? abs_inputs.x0 : __float2half2_rn(abs_x0);
        const __half2 y0 = kShareHalfInputs ? abs_inputs.y0 : __float2half2_rn(abs_y0);
        const __half2 bx = __hfma2(__hneg2(rows), cy, x0);
        const __half2 by = __hfma2(__hneg2(rows), cz, y0);
        if constexpr (InitializeGradients) {
            sums.s_ax = __hmul2(ad, __habs2(bx));
            sums.s_ay = __hmul2(ad, __habs2(by));
        } else {
            sums.s_ax = __hfma2(ad, __habs2(bx), sums.s_ax);
            sums.s_ay = __hfma2(ad, __habs2(by), sums.s_ay);
        }
    }
    if constexpr (Moments) {
        if (valid) {
            const float2 dl = __half22float2(d_ln);
            if (valid & kLowHalfMask) {
                const float dy = dy0 - float(2 * P);
                const float s = -dl.x * mom_scale;
                const float gx = s * (conic.x * dx + conic.y * dy);
                const float gy = s * (conic.y * dx + conic.z * dy);
                ms.xx += gx * gx;
                ms.xy += gx * gy;
                ms.yy += gy * gy;
                ms.samples += 1.f;
            }
            if (valid & kHighHalfMask) {
                const float dy = dy0 - float(2 * P + 1);
                const float s = -dl.y * mom_scale;
                const float gx = s * (conic.x * dx + conic.y * dy);
                const float gy = s * (conic.y * dx + conic.z * dy);
                ms.xx += gx * gx;
                ms.xy += gx * gy;
                ms.yy += gy * gy;
                ms.samples += 1.f;
            }
        }
    }
    if constexpr (FreqStats) {
        const uint32_t hit = h2_gt_mask(T, h_maxt_thresh) & valid;
        if constexpr (InitializeGradients) sums.maxt_hit = hit;
        else sums.maxt_hit |= hit;
    }
}

// The first nonzero contribution writes the whole gradient record. Publish it
// before other warps atomically add to it or a later kernel reads it.
__device__ __forceinline__ bool scatter_initial_gradient(const Px2BackwardArgs& a, const ReduceLaneCfg& cfg,
                                                        uint32_t lane, int gid, uint32_t ready,
                                                        uintptr_t address, float value) {
    const uint32_t leader = lane & 16u;
    const uint32_t votes = __ballot_sync(kFullMask, cfg.enabled && !cfg.is_opacity && value != 0.f);
    const bool live = ((votes >> leader) & 0xffffu) != 0u;
    uint32_t role = 0;
    if (live && lane == leader) {
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device> stamp(a.gradient_epoch[gid]);
        uint32_t old = stamp.load(cuda::memory_order_acquire);
        if (old != ready) {
            const uint32_t writing = ready | 1u;
            const bool claimed = old != writing
                && stamp.compare_exchange_strong(old, writing, cuda::memory_order_acq_rel);
            role = claimed ? 1u : (old == ready ? 0u : 2u);
        }
    }
    role = __shfl_sync(kFullMask, role, leader);
    if (__any_sync(kFullMask, role != 0u)) {
        if (role == 1u && cfg.enabled && !cfg.is_opacity)
            *reinterpret_cast<float*>(address) = value;
        __syncwarp();
        if (role == 1u && lane == leader) {
            cuda::atomic_ref<uint32_t, cuda::thread_scope_device> stamp(a.gradient_epoch[gid]);
            stamp.store(ready, cuda::memory_order_release);
        }
        // Release any record owned by this warp before it waits for another.
        __syncwarp();
        if (role == 2u && lane == leader) {
            cuda::atomic_ref<uint32_t, cuda::thread_scope_device> stamp(a.gradient_epoch[gid]);
            while (stamp.load(cuda::memory_order_acquire) != ready) {
                __nanosleep(32);
            }
        }
        __syncwarp();
    }
    return role == 1u && !cfg.is_opacity;
}

template <bool AbsGrad, bool Moments, bool FreqStats, bool Epoch, bool BucketAddresses>
__device__ __forceinline__ void reduce_and_scatter(
    const ReduceLaneCfg& cfg, const Px2BackwardArgs& a, uint32_t lane,
    int gid, int op_gid, uint32_t ready, float dx, float dy0, float3 conic, float log2_op,
    const ColSums& sums, const MomentSums& ms) {

    // 3 Tensor Core MMA instructions reduce all 16 columns for BOTH half-warps simultaneously!
    const float4 d1 = mma_16x8x16(sums.grad_c[0], sums.grad_c[1], sums.w0, sums.w1, cfg.color_w, cfg.moment_w);
    const float4 d2 = mma_16x8x8(sums.w0, sums.w1, cfg.quad_w);
    __half2 w2 = sums.w2;
    const bool repair = !w2_is_finite(w2);
    float4 d3;
    float P0;
    if (__any_sync(kFullMask, repair)) {
        // Repair only overflowing halfwords. Sum their scaled contribution
        // separately so the other halfword and the color reduction keep their scale.
        unsigned scaled = 0u;
        unsigned upstream = 0u;
        if (repair) w2 = w2_repair<kFirstPairInitializesGradients>(sums.weighted, w2, scaled, upstream);
        const __half2 zero = __float2half2_rn(0.f);
        d3 = mma_16x8x8(w2_select(scaled, zero, w2), sums.grad_c[2], cfg.quad_w);
        const __half2 rescaled = w2_select(scaled, w2, zero);
        P0 = d3.y + mma_16x8x8(rescaled, zero, cfg.quad_w).y * 0x1p7f;
    } else {
        d3 = mma_16x8x8(w2, sums.grad_c[2], cfg.quad_w);
        P0 = d3.y;
    }

    const float G0 = d1.x, G1 = d1.y, H0 = d1.z, H1 = d1.w;
    const float G2 = d2.x;
    const float U = fmaf(dy0, G0, -H0);
    const float V = fmaf(dx, G0, G1);
    const float mean_x = fmaf(conic.x, V, conic.y * U);
    const float mean_y = fmaf(conic.z, U, conic.y * V);
    const float conic_a = fmaf(dx, V + G1, G2);
    const float conic_b = fmaf(dy0, V, -fmaf(dx, H0, H1));
    const float conic_c = fmaf(dy0, U - H0, P0);

    float s0, s1;
    if constexpr (AbsGrad) {
        const float4 d4 = mma_16x8x8(sums.s_ax, sums.s_ay, cfg.quad_w);
        s0 = lane_select<1u>(lane, lane_select<2u>(lane, d1.x, conic_c), lane_select<2u>(lane, d4.y, mean_x));
        s1 = lane_select<2u>(lane, lane_select<1u>(lane, d1.z, d4.w), mean_y);
    } else {
        s0 = lane_select<1u>(lane, lane_select<2u>(lane, d1.x, conic_c), mean_x);
        s1 = lane_select<1u>(lane, d1.z, mean_y);
    }
    const float s2 = lane_select<1u>(lane, d1.y, conic_a);
    const float s3 = lane_select<1u>(lane, d3.w, conic_b);

    float k0 = lane_select<4u>(lane, s2, s0);
    float k1 = lane_select<4u>(lane, s3, s1);
    k0 += __shfl_xor_sync(kFullMask, lane_select<4u>(lane, s0, s2), 4);
    k1 += __shfl_xor_sync(kFullMask, lane_select<4u>(lane, s1, s3), 4);
    float lane_sum = lane_select<8u>(lane, k1, k0);
    lane_sum += __shfl_xor_sync(kFullMask, lane_select<8u>(lane, k0, k1), 8);

    const uint32_t target_id = !BucketAddresses && cfg.is_opacity ? uint32_t(op_gid) : uint32_t(gid);
#ifdef LITE_PARITY_BACKWARD_FUSED_SCATTER_ADDRESS
    float opacity_ratio;
    const float exponent = cfg.is_opacity ? -log2_op : 0.f;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(opacity_ratio) : "f"(exponent));
    const float mult = cfg.scale * opacity_ratio;
    uintptr_t addr;
    asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(addr) :
        "r"(target_id), "r"(uint32_t(cfg.stride_bytes)), "l"(reinterpret_cast<uintptr_t>(cfg.base)));
#else
    float mult = cfg.scale;
    if (cfg.is_opacity) {
        float e2;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e2) : "f"(-log2_op));
        mult *= e2;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(cfg.base) + size_t(target_id) * size_t(cfg.stride_bytes);
#endif
    const float val = lane_sum * mult;
    bool initialized = false;
    if constexpr (Epoch)
        initialized = scatter_initial_gradient(a, cfg, lane, gid, ready, addr, val);
    asm volatile(
        "{ .reg .pred p; setp.ne.u32 p, %0, 0; setp.neu.and.f32 p, %2, 0f00000000, p;"
        " @p red.relaxed.gpu.global.add.f32 [%1], %2; }"
        :: "r"(uint32_t(cfg.enabled && !initialized)), "l"(addr), "f"(val));

    if constexpr (Moments) {
        // Reduce 6-scalar second-moment statistics across the 16-lane half-warp:
        // [gx (from lane 0), gy (from lane 8), xx, xy, yy, samples]
        float mxx = ms.xx, mxy = ms.xy, myy = ms.yy, msamp = ms.samples;
        #pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            mxx += __shfl_xor_sync(kFullMask, mxx, d);
            mxy += __shfl_xor_sync(kFullMask, mxy, d);
            myy += __shfl_xor_sync(kFullMask, myy, d);
            msamp += __shfl_xor_sync(kFullMask, msamp, d);
        }
        const int base_lane = int(lane & 16u);
        const float gx_tot = __shfl_sync(kFullMask, val, base_lane + 0);
        const float gy_tot = __shfl_sync(kFullMask, val, base_lane + 8);
        if ((lane & 15u) == 0u && msamp > 0.f && a.d_moments) {
            float* dst = a.d_moments + size_t(gid) * 6u;
            atomicAdd(dst + 0, gx_tot);
            atomicAdd(dst + 1, gy_tot);
            atomicAdd(dst + 2, mxx);
            atomicAdd(dst + 3, mxy);
            atomicAdd(dst + 4, myy);
            atomicAdd(dst + 5, msamp);
        }
    }

    if constexpr (FreqStats) {
        const uint32_t hit = __ballot_sync(kFullMask, sums.maxt_hit != 0u) >> (lane & 16u);
        if ((hit & 0xffffu) != 0u && (lane & 15u) == 0u && a.freq_max_t) {
            a.freq_max_t[gid] = 1.0f;
        }
    }
}

__device__ __forceinline__ uint32_t claim_bucket(uint32_t* counter, uint32_t lane, uint32_t leader) {
    __syncwarp();
    uint32_t w = 0u;
    if (lane == leader) w = atomicAdd(counter, 1u);
    return __shfl_sync(kFullMask, w, leader);
}

__device__ __forceinline__ void stage_splat_direct(const Px2BackwardArgs& a, int g, Px2Splat& dst) {
    dst.xy = a.xy[g];
    const float* c = a.conics + 3 * g;
    dst.c0 = c[0]; dst.c1 = c[1]; dst.c2 = c[2];
    dst.gid = g;
    const float* rgb = a.colors + 3 * g;
#ifdef LITE_RASTER_PX2_AUTOGRAD
    const float op = a.opacities[g];
#else
    const float op = fminf(a.opacities[g], kMaxAlpha);
#endif
    const float log2_op = (op >= kMinAlpha) ? __log2f(op) : -16.0f;
    dst.rg = __floats2half2_rn(rgb[0], rgb[1]);
    dst.bo = __floats2half2_rn(rgb[2], log2_op);
}

struct alignas(16) CompactSplatSlot {
    Px2CompactGeometry geometry;
    Px2CompactColor color;
    int gid;
};
static_assert(sizeof(CompactSplatSlot) == sizeof(Px2Splat));

template <bool AbsGrad, bool Moments, bool FreqStats, bool HasBg, bool Compact = false, bool Prepare = false, bool ReferenceMath = false, bool Epoch = false>
#if defined(LITE_PARITY_BACKWARD_LAUNCH_BOUND) || defined(LITE_RASTER_RGB_PORTABLE_GPU)
__global__ __launch_bounds__(32)
#else
__global__ __launch_bounds__(32, 24)
#endif
void rgb_px2_backward_kernel(Px2BackwardArgs a) {
#ifdef LITE_RASTER_PX2_AUTOGRAD
    a.inv_grad_scale = *a.device_inv_grad_scale;
#endif
#ifdef LITE_PARITY_BACKWARD_BUCKET_ADDRESSES
    constexpr bool BucketAddresses = Compact && !Epoch;
#else
    constexpr bool BucketAddresses = false;
#endif
#ifdef LITE_PARITY_LOG_CONIC_ADJOINT
    // Compact training already supplies log2-power conics. Convert the
    // positional gradient units once when building the reduction lanes.
    constexpr bool LogConic = Compact && !Moments;
#else
    constexpr bool LogConic = false;
#endif
    const BucketPlan plan = *a.plan;
    const uint32_t num_buckets = plan.total_buckets;
    if (num_buckets == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col = lane & 15u;
    const uint32_t my_half = lane >> 4;
    const int bucket_shift = int(plan.bucket_shift);
    const int bucket_len = 1 << bucket_shift;
    const uint32_t order_base = plan.order_base;

    // 4,096 B shared memory per warp: 2 half-warps * 64 Px2Splat (32 B each)
    using Slot = std::conditional_t<Compact, CompactSplatSlot, Px2Splat>;
    __shared__ Slot sm_slots[2 * kMaxBucketLen];

    ReduceLaneCfg cfg = make_reduce_cfg<AbsGrad, LogConic>(lane, a);
    const __half2 h_zero = __float2half2_rn(0.f);
    const __half2 h_maxt_thresh = FreqStats ? __float2half2_rn(a.max_t_threshold * kHalfColorScale) : h_zero;
    const float mom_scale = Moments ? (kHalfColorInvScale * a.inv_grad_scale) : 0.f;

    __half2 dlp[4][3];
    __half2 T[4], rec[4], live_end[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        T[p] = rec[p] = live_end[p] = h_zero;
        dlp[p][0] = dlp[p][1] = dlp[p][2] = h_zero;
    }

    float x_pix = 0.f, y_pix_base = 0.f;
    int slot_half = int(my_half);
    int slot_idx = BucketAddresses ? int(my_half) * kMaxBucketLen : 0;
    int cam_op_offset = 0;
    __half2 j_rel = h_zero;

    const int plane_tiles = a.tw * a.th;
    const int cam_stride = a.camera_row_stride ? *a.camera_row_stride : a.n_per_cam;
    const uint32_t gradient_ready = Epoch ? (*a.gradient_generation << 1) : 0;
    const uint32_t px2_count = uint32_t(px2_rows(a.H)) * uint32_t(a.W);

    for (;;) {
        // Refill any half-warp that finished its bucket
        const uint32_t need = __ballot_sync(kFullMask, half2_bits(j_rel) == 0u);
        if (need != 0u) {
            bool exhausted = false;
            for (uint32_t h = 0u; h < 2u; ++h) {
                if (((need >> (h * 16u)) & 1u) == 0u) continue;
                const bool owner = (my_half == h);
                Slot* const slots = sm_slots + h * kMaxBucketLen;

                for (;;) {
                    const uint32_t work = claim_bucket(a.work_counter, lane, h * 16u);
                    if (work >= num_buckets) {
                        exhausted = exhausted || owner;
                        break;
                    }
                    const uint32_t bucket = (work < order_base) ? work : a.bucket_order[work - order_base];
                    const uint32_t tile_id = a.bucket_to_tile[bucket];
                    if (tile_id == kDeadBucket) continue;

                    const uint32_t first_b = a.tile_bucket_off[tile_id];
                    const int b_begin = int((bucket - first_b) << bucket_shift);
                    const uint2 range = a.tile_ranges[tile_id];
                    const int b_end = min(min(b_begin + bucket_len, int(range.y - range.x)),
                                          int(a.max_contrib[tile_id]));
                    if (b_end <= b_begin) continue;
                    const int b_cnt = b_end - b_begin;

                    const int cam = int(tile_id) / plane_tiles;
                    const int local_tile = int(tile_id) - cam * plane_tiles;
                    const int ty = local_tile / a.tw;
                    const int tx = local_tile - ty * a.tw;

                    const int x = tx * kTileW + int(col);
                    // Both half-warps cooperate: owner loads top 4 rows (row_off=0), partner loads bottom 4 rows (row_off=4)
                    const int row_off = owner ? 0 : 4;
                    const int y_base = ty * kTileH + row_off;
                    const uint32_t state_base = uint32_t(cam) * 2u * px2_count;
                    const uint32_t px2_base = uint32_t(cam * 3) * px2_count;
                    const uint2* nc_pairs = reinterpret_cast<const uint2*>(a.n_contrib + state_base);

                    // Stage splats into shared memory (all 32 threads cooperate across up to 64 splats!)
                    if constexpr (Compact) {
                        #pragma unroll
                        for (int pass = 0; pass < 2; ++pass) {
                            const int s = int(lane) + 32 * pass;
                            if (s < b_cnt) {
                                const int g = a.pair_ids[range.x + b_end - 1 - s];
                                __pipeline_memcpy_async(&slots[s].geometry, &a.compact_geometry[g], 16);
                                __pipeline_memcpy_async(&slots[s].color, &a.compact_color[g], 8);
                                slots[s].gid = g;
                                prefetch_l2(a.d_packed + g);
                                prefetch_l2(a.d_opacity + (g - cam * cam_stride));
                            }
                        }
                        __pipeline_commit();
                    } else if (a.splats) {
                        #pragma unroll
                        for (int pass = 0; pass < 2; ++pass) {
                            const int s = int(lane) + 32 * pass;
                            if (s < b_cnt) {
                                const int g = a.pair_ids[range.x + b_end - 1 - s];
                                __pipeline_memcpy_async(&slots[s], &a.splats[g], 16);
                                __pipeline_memcpy_async(reinterpret_cast<char*>(&slots[s]) + 16,
                                                        reinterpret_cast<const char*>(&a.splats[g]) + 16, 16);
                                if (a.d_packed) prefetch_l2(a.d_packed + g);
                                else { prefetch_l2(a.d_xy + 2 * g); prefetch_l2(a.d_color + 3 * g); }
                                prefetch_l2(a.d_opacity + (a.opacity_shared_across_cams ? (g - cam * cam_stride) : g));
                            }
                        }
                        __pipeline_commit();
                    } else {
                        #pragma unroll
                        for (int pass = 0; pass < 2; ++pass) {
                            const int s = int(lane) + 32 * pass;
                            if (s < b_cnt) {
                                const int g = a.pair_ids[range.x + b_end - 1 - s];
                                stage_splat_direct(a, g, slots[s]);
                            }
                        }
                    }

                    // Load pixel states (2 vertical pairs = 4 rows per half-warp)
                    __half2 bg_h[3];
                    if constexpr (HasBg) {
                        const float* bg = a.bg_color + cam * 3;
#ifdef LITE_RASTER_PX2_AUTOGRAD
                        // Behind colors are divided by scaled T, so they are unscaled RGB.
                        bg_h[0] = __float2half2_rn(bg[0]);
                        bg_h[1] = __float2half2_rn(bg[1]);
                        bg_h[2] = __float2half2_rn(bg[2]);
#else
                        bg_h[0] = __float2half2_rn(bg[0] * kHalfColorScale);
                        bg_h[1] = __float2half2_rn(bg[1] * kHalfColorScale);
                        bg_h[2] = __float2half2_rn(bg[2] * kHalfColorScale);
#endif
                    }

                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int y = y_base + 2 * p;
                        uint2 words = make_uint2(0u, 0u);
                        const uint32_t px2_id = uint32_t((y >> 1) * a.W + x);
                        if (x < a.W && y < a.H) words = nc_pairs[px2_id];
#ifdef LITE_RASTER_PX2_AUTOGRAD
                        const auto* last_pairs = reinterpret_cast<const uint2*>(a.last_full) + uint32_t(cam) * px2_count;
                        const uint2 full = x < a.W && y < a.H ? last_pairs[px2_id] : make_uint2(0, 0);
                        const int last0 = int(full.x), last1 = int(full.y);
#else
                        const int last0 = int(words.x & kContributorMask);
                        const int last1 = (y + 1 < a.H) ? int(words.y & kContributorMask) : 0;
#endif
                        const __half exT0 = __ushort_as_half(uint16_t(words.x >> kContributorBits));
                        const __half exT1 = __ushort_as_half(uint16_t(words.y >> kContributorBits));

                        const bool live0 = last0 > b_begin;
                        const bool live1 = last1 > b_begin;
                        const uint32_t inside_mask = (live0 ? kLowHalfMask : 0u) | (live1 ? kHighHalfMask : 0u);
                        const bool beh0 = live0 && (last0 > b_begin + bucket_len);
                        const bool beh1 = live1 && (last1 > b_begin + bucket_len);
                        const uint32_t beh_mask = (beh0 ? kLowHalfMask : 0u) | (beh1 ? kHighHalfMask : 0u);

                        uint4 ck_pair = make_uint4(0u, 0u, 0u, 0u);
                        if (beh_mask != 0u) {
                            const uint32_t ck_idx = checkpoint_slot_offset(bucket, int(col), row_off + 2 * p);
                            ck_pair = *reinterpret_cast<const uint4*>(a.checkpoints + ck_idx);
                        }

                        __half T0 = live0 ? exT0 : __float2half_rn(0.f);
                        __half T1 = live1 ? exT1 : __float2half_rn(0.f);
                        __half pre0[3] = {__float2half_rn(0.f), __float2half_rn(0.f), __float2half_rn(0.f)};
                        __half pre1[3] = {__float2half_rn(0.f), __float2half_rn(0.f), __float2half_rn(0.f)};
                        if (beh0) unpack_checkpoint(make_uint2(ck_pair.x, ck_pair.y), T0, pre0);
                        if (beh1) unpack_checkpoint(make_uint2(ck_pair.z, ck_pair.w), T1, pre1);

                        const __half2 T_px2 = __halves2half2(T0, T1);
                        const __half end0 = __int2half_rn(live0 ? min(last0 - b_begin, bucket_len) : 0);
                        const __half end1 = __int2half_rn(live1 ? min(last1 - b_begin, bucket_len) : 0);
                        const __half2 end_px2 = __halves2half2(end0, end1);

                        __half2 dlp_px2[3];
                        __half2 behind_px2[3];
                        const __half2 inv_T = h2_rcp(__hmax2(T_px2, __float2half2_rn(1e-4f)));
                        #pragma unroll
                        for (int ch = 0; ch < 3; ++ch) {
                            const __half2 d_raw = (inside_mask != 0u) ? a.dL_dpx2[px2_base + ch * px2_count + px2_id] : h_zero;
                            dlp_px2[ch] = half2_mask(d_raw, inside_mask);
#ifdef LITE_RASTER_PX2_AUTOGRAD
                            __half2 out_c = h_zero;
                            if (beh_mask) {
                                const uint32_t area = uint32_t(a.W) * uint32_t(a.H);
                                const auto* output = a.rgb_image + uint32_t(cam * 3 + ch) * area + uint32_t(y) * a.W + x;
                                out_c = __floats2half2_rn(beh0 ? output[0] : 0.f, beh1 ? output[a.W] : 0.f);
                            }
#else
                            const __half2 out_c = (beh_mask != 0u) ? a.out_px2[px2_base + ch * px2_count + px2_id] : h_zero;
#endif
                            const __half2 pre_c = __halves2half2(pre0[ch], pre1[ch]);
                            const __half2 rest = __hfma2(out_c, __float2half2_rn(kHalfColorScale), __hneg2(pre_c));
                            const __half2 b_val = __hmul2(rest, inv_T);
                            if constexpr (HasBg) {
                                behind_px2[ch] = bits_half2((half2_bits(b_val) & beh_mask) | (half2_bits(bg_h[ch]) & ~beh_mask));
                            } else {
                                behind_px2[ch] = half2_mask(b_val, beh_mask);
                            }
                        }
                        __half2 rec_px2 = rgb_dot(behind_px2, dlp_px2, __float2half2_rn(0.f));
#ifdef LITE_RASTER_PX2_AUTOGRAD
                        if (a.dL_dalpha && inside_mask) {
                            const __half2 adjoint = half2_mask(a.dL_dalpha[uint32_t(cam) * px2_count + px2_id], inside_mask);
                            // A pixel that ended in an earlier bucket has no suffix here.
                            // Its nonzero exit T times the safe reciprocal can overflow in FP16.
                            const __half2 exit_T = half2_mask(__halves2half2(exT0, exT1), inside_mask);
                            const __half2 ratio = __hmul2(exit_T, inv_T);
                            rec_px2 = __hfma2(__hneg2(adjoint), ratio, rec_px2);
                        }
#endif

                        // Exchange bottom 4 rows from partner half-warp to owner half-warp
                        const uint32_t s_rec = __shfl_xor_sync(kFullMask, half2_bits(rec_px2), 16);
                        const uint32_t s_end = __shfl_xor_sync(kFullMask, half2_bits(end_px2), 16);
                        const uint32_t s_T   = __shfl_xor_sync(kFullMask, half2_bits(T_px2), 16);
                        const uint32_t s_d0  = __shfl_xor_sync(kFullMask, half2_bits(dlp_px2[0]), 16);
                        const uint32_t s_d1  = __shfl_xor_sync(kFullMask, half2_bits(dlp_px2[1]), 16);
                        const uint32_t s_d2  = __shfl_xor_sync(kFullMask, half2_bits(dlp_px2[2]), 16);

                        if (owner) {
                            rec[p] = rec_px2;           live_end[p] = end_px2;       T[p] = T_px2;
                            dlp[p][0] = dlp_px2[0];     dlp[p][1] = dlp_px2[1];      dlp[p][2] = dlp_px2[2];
                            rec[p + 2] = bits_half2(s_rec);
                            live_end[p + 2] = bits_half2(s_end);
                            T[p + 2] = bits_half2(s_T);
                            dlp[p + 2][0] = bits_half2(s_d0);
                            dlp[p + 2][1] = bits_half2(s_d1);
                            dlp[p + 2][2] = bits_half2(s_d2);
                        }
                    }

                    if (Compact || a.splats) __pipeline_wait_prior(0);
                    if constexpr (Prepare) {
                        auto* prepared = reinterpret_cast<Px2Splat*>(slots);
                        #pragma unroll
                        for (int pass = 0; pass < 2; ++pass) {
                            const int i = int(lane) + 32 * pass;
                            if (i >= b_cnt) continue;
                            const auto packed = slots[i];
                            prepared[i] = {packed.geometry.xy, __low2float(packed.geometry.q_ab),
                                           __high2float(packed.geometry.q_ab), __low2float(packed.geometry.q_c_opacity),
                                           packed.gid, packed.color.rg, packed.color.bo};
                        }
                    }
                    __syncwarp();

                    if (owner) {
                        x_pix = float(x) + a.pixel_offset;
                        y_pix_base = float(y_base) + a.pixel_offset;
                        const int opacity_rows = a.opacity_shared_across_cams ? (cam * cam_stride) : 0;
                        if constexpr (BucketAddresses) {
                            slot_idx = int(h) * kMaxBucketLen;
                            if (cfg.is_opacity) {
                                const auto base = reinterpret_cast<uintptr_t>(a.d_opacity);
                                cfg.base = reinterpret_cast<char*>(base - size_t(opacity_rows) * sizeof(float));
                            }
                        } else {
                            slot_half = int(h);
                            slot_idx = 0;
                            cam_op_offset = opacity_rows;
                        }
                        j_rel = __half2half2(__int2half_rn(b_cnt));
                    }
                    break;
                }
            }

            const uint32_t out_mask = __ballot_sync(kFullMask, exhausted);
            if (out_mask == kFullMask) return;
            if (out_mask != 0u) {
                // Idle half-warp steals bottom 4 rows (P = 2, 3) from busy partner half-warp!
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const uint32_t pT = __shfl_xor_sync(kFullMask, half2_bits(T[p + 2]), 16);
                    const uint32_t pR = __shfl_xor_sync(kFullMask, half2_bits(rec[p + 2]), 16);
                    const uint32_t pE = __shfl_xor_sync(kFullMask, half2_bits(live_end[p + 2]), 16);
                    const uint32_t pD0 = __shfl_xor_sync(kFullMask, half2_bits(dlp[p + 2][0]), 16);
                    const uint32_t pD1 = __shfl_xor_sync(kFullMask, half2_bits(dlp[p + 2][1]), 16);
                    const uint32_t pD2 = __shfl_xor_sync(kFullMask, half2_bits(dlp[p + 2][2]), 16);
                    if (exhausted) {
                        T[p] = bits_half2(pT); rec[p] = bits_half2(pR); live_end[p] = bits_half2(pE);
                        dlp[p][0] = bits_half2(pD0); dlp[p][1] = bits_half2(pD1); dlp[p][2] = bits_half2(pD2);
                    }
                    live_end[p + 2] = h_zero;
                }
                const float px_other = __shfl_xor_sync(kFullMask, x_pix, 16);
                const float py_other = __shfl_xor_sync(kFullMask, y_pix_base, 16);
                const int si_other = __shfl_xor_sync(kFullMask, slot_idx, 16);
                const uint32_t jr_other = __shfl_xor_sync(kFullMask, half2_bits(j_rel), 16);
                if constexpr (BucketAddresses) {
                    const auto base = reinterpret_cast<unsigned long long>(cfg.base);
                    const auto partner_base = __shfl_xor_sync(kFullMask, base, 16);
                    if (exhausted) cfg.base = reinterpret_cast<char*>(partner_base);
                } else {
                    const int sh_other = __shfl_xor_sync(kFullMask, slot_half, 16);
                    const int co_other = __shfl_xor_sync(kFullMask, cam_op_offset, 16);
                    if (exhausted) {
                        slot_half = sh_other;
                        cam_op_offset = co_other;
                    }
                }
                if (exhausted) {
                    x_pix = px_other;
                    y_pix_base = py_other + 4.0f;
                    slot_idx = si_other;
                    j_rel = bits_half2(jr_other);
                }
            }
        }

        // 2x unrolled splat step: overlaps LDS.128 of splat s+1 with HMMA+SHFL+RED of splat s!
        auto do_one_splat = [&]() {
            j_rel = __hsub2(j_rel, __float2half2_rn(1.f));
            using EvalSlot = std::conditional_t<Prepare, Px2Splat, Slot>;
            const Slot* const slots = sm_slots + (BucketAddresses ? 0 : slot_half * kMaxBucketLen);
            const EvalSlot sp = reinterpret_cast<const EvalSlot*>(slots)[slot_idx++];
            float2 xy;
            float3 conic;
            float qx, qy, qz;
            __half2 rg, bo;
            if constexpr (Prepare) {
                xy = sp.xy;
                qx = sp.c0;
                qy = sp.c1;
                qz = sp.c2;
                if constexpr (LogConic) conic = make_float3(qx, qy, qz);
                else conic = make_float3(qx / -kHalfLog2e, qy / -kHalfLog2e, qz / -kHalfLog2e);
                rg = sp.rg;
                bo = sp.bo;
            } else if constexpr (Compact) {
                xy = sp.geometry.xy;
                qx = __low2float(sp.geometry.q_ab);
                qy = __high2float(sp.geometry.q_ab);
                qz = __low2float(sp.geometry.q_c_opacity);
                if constexpr (LogConic) conic = make_float3(qx, qy, qz);
                else conic = make_float3(qx / -kHalfLog2e, qy / -kHalfLog2e, qz / -kHalfLog2e);
                rg = sp.color.rg;
                bo = sp.color.bo;
            } else {
                xy = sp.xy;
                conic = make_float3(sp.c0, sp.c1, sp.c2);
                qx = -kHalfLog2e * conic.x;
                qy = -kHalfLog2e * conic.y;
                qz = -kHalfLog2e * conic.z;
                rg = sp.rg;
                bo = sp.bo;
            }
            const float dx = xy.x - x_pix;
            const float dy0 = xy.y - y_pix_base;
            const float log2_op = __high2float(bo);
            const float K_t = qy * dx;
            const float Y_t = fmaf(qz, dy0, K_t);
            const float p0_base = fmaf(dx, qx * dx, fmaf(dy0, Y_t + K_t, log2_op));
            const float diff1 = fmaf(-2.f, Y_t, qz);

            __half2 colors[3]{};
            if constexpr (ReferenceMath || kShareHalfInputs) {
                colors[0] = __half2half2(__low2half(rg));
                colors[1] = __half2half2(__high2half(rg));
                colors[2] = __half2half2(__low2half(bo));
            }

            const float abs_x0 = AbsGrad ? fmaf(conic.y, dy0, conic.x * dx) : 0.f;
            const float abs_y0 = AbsGrad ? fmaf(conic.z, dy0, conic.y * dx) : 0.f;
            AbsoluteGradientHalfInputs abs_inputs{};
            if constexpr (AbsGrad && kShareHalfInputs) {
                abs_inputs.x0 = __float2half2_rn(abs_x0);
                abs_inputs.y0 = __float2half2_rn(abs_y0);
                if constexpr (Compact && !Prepare && LogConic) {
                    abs_inputs.conic_y = __half2half2(__high2half(sp.geometry.q_ab));
                    abs_inputs.conic_z = __half2half2(__low2half(sp.geometry.q_c_opacity));
                } else {
                    abs_inputs.conic_y = __float2half2_rn(conic.y);
                    abs_inputs.conic_z = __float2half2_rn(conic.z);
                }
            }

            ColSums sums;
            sums.weighted[0] = sums.weighted[1] = sums.weighted[2] = sums.weighted[3] = h_zero;
            if constexpr (!kFirstPairInitializesGradients) {
                sums.grad_c[0] = sums.grad_c[1] = sums.grad_c[2] = h_zero;
                sums.w0 = sums.w1 = sums.w2 = h_zero;
                sums.s_ax = sums.s_ay = h_zero;
                sums.maxt_hit = 0u;
            }
            MomentSums ms{0.f, 0.f, 0.f, 0.f};

            eval_pair<AbsGrad, Moments, FreqStats, 0, ReferenceMath>(
                p0_base, diff1, qz, dx, dy0, conic, abs_x0, abs_y0, mom_scale, abs_inputs,
                rg, bo, colors, dlp[0], T[0], rec[0], h2_lt_mask(j_rel, live_end[0]),
                h_maxt_thresh, sums, ms);
            eval_pair<AbsGrad, Moments, FreqStats, 1, ReferenceMath>(
                p0_base, diff1, qz, dx, dy0, conic, abs_x0, abs_y0, mom_scale, abs_inputs,
                rg, bo, colors, dlp[1], T[1], rec[1], h2_lt_mask(j_rel, live_end[1]),
                h_maxt_thresh, sums, ms);
            eval_pair<AbsGrad, Moments, FreqStats, 2, ReferenceMath>(
                p0_base, diff1, qz, dx, dy0, conic, abs_x0, abs_y0, mom_scale, abs_inputs,
                rg, bo, colors, dlp[2], T[2], rec[2], h2_lt_mask(j_rel, live_end[2]),
                h_maxt_thresh, sums, ms);
            eval_pair<AbsGrad, Moments, FreqStats, 3, ReferenceMath>(
                p0_base, diff1, qz, dx, dy0, conic, abs_x0, abs_y0, mom_scale, abs_inputs,
                rg, bo, colors, dlp[3], T[3], rec[3], h2_lt_mask(j_rel, live_end[3]),
                h_maxt_thresh, sums, ms);

            reduce_and_scatter<AbsGrad, Moments, FreqStats, Epoch, BucketAddresses>(
                cfg, a, lane, sp.gid, sp.gid - cam_op_offset, gradient_ready, dx, dy0, conic, log2_op, sums, ms);
        };

        uint32_t run = __reduce_min_sync(kFullMask, uint32_t(__half2int_rz(__low2half(j_rel))));
        #pragma unroll 1
        for (; run >= 2u; run -= 2u) {
            do_one_splat();
            do_one_splat();
        }
        if (run != 0u) do_one_splat();
    }
}

__global__ void clear_work_counter_kernel(uint32_t* counter) {
    if (threadIdx.x == 0) *counter = 0u;
}

template <typename Fn>
void configure_max_smem(Fn fn) {
#ifndef LITE_RASTER_RGB_PORTABLE_GPU
    cudaFuncSetAttribute(reinterpret_cast<const void*>(fn),
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
#endif
}

void ensure_backward_smem_configured() {
    static bool done = false;
    if (done) return;
    done = true;
    configure_max_smem(rgb_px2_backward_kernel<false, false, false, false>);
    configure_max_smem(rgb_px2_backward_kernel<false, false, false, true>);
    configure_max_smem(rgb_px2_backward_kernel<true,  false, false, false>);
    configure_max_smem(rgb_px2_backward_kernel<true,  false, false, true>);
    configure_max_smem(rgb_px2_backward_kernel<true,  false, true,  false>);
    configure_max_smem(rgb_px2_backward_kernel<true,  false, true,  true>);
    configure_max_smem(rgb_px2_backward_kernel<false, true,  false, false>);
    configure_max_smem(rgb_px2_backward_kernel<true,  true,  false, false>);
    configure_max_smem(rgb_px2_backward_kernel<false, false, false, false, true>);
    configure_max_smem(rgb_px2_backward_kernel<true,  false, false, false, true>);
    configure_max_smem(rgb_px2_backward_kernel<true,  false, true,  false, true>);
    configure_max_smem(rgb_px2_backward_kernel<false, false, false, false, true, true>);
    configure_max_smem(rgb_px2_backward_kernel<true,  false, false, false, true, true>);
    configure_max_smem(rgb_px2_backward_kernel<true,  false, true,  false, true, true>);
    configure_max_smem(rgb_px2_backward_kernel<false, false, false, false, true, false, true>);
    configure_max_smem(rgb_px2_backward_kernel<true,  false, false, false, true, false, true>);
    configure_max_smem(rgb_px2_backward_kernel<true,  false, true,  false, true, false, true>);
    configure_max_smem(rgb_px2_backward_kernel<false, false, false, false, true, true, true>);
    configure_max_smem(rgb_px2_backward_kernel<true,  false, false, false, true, true, true>);
    configure_max_smem(rgb_px2_backward_kernel<true,  false, true,  false, true, true, true>);
    configure_max_smem(rgb_px2_backward_kernel<false, false, false, false, true, false, false, true>);
    configure_max_smem(rgb_px2_backward_kernel<true,  false, false, false, true, false, false, true>);
    configure_max_smem(rgb_px2_backward_kernel<true,  false, true,  false, true, false, false, true>);
}

template <bool AbsGrad, bool Moments, bool FreqStats>
void launch_bg(const Px2BackwardArgs& a, bool has_bg, int num_warps, cudaStream_t stream) {
    if (has_bg) {
        rgb_px2_backward_kernel<AbsGrad, Moments, FreqStats, true><<<num_warps, 32, 0, stream>>>(a);
    } else {
        rgb_px2_backward_kernel<AbsGrad, Moments, FreqStats, false><<<num_warps, 32, 0, stream>>>(a);
    }
}

}  // namespace
}  // namespace px2
}  // namespace lite_raster

extern "C" int px2_backward_optimal_warps() {
    using namespace lite_raster::px2;
    ensure_backward_smem_configured();
    int dev = 0, sms = 128, occ = 19;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &occ, rgb_px2_backward_kernel<false, false, false, false>, 32, 0);
    if (occ < 1) occ = 19;
    return sms * occ;
}

extern "C" int px2_backward_noclear(const lite_raster::px2::Px2BackwardArgs* args,
                                    bool abs_grad, bool moments, bool freq_stats, bool has_bg,
                                    int num_warps, cudaStream_t stream) {
    using namespace lite_raster::px2;
    ensure_backward_smem_configured();
    if (num_warps <= 0) num_warps = px2_backward_optimal_warps();
    if (args->compact_geometry) {
        if (moments || has_bg || !args->d_packed || !args->opacity_shared_across_cams)
            return cudaErrorInvalidValue;
        if (args->gradient_epoch) {
            const auto launch_epoch = [&](auto prepare, auto aligned) {
                constexpr bool P = decltype(prepare)::value;
                constexpr bool R = decltype(aligned)::value;
                if (freq_stats)
                    rgb_px2_backward_kernel<true, false, true, false, true, P, R, true><<<num_warps, 32, 0, stream>>>(*args);
                else if (abs_grad)
                    rgb_px2_backward_kernel<true, false, false, false, true, P, R, true><<<num_warps, 32, 0, stream>>>(*args);
                else
                    rgb_px2_backward_kernel<false, false, false, false, true, P, R, true><<<num_warps, 32, 0, stream>>>(*args);
            };
            const auto select_epoch_math = [&](auto prepare) {
                if (args->reference_pixel_adjoint) launch_epoch(prepare, std::true_type{});
                else launch_epoch(prepare, std::false_type{});
            };
            if (args->prepare_compact_slots) select_epoch_math(std::true_type{});
            else select_epoch_math(std::false_type{});
        } else if (args->reference_pixel_adjoint) {
            const auto launch_aligned = [&](auto prepare) {
                constexpr bool P = decltype(prepare)::value;
                if (freq_stats)
                    rgb_px2_backward_kernel<true, false, true, false, true, P, true><<<num_warps, 32, 0, stream>>>(*args);
                else if (abs_grad)
                    rgb_px2_backward_kernel<true, false, false, false, true, P, true><<<num_warps, 32, 0, stream>>>(*args);
                else
                    rgb_px2_backward_kernel<false, false, false, false, true, P, true><<<num_warps, 32, 0, stream>>>(*args);
            };
            if (args->prepare_compact_slots) launch_aligned(std::true_type{});
            else launch_aligned(std::false_type{});
        } else if (args->prepare_compact_slots) {
            if (freq_stats)
                rgb_px2_backward_kernel<true, false, true, false, true, true><<<num_warps, 32, 0, stream>>>(*args);
            else if (abs_grad)
                rgb_px2_backward_kernel<true, false, false, false, true, true><<<num_warps, 32, 0, stream>>>(*args);
            else
                rgb_px2_backward_kernel<false, false, false, false, true, true><<<num_warps, 32, 0, stream>>>(*args);
        } else if (freq_stats)
            rgb_px2_backward_kernel<true, false, true, false, true><<<num_warps, 32, 0, stream>>>(*args);
        else if (abs_grad)
            rgb_px2_backward_kernel<true, false, false, false, true><<<num_warps, 32, 0, stream>>>(*args);
        else
            rgb_px2_backward_kernel<false, false, false, false, true><<<num_warps, 32, 0, stream>>>(*args);
    } else if (moments) {
        if (abs_grad) launch_bg<true, true, false>(*args, has_bg, num_warps, stream);
        else          launch_bg<false, true, false>(*args, has_bg, num_warps, stream);
    } else if (freq_stats) {
        launch_bg<true, false, true>(*args, has_bg, num_warps, stream);
    } else if (abs_grad) {
        launch_bg<true, false, false>(*args, has_bg, num_warps, stream);
    } else {
        launch_bg<false, false, false>(*args, has_bg, num_warps, stream);
    }
    return cudaGetLastError();
}

extern "C" int px2_backward(const lite_raster::px2::Px2BackwardArgs* args,
                            bool abs_grad, bool moments, bool freq_stats, bool has_bg,
                            int num_warps, cudaStream_t stream) {
    using namespace lite_raster::px2;
    clear_work_counter_kernel<<<1, 1, 0, stream>>>(args->work_counter);
    return px2_backward_noclear(args, abs_grad, moments, freq_stats, has_bg, num_warps, stream);
}
