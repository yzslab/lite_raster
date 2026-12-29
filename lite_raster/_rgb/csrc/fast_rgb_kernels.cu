// Stage 4E: Zero-spill, single-SH-read, 32-tile inline analytical slice-walk CUDA kernels
// for lite_raster::FastRgbSession.
// Upgrades over Stage 4D:
//   - fast_project_and_emit: inline analytical slice-walk up to 32 tiles (slashes walkLarge 10x!)
//   - cov2d_sh_adam_step_kernel: SINGLE read of each SH coefficient (value+grad in Phase B!),
//     ZERO stack spill (STACK:0!), smem ShViewStage7 (0 reg_sh pressure!),
//     scales/rots/op/DC committed in Phase A, means committed in Phase C (reloaded from L1).
#include <cub/cub.cuh>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#define LITE_RASTER_RGB_SPECIALIZED_PROJECTION
#include "../../csrc/pinhole.cuh"
#include "../../csrc/tile_intersections.cuh"
#include "../../csrc/large_splat_walk.cuh"
#include "../../csrc/planar_adam.cuh"
#include "../../csrc/grouped_geometry_adam.cuh"
#include "fast_session_api.h"

namespace lite_raster {
namespace fast {
namespace {

using namespace gsplat;
using V3 = vec3<float>;
using V4 = vec4<float>;
using M2 = mat2<float>;
using M3 = mat3<float>;

constexpr float kShC0 = 0.2820947917738781f;
constexpr float kShBand1 = 0.48860251190292f;
constexpr int kGridStrideBlocks = 2048;

constexpr bool kInterleavedGeometryMoments = false;

__device__ __forceinline__ int64_t geometry_moment_offset(int channel, int64_t row, int64_t stride) {
    if constexpr (kInterleavedGeometryMoments) {
        if (channel < 3) return 3 * row + channel;
        if (channel < 6) return 3 * stride + 3 * row + (channel - 3);
        if (channel < 10) return 6 * stride + 4 * row + (channel - 6);
    }
    return channel * stride + row;
}

__device__ __forceinline__ V3 load_model_triplet(const float* data) {
    return V3(data[0], data[1], data[2]);
}

__device__ __forceinline__ V4 load_model_rotation(const float* data) {
    // Session rotation rows have four floats and start at the tensor allocation.
    const float4 q = *reinterpret_cast<const float4*>(data);
    return V4(q.x, q.y, q.z, q.w);
}

__device__ __forceinline__ auto* sh_rest_exponents(ShRestBlock& block) {
    return reinterpret_cast<planar_adam::ShRestExponent*>(block.exponent_storage);
}

__device__ __forceinline__ const auto* sh_rest_exponents(const ShRestBlock& block) {
    return reinterpret_cast<const planar_adam::ShRestExponent*>(block.exponent_storage);
}

__device__ __forceinline__ float3 read_sh_coefficient(
    const ShRestCoefficient& coefficient, int lane, planar_adam::ShRestExponent exponent) {
    return planar_adam::decode_sh_rest_coeff(coefficient.rg[lane], coefficient.blue[lane], exponent);
}

// Inline register-free SH color accumulation (eliminates float bv[16] array in projection!)
template <int Degree>
__device__ __forceinline__ void eval_sh_and_accum(
    float x, float y, float z,
    const ShRestBlock& block, int lane, const planar_adam::ShRestExponent* __restrict__ rexp,
    float& r, float& g, float& b_col) {
    if constexpr (Degree == 0) return;
    auto acc = [&](int rk, float bk) {
        const float3 ck = read_sh_coefficient(block.coefficients[rk], lane, rexp[rk]);
        r     = fmaf(bk, ck.x, r);
        g     = fmaf(bk, ck.y, g);
        b_col = fmaf(bk, ck.z, b_col);
    };
    acc(0, -kShBand1 * y);
    acc(1,  kShBand1 * z);
    acc(2, -kShBand1 * x);
    if constexpr (Degree < 2) return;
    const float z2 = z * z;
    const float c1 = x * x - y * y, s1 = 2.f * x * y;
    const float a = -1.092548430592079f * z;
    acc(3, 0.5462742152960395f * s1);
    acc(4, a * y);
    acc(5, 0.9461746957575601f * z2 - 0.3153915652525201f);
    acc(6, a * x);
    acc(7, 0.5462742152960395f * c1);
    if constexpr (Degree < 3) return;
    const float c2 = x * c1 - y * s1, s2 = x * s1 + y * c1;
    const float d = -2.285228997322329f * z2 + 0.4570457994644658f;
    const float e = 1.445305721320277f * z;
    acc(8,  -0.5900435899266435f * s2);
    acc(9,  e * s1);
    acc(10, d * y);
    acc(11, z * (1.865881662950577f * z2 - 1.119528997770346f));
    acc(12, d * x);
    acc(13, e * c1);
    acc(14, -0.5900435899266435f * c2);
}

// Single SH basis value + d/d(ux,uy,uz) (with band-1 scaling baked in!) for single-read Phase B.
__device__ __forceinline__ void sh_basis_val_and_grad(
    int k, float x, float y, float z, float& val, float& gx, float& gy, float& gz) {
    constexpr float k4 = 0.5462742152960395f;
    constexpr float k5 = -1.092548430592079f;
    constexpr float k6 = 0.9461746957575601f;
    constexpr float k6b = -0.3153915652525201f;
    constexpr float k9 = -0.5900435899266435f;
    constexpr float k10 = 1.445305721320277f;
    constexpr float k11a = -2.285228997322329f, k11b = 0.4570457994644658f;
    constexpr float k12a = 1.865881662950577f, k12b = -1.119528997770346f;
    switch (k) {
        case 1:  val = -kShBand1 * y; gx = 0.f; gy = -kShBand1; gz = 0.f; return;
        case 2:  val =  kShBand1 * z; gx = 0.f; gy = 0.f; gz = kShBand1; return;
        case 3:  val = -kShBand1 * x; gx = -kShBand1; gy = 0.f; gz = 0.f; return;
        case 4:  val = (2.f * k4) * x * y; gx = (2.f * k4) * y; gy = (2.f * k4) * x; gz = 0.f; return;
        case 5:  val = k5 * y * z; gx = 0.f; gy = k5 * z; gz = k5 * y; return;
        case 6:  val = fmaf(k6, z * z, k6b); gx = 0.f; gy = 0.f; gz = (2.f * k6) * z; return;
        case 7:  val = k5 * x * z; gx = k5 * z; gy = 0.f; gz = k5 * x; return;
        case 8:  val = k4 * (x * x - y * y); gx = (2.f * k4) * x; gy = (-2.f * k4) * y; gz = 0.f; return;
        case 9: {
            const float x2 = x * x, y2 = y * y;
            val = k9 * y * (3.f * x2 - y2);
            gx = (6.f * k9) * x * y;
            gy = (3.f * k9) * (x2 - y2);
            gz = 0.f;
            return;
        }
        case 10: {
            val = (2.f * k10) * x * y * z;
            gx = (2.f * k10) * y * z;
            gy = (2.f * k10) * x * z;
            gz = (2.f * k10) * x * y;
            return;
        }
        case 11: {
            const float d = fmaf(k11a, z * z, k11b);
            val = d * y;
            gx = 0.f;
            gy = d;
            gz = (2.f * k11a) * y * z;
            return;
        }
        case 12: {
            const float z2 = z * z;
            val = z * fmaf(k12a, z2, k12b);
            gx = 0.f;
            gy = 0.f;
            gz = fmaf(3.f * k12a, z2, k12b);
            return;
        }
        case 13: {
            const float d = fmaf(k11a, z * z, k11b);
            val = d * x;
            gx = d;
            gy = 0.f;
            gz = (2.f * k11a) * x * z;
            return;
        }
        case 14: {
            const float c1 = x * x - y * y;
            val = k10 * z * c1;
            gx = (2.f * k10) * x * z;
            gy = (-2.f * k10) * y * z;
            gz = k10 * c1;
            return;
        }
        case 15: {
            const float x2 = x * x, y2 = y * y;
            val = k9 * x * (x2 - 3.f * y2);
            gx = (3.f * k9) * (x2 - y2);
            gy = (-6.f * k9) * x * y;
            gz = 0.f;
            return;
        }
        default: val = 0.f; gx = 0.f; gy = 0.f; gz = 0.f; return;
    }
}

// Analytical ellipse intersection with line u = u_line.
__device__ __forceinline__ float2 ellipse_line_span(float B, float av, float inv_av, float disc, float t,
                                                    float pu, float pv, float u_line) {
    const float h = u_line - pu;
    const float rad = fmaf(disc, h * h, t * av);
    if (rad < 0.f) return make_float2(1e30f, -1e30f);
    const float root = sqrtf(rad);
    return make_float2(fmaf(-B * h - root, inv_av, pv), fmaf(-B * h + root, inv_av, pv));
}

struct InlineTilePlan {
    int rx0, ry0, rx1, ry1;
    float t;
    float ext_x, ext_y, disc;
    uint16_t mask;   // used when mode == 2 (<= 4x4)
    int count;       // exact tile count, or zero for an uncounted large footprint
    uint8_t mode;    // 0=empty, 1=single 1x1, 2=4x4 mask, 3=inline slice-walk (<=32 tiles), 4=large task
};

template <bool PackedFootprint = false, bool BoundsOnly = false>
__device__ __forceinline__ InlineTilePlan plan_inline_analytical_tiles(
    float2 mean2d, float A, float B, float C, float a_cov, float c_cov, float inv_det,
    float t_full, int tw, int th, float compact_box_mult) {
    InlineTilePlan r{};
    const float t = compact_box_mult * t_full;
    if (!(t > 0.f && A > 0.f && C > 0.f)) return r;
    r.t = t;

    const float ext_x = sqrtf(fmaxf(0.f, t * a_cov));
    const float ext_y = sqrtf(fmaxf(0.f, t * c_cov));

    const int rx0 = max(0, min(tw, __float2int_rd((mean2d.x - ext_x) * (1.f / float(px2::kTileW)))));
    const int rx1 = max(0, min(tw, __float2int_rd((mean2d.x + ext_x) * (1.f / float(px2::kTileW))) + 1));
    const int ry0 = max(0, min(th, __float2int_rd((mean2d.y - ext_y) * (1.f / float(px2::kTileH)))));
    const int ry1 = max(0, min(th, __float2int_rd((mean2d.y + ext_y) * (1.f / float(px2::kTileH))) + 1));
    const int x_span = rx1 - rx0;
    const int y_span = ry1 - ry0;
    if (x_span <= 0 || y_span <= 0) return r;

    r.rx0 = rx0; r.ry0 = ry0; r.rx1 = rx1; r.ry1 = ry1;
    r.ext_x = ext_x; r.ext_y = ext_y; r.disc = -inv_det;
    if (x_span == 1 && y_span == 1) {
        r.count = 1;
        r.mode = 1u;
        return r;
    }

    if constexpr (BoundsOnly) {
        r.mode = 3u;
        return r;
    }
    const bool is_4x4 = !PackedFootprint && (x_span <= 4 && y_span <= 4);
    const bool along_y = is_4x4 ? true : (y_span <= x_span);
    const int slices = along_y ? y_span : x_span;
    if (!is_4x4 && slices > (PackedFootprint ? 16 : 12)) {
        r.mode = 4u;
        return r;
    }

    const float disc = r.disc;

    const int u_start = along_y ? ry0 : rx0;
    const int v_min_t = along_y ? rx0 : ry0;
    const int v_max_t = along_y ? rx1 : ry1;
    const float au = along_y ? C : A;
    const float av = along_y ? A : C;
    const float inv_av = __fdividef(1.f, av);
    const float pu = along_y ? mean2d.y : mean2d.x;
    const float pv = along_y ? mean2d.x : mean2d.y;
    const float ext_u = along_y ? ext_y : ext_x;
    const float ext_v = along_y ? ext_x : ext_y;
    const float u_lo = pu - ext_u, u_hi = pu + ext_u;
    const float v_lo = pv - ext_v, v_hi = pv + ext_v;
    const float shift_u = B * ext_v * __fdividef(1.f, au);
    const float u_at_vlo = pu + shift_u;
    const float u_at_vhi = pu - shift_u;
    const float tile_u = along_y ? float(px2::kTileH) : float(px2::kTileW);
    const float inv_tile_v = along_y ? (1.f / float(px2::kTileW)) : (1.f / float(px2::kTileH));

    float u0 = float(u_start) * tile_u;
    float2 sp_prev = (u0 >= u_lo && u0 <= u_hi)
        ? ellipse_line_span(B, av, inv_av, disc, t, pu, pv, u0)
        : make_float2(1e30f, -1e30f);

    int cnt = 0;
    uint16_t mask = 0u;
    for (int s = 0; s < slices; ++s) {
        const float u1 = u0 + tile_u;
        const float2 sp_cur = (u1 >= u_lo && u1 <= u_hi)
            ? ellipse_line_span(B, av, inv_av, disc, t, pu, pv, u1)
            : make_float2(1e30f, -1e30f);
        if (u1 >= u_lo && u0 <= u_hi) {
            const float sv_lo = (u0 <= u_at_vlo && u_at_vlo <= u1) ? v_lo : fminf(sp_prev.x, sp_cur.x);
            const float sv_hi = (u0 <= u_at_vhi && u_at_vhi <= u1) ? v_hi : fmaxf(sp_prev.y, sp_cur.y);
            if (sv_lo <= sv_hi) {
                const int tv0 = max(v_min_t, min(v_max_t, __float2int_rd(sv_lo * inv_tile_v)));
                const int tv1 = min(v_max_t, max(v_min_t, __float2int_rd(sv_hi * inv_tile_v) + 1));
                const int sc = tv1 - tv0;
                if (sc > 0) {
                    cnt += sc;
                    if (is_4x4) {
                        mask |= static_cast<uint16_t>(((1u << sc) - 1u) << (s * 4 + (tv0 - rx0)));
                    } else if (!PackedFootprint && cnt > 32) {
                        r.mode = 4u;
                        return r;
                    }
                }
            }
        }
        u0 = u1;
        sp_prev = sp_cur;
    }

    if (cnt == 0) return r;
    r.count = cnt;
    r.mask = mask;
    r.mode = is_4x4 ? 2u : ((PackedFootprint && cnt > 64) ? 4u : 3u);
    return r;
}

struct PackedBinningEllipse {
    float2 centre;
    float3 conic;
    float opacity;
};

struct PackedWalkRequest {
    uint32_t row, depth;
    int slot, count;
};
static_assert(sizeof(PackedWalkRequest) <= sizeof(LargeSplatTask));

__device__ __forceinline__ PackedBinningEllipse unpack_binning_ellipse(px2::Px2CompactGeometry packed) {
    constexpr float scale = -1.f / px2::kHalfLog2e;
    const float2 ab = __half22float2(packed.q_ab);
    const float2 c_opacity = __half22float2(packed.q_c_opacity);
    return {packed.xy, make_float3(scale * ab.x, scale * ab.y, scale * c_opacity.x), c_opacity.y};
}

template <bool BoundsOnly = false>
__device__ __forceinline__ InlineTilePlan plan_packed_tiles(
    const PackedBinningEllipse& ellipse, float min_op, int tw, int th, float compact) {
    const float A = ellipse.conic.x, B = ellipse.conic.y, C = ellipse.conic.z;
    const float det = A * C - B * B;
    if (!(det > 0.f && ellipse.opacity >= min_op)) return {};
    const float inv_det = __fdividef(1.f, det);
    const float t = 2.f * __logf(ellipse.opacity / min_op);
    return plan_inline_analytical_tiles<true, BoundsOnly>(
        ellipse.centre, A, B, C, C * inv_det, A * inv_det, det, t, tw, th, compact);
}

__device__ __forceinline__ void emit_inline_analytical_tiles(
    const InlineTilePlan& tm, float2 mean2d, float A, float B, float C,
    uint32_t cam_tile_base, int tw, int tile_shift, uint64_t row_depth,
    uint64_t* __restrict__ keys_out, int slot, uint32_t* overflow) {
    const int x_span = tm.rx1 - tm.rx0;
    const int y_span = tm.ry1 - tm.ry0;
    const bool along_y = (y_span <= x_span);
    const int u_start = along_y ? tm.ry0 : tm.rx0;
    const int slices = along_y ? y_span : x_span;
    const int v_min_t = along_y ? tm.rx0 : tm.ry0;
    const int v_max_t = along_y ? tm.rx1 : tm.ry1;

    // A separately reconstructed inverse conic can round across a tile boundary.
    const float disc = tm.disc;
    const int stop = slot + tm.count;
    const float au = along_y ? C : A;
    const float av = along_y ? A : C;
    const float inv_av = __fdividef(1.f, av);
    const float pu = along_y ? mean2d.y : mean2d.x;
    const float pv = along_y ? mean2d.x : mean2d.y;
    const float ext_u = along_y ? tm.ext_y : tm.ext_x;
    const float ext_v = along_y ? tm.ext_x : tm.ext_y;
    const float u_lo = pu - ext_u, u_hi = pu + ext_u;
    const float v_lo = pv - ext_v, v_hi = pv + ext_v;
    const float shift_u = B * ext_v * __fdividef(1.f, au);
    const float u_at_vlo = pu + shift_u;
    const float u_at_vhi = pu - shift_u;
    const float tile_u = along_y ? float(px2::kTileH) : float(px2::kTileW);
    const float inv_tile_v = along_y ? (1.f / float(px2::kTileW)) : (1.f / float(px2::kTileH));

    float u0 = float(u_start) * tile_u;
    float2 sp_prev = (u0 >= u_lo && u0 <= u_hi)
        ? ellipse_line_span(B, av, inv_av, disc, tm.t, pu, pv, u0)
        : make_float2(1e30f, -1e30f);

    for (int s = 0; s < slices; ++s) {
        const float u1 = u0 + tile_u;
        const float2 sp_cur = (u1 >= u_lo && u1 <= u_hi)
            ? ellipse_line_span(B, av, inv_av, disc, tm.t, pu, pv, u1)
            : make_float2(1e30f, -1e30f);
        if (u1 >= u_lo && u0 <= u_hi) {
            const float sv_lo = (u0 <= u_at_vlo && u_at_vlo <= u1) ? v_lo : fminf(sp_prev.x, sp_cur.x);
            const float sv_hi = (u0 <= u_at_vhi && u_at_vhi <= u1) ? v_hi : fmaxf(sp_prev.y, sp_cur.y);
            if (sv_lo <= sv_hi) {
                const int tv0 = max(v_min_t, min(v_max_t, __float2int_rd(sv_lo * inv_tile_v)));
                const int tv1 = min(v_max_t, max(v_min_t, __float2int_rd(sv_hi * inv_tile_v) + 1));
                const int u_idx = u_start + s;
                const int writes = min(max(0, tv1 - tv0), stop - slot);
                if (writes != max(0, tv1 - tv0)) atomicOr(overflow, 4u);
                for (int v_idx = tv0; v_idx < tv0 + writes; ++v_idx) {
                    const uint32_t tid_key = cam_tile_base
                        + static_cast<uint32_t>(along_y ? (u_idx * tw + v_idx) : (v_idx * tw + u_idx));
                    keys_out[slot++] = (uint64_t(tid_key) << tile_shift) | row_depth;
                }
            }
        }
        u0 = u1;
        sp_prev = sp_cur;
    }
    if (slot != stop) {
        // Keep subsequent consumers in bounds. The workload log rejects the step.
        atomicOr(overflow, 4u);
        const uint32_t tile = cam_tile_base + uint32_t(tm.ry0 * tw + tm.rx0);
        while (slot < stop) keys_out[slot++] = (uint64_t(tile) << tile_shift) | row_depth;
    }
}

__device__ __forceinline__ float sigmoidf_fast(float x) {
    return __fdividef(1.f, 1.f + __expf(-x));
}

struct CamCache {
    V3 w0, w1, w2, t, center;
    float fx, fy, cx, cy;
    float lx_p, lx_n, ly_p, ly_n;
};

__device__ __forceinline__ void load_cam_cache(CamCache& cc, const SessionBuffers& buf, int cid, int W, int H) {
    const float* v = buf.all_views + 16 * cid;
    const float* K = buf.all_K + 9 * cid;
    const float* c = buf.all_centers + 3 * cid;
    cc.w0 = V3(v[0], v[1], v[2]);
    cc.w1 = V3(v[4], v[5], v[6]);
    cc.w2 = V3(v[8], v[9], v[10]);
    cc.t = V3(v[3], v[7], v[11]);
    cc.center = V3(c[0], c[1], c[2]);
    cc.fx = K[0]; cc.fy = K[4]; cc.cx = K[2]; cc.cy = K[5];
    const float tan_fx = 0.5f * float(W) / cc.fx;
    const float tan_fy = 0.5f * float(H) / cc.fy;
    cc.lx_p = (float(W) - cc.cx) / cc.fx + 0.3f * tan_fx;
    cc.lx_n = cc.cx / cc.fx + 0.3f * tan_fx;
    cc.ly_p = (float(H) - cc.cy) / cc.fy + 0.3f * tan_fy;
    cc.ly_n = cc.cy / cc.fy + 0.3f * tan_fy;
}

#include "fast_project_impl.cuh"
#include "fast_clear_impl.cuh"
#include "fast_rgb_loss_impl.cuh"
#include "fast_joint_adam_impl.cuh"
#include "fast_frequency_impl.cuh"
#include "fast_workload_impl.cuh"
#include "fast_rebind_impl.cuh"

template <typename Fn>
void touch_kernel(Fn fn) {
    cudaFuncAttributes attr{};
    cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(fn));
}

template <int Views = 4, typename Fn>
void touch_adam_kernel(Fn fn) {
#ifndef LITE_RASTER_RGB_PORTABLE_GPU
#ifdef LITE_PARITY_ADAM_LARGE_CARVEOUT
    constexpr int preferred_carveout = Views == 2 ? 50 : 75;
#else
    constexpr int preferred_carveout = 50;
#endif
    cudaFuncSetAttribute(reinterpret_cast<const void*>(fn),
                         cudaFuncAttributePreferredSharedMemoryCarveout, preferred_carveout);
#endif
    touch_kernel(fn);
}

#if defined(LITE_PARITY_PACKED_BINNING_FOOTPRINT) && defined(LITE_PARITY_INTERLEAVED_PROJECTION)
template <int Views, int Degree>
void touch_packed_project_kernels() {
    touch_kernel(fast_project_and_emit_kernel<Degree, Views, false, true, true, false, true>);
    touch_kernel(fast_project_and_emit_kernel<Degree, Views, true, true, true, false, true>);
    if constexpr (Degree > 0) touch_packed_project_kernels<Views, Degree - 1>();
}
#endif

#if defined(LITE_PARITY_SINGLE_VIEW_PACKED_PROJECT) && defined(LITE_PARITY_INTERLEAVED_PROJECTION)
template <int Views, int Degree>
void touch_single_view_project_kernels() {
    touch_kernel(single_view_fast_project_and_emit_kernel<Degree, Views>);
#ifdef LITE_PARITY_PROJECT_STEP_CONTROL
    touch_kernel(single_view_control_fast_project_and_emit_kernel<Degree, Views>);
#endif
    if constexpr (Degree > 0) touch_single_view_project_kernels<Views, Degree - 1>();
}
#endif

}  // namespace
}  // namespace fast
}  // namespace lite_raster

// ============================================================================
// Extern "C" dispatchers
// ============================================================================
extern "C" int fast_warmup_kernels() {
    using namespace lite_raster::fast;
    touch_kernel(clear_fast_counters_kernel);
    touch_kernel(fast_walk_large_kernel<false>);
#if defined(LITE_PARITY_SINGLE_VIEW_PACKED_PROJECT) && defined(LITE_PARITY_INTERLEAVED_PROJECTION)
    touch_kernel(fast_walk_large_kernel<true>);
    touch_single_view_project_kernels<4, 3>();
    touch_single_view_project_kernels<2, 3>();
    touch_single_view_project_kernels<1, 3>();
#endif
    touch_kernel(fast_publish_mapped_kernel);
    touch_kernel(fast_loss_px2_u8_kernel<4>);
    touch_kernel(fast_loss_px2_u8_kernel<2>);
    touch_kernel(fast_clear_visible_grads_kernel<4, true, false>);
    touch_kernel(fast_clear_visible_grads_kernel<4, true, true>);
    touch_kernel(fast_clear_visible_grads_kernel<4, false, false>);
    touch_kernel(fast_clear_visible_grads_kernel<2, false, false>);
    touch_kernel(fast_clear_visible_grads_kernel<4, true, false, 32>);
    touch_kernel(fast_clear_visible_grads_kernel<4, false, false, 32>);
    touch_kernel(fast_clear_visible_grads_kernel<2, false, false, 32>);
    touch_kernel(fast_project_and_emit_kernel<0, 4, false>);
    touch_kernel(fast_project_and_emit_kernel<0, 4, true>);
    touch_kernel(fast_project_and_emit_kernel<1, 4, false>);
    touch_kernel(fast_project_and_emit_kernel<1, 4, true>);
    touch_kernel(fast_project_and_emit_kernel<2, 4, false>);
    touch_kernel(fast_project_and_emit_kernel<2, 4, true>);
    touch_kernel(fast_project_and_emit_kernel<3, 4, false>);
    touch_kernel(fast_project_and_emit_kernel<3, 4, true>);
    touch_kernel(fast_project_and_emit_kernel<3, 2, false>);
    touch_kernel(fast_project_and_emit_kernel<0, 4, false, true>);
    touch_kernel(fast_project_and_emit_kernel<0, 4, true, true>);
    touch_kernel(fast_project_and_emit_kernel<1, 4, false, true>);
    touch_kernel(fast_project_and_emit_kernel<1, 4, true, true>);
    touch_kernel(fast_project_and_emit_kernel<2, 4, false, true>);
    touch_kernel(fast_project_and_emit_kernel<2, 4, true, true>);
    touch_kernel(fast_project_and_emit_kernel<3, 4, false, true>);
    touch_kernel(fast_project_and_emit_kernel<3, 4, true, true>);
    touch_kernel(fast_project_and_emit_kernel<3, 2, false, true>);
#ifdef LITE_PARITY_INTERLEAVED_PROJECTION
    touch_kernel(fast_project_and_emit_kernel<0, 4, false, true, true>);
    touch_kernel(fast_project_and_emit_kernel<0, 4, true, true, true>);
    touch_kernel(fast_project_and_emit_kernel<1, 4, false, true, true>);
    touch_kernel(fast_project_and_emit_kernel<1, 4, true, true, true>);
    touch_kernel(fast_project_and_emit_kernel<2, 4, false, true, true>);
    touch_kernel(fast_project_and_emit_kernel<2, 4, true, true, true>);
    touch_kernel(fast_project_and_emit_kernel<3, 4, false, true, true>);
    touch_kernel(fast_project_and_emit_kernel<3, 4, true, true, true>);
    touch_kernel(fast_project_and_emit_kernel<3, 2, false, true, true>);
    touch_kernel(fast_project_and_emit_kernel<0, 4, false, true, true, true>);
    touch_kernel(fast_project_and_emit_kernel<0, 4, true, true, true, true>);
    touch_kernel(fast_project_and_emit_kernel<1, 4, false, true, true, true>);
    touch_kernel(fast_project_and_emit_kernel<1, 4, true, true, true, true>);
    touch_kernel(fast_project_and_emit_kernel<2, 4, false, true, true, true>);
    touch_kernel(fast_project_and_emit_kernel<2, 4, true, true, true, true>);
    touch_kernel(fast_project_and_emit_kernel<3, 4, false, true, true, true>);
    touch_kernel(fast_project_and_emit_kernel<3, 4, true, true, true, true>);
    touch_kernel(fast_project_and_emit_kernel<3, 2, false, true, true, true>);
#endif
    touch_adam_kernel(cov2d_sh_adam_step_kernel<0, 4, true, false>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<1, 4, true, false>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<2, 4, true, false>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, true, false>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, false, false>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, false, true>);
    touch_adam_kernel<2>(cov2d_sh_adam_step_kernel<3, 2, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<1, 4, true, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<2, 4, true, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, true, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, false, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, false, true, true>);
    touch_adam_kernel<2>(cov2d_sh_adam_step_kernel<3, 2, false, true, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<0, 4, true, false, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<1, 4, true, false, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<2, 4, true, false, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, true, false, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, false, false, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, false, true, false, true>);
    touch_adam_kernel<2>(cov2d_sh_adam_step_kernel<3, 2, false, true, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<0, 4, true, false, false, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<1, 4, true, false, false, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<2, 4, true, false, false, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, true, false, false, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, false, false, false, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, false, true, false, false, true>);
    touch_adam_kernel<2>(cov2d_sh_adam_step_kernel<3, 2, false, true, false, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<1, 4, true, false, false, false, true, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<2, 4, true, false, false, false, true, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, true, false, false, false, true, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, false, false, false, false, true, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, false, true, false, false, true, true>);
    touch_adam_kernel<2>(cov2d_sh_adam_step_kernel<3, 2, false, true, false, false, true, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<0, 4, true, false, false, false, true, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<1, 4, true, false, false, false, true, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<2, 4, true, false, false, false, true, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, true, false, false, false, true, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, false, false, false, false, true, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, false, true, false, false, true, false, true>);
    touch_adam_kernel<2>(cov2d_sh_adam_step_kernel<3, 2, false, true, false, false, true, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<0, 4, true, false, false, true, true, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<1, 4, true, false, false, true, true, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<2, 4, true, false, false, true, true, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, true, false, false, true, true, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, false, false, false, true, true, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, false, true, false, true, true, false, true>);
    touch_adam_kernel<2>(cov2d_sh_adam_step_kernel<3, 2, false, true, false, true, true, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, true, false, false, false, true, false, true, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, false, false, false, false, true, false, true, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, false, true, false, false, true, false, true, true>);
    touch_adam_kernel<2>(cov2d_sh_adam_step_kernel<3, 2, false, true, false, false, true, false, true, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, true, false, false, true, true, false, true, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, false, false, false, true, true, false, true, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, false, true, false, true, true, false, true, true>);
    touch_adam_kernel<2>(cov2d_sh_adam_step_kernel<3, 2, false, true, false, true, true, false, true, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, true, false, false, false, true, false, true, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, false, false, false, false, true, false, true, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, false, true, false, false, true, false, true, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, true, false, false, true, true, false, true, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, false, false, false, true, true, false, true, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, false, true, false, true, true, false, true, false, true>);
    touch_adam_kernel<2>(cov2d_sh_adam_step_kernel<3, 2, false, true, false, true, true, false, true, false, true>);
    touch_adam_kernel<2>(cov2d_sh_adam_step_kernel<3, 2, false, true, false, false, true, false, true, false, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, true, false, false, false, true, false, true, false, true, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, false, false, false, false, true, false, true, false, true, true>);
    touch_adam_kernel(cov2d_sh_adam_step_kernel<3, 4, false, true, false, false, true, false, true, false, true, true>);
    touch_adam_kernel<2>(cov2d_sh_adam_step_kernel<3, 2, false, true, false, false, true, false, true, false, true, true>);
    touch_kernel(fast_observe_frequency_kernel<4>);
    touch_kernel(fast_observe_frequency_kernel<4, true>);
    touch_kernel(gate_frequency_gradient_kernel<4>);
    touch_kernel(rebind_compact_warp_kernel<true>);
    touch_kernel(rebind_compact_warp_kernel<false>);
    touch_kernel(rebind_core_params_kernel);
    touch_kernel(rebind_aux_stats_kernel);
    touch_kernel(rebind_aux_probes_warp_kernel);
    touch_kernel(rebind_probe_slots_kernel);
    touch_kernel(opacity_decay_kernel);
#ifdef LITE_PARITY_AXIS_PROBE_CLEAR
    touch_kernel(axis_densify_kernel<false>);
    touch_kernel(clear_axis_parent_probes_kernel);
#else
    touch_kernel(axis_densify_kernel<true>);
#endif
    touch_kernel(reset_stats_kernel<false>);
    touch_kernel(reset_stats_kernel<true>);
    touch_kernel(quantize_sh_rest_init_kernel);
    touch_kernel(dequantize_sh_rest_kernel);
    touch_kernel(decode_opacity_variance_kernel);
    touch_kernel(zero_moments_rows_kernel);
    touch_kernel(reduce_bbox_kernel);
    touch_kernel(encode_morton63_kernel);
    touch_kernel(reduce_bbox_rebind_kernel);
    touch_kernel(encode_morton63_rebind_kernel);
    return cudaGetLastError();
}

extern "C" int fast_project_and_emit(const lite_raster::fast::SessionBuffers* buf,
                                     const lite_raster::fast::StepControl* d_ctrl,
                                     int sh_deg, int B, bool write_z, cudaStream_t stream,
                                     int active_rows, bool clear_counters,
                                     const lite_raster::fast::StepControl* launch_control) {
    using namespace lite_raster::fast;
#ifndef LITE_PARITY_INTERLEAVED_PROJECTION
    if (active_rows >= 0) return cudaErrorNotSupported;
#endif
    if (active_rows >= 0 && !buf->separate_projection_cameras) return cudaErrorInvalidValue;
#if defined(LITE_PARITY_SINGLE_VIEW_PACKED_PROJECT) && defined(LITE_PARITY_INTERLEAVED_PROJECTION)
    const bool single_view_packed = active_rows > 0 && !write_z && buf->compact_geometry && buf->vis_words
        && !buf->clear_gradients_at_projection && !buf->gradient_epoch;
#endif
#if defined(LITE_PARITY_PROJECT_STEP_CONTROL) && defined(LITE_PARITY_SINGLE_VIEW_PACKED_PROJECT) && defined(LITE_PARITY_INTERLEAVED_PROJECTION)
    if (launch_control && (!single_view_packed || clear_counters)) return cudaErrorInvalidValue;
#else
    if (launch_control) return cudaErrorNotSupported;
#endif
#if defined(LITE_PARITY_INTERLEAVED_PROJECTION) && (defined(LITE_PARITY_PACKED_BINNING_FOOTPRINT) || defined(LITE_PARITY_SINGLE_VIEW_PACKED_PROJECT))
    const bool packed_footprint =
#ifdef LITE_PARITY_SINGLE_VIEW_PACKED_PROJECT
        single_view_packed ||
#endif
        false;
#endif
#ifdef LITE_PARITY_RESIDENT_LARGE_WALK
    int device = 0, multiprocessors = 0, blocks_per_sm = 0;
    auto status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    status = cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device);
    if (status != cudaSuccess) return status;
    const auto walk_kernel =
#if defined(LITE_PARITY_INTERLEAVED_PROJECTION) && (defined(LITE_PARITY_PACKED_BINNING_FOOTPRINT) || defined(LITE_PARITY_SINGLE_VIEW_PACKED_PROJECT))
        packed_footprint ? fast_walk_large_kernel<true> :
#endif
        fast_walk_large_kernel<false>;
    status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, walk_kernel, 128, 0);
    if (status != cudaSuccess) return status;
    const int walk_blocks = max(1, min(buf->large_cap, multiprocessors * blocks_per_sm));
#else
    constexpr int walk_blocks = 256;
#endif
    if (clear_counters)
        clear_fast_counters_kernel<<<1, 32, 0, stream>>>(
            buf->d_pair_count, buf->d_large_count, buf->d_overflow, buf->d_vis_counts, B,
            buf->parallel_plan_scratch, d_ctrl);
    constexpr int blocks = kGridStrideBlocks;
    auto launch = [&](auto deg_tag, auto b_tag) {
        constexpr int D = decltype(deg_tag)::value;
        constexpr int V = decltype(b_tag)::value;
        if (buf->separate_projection_cameras) {
#ifdef LITE_PARITY_INTERLEAVED_PROJECTION
            // Consecutive CTAs process the same 64 Gaussian rows from successive
            // views, so their SH and model loads share a working set in L2.
            if (active_rows >= 0) {
                const int grid = interleaved_projection_blocks(active_rows, V);
#ifdef LITE_PARITY_SINGLE_VIEW_PACKED_PROJECT
                if (single_view_packed) {
#ifdef LITE_PARITY_PROJECT_STEP_CONTROL
                    if (launch_control) {
                        single_view_control_fast_project_and_emit_kernel<D, V>
                            <<<grid, kInterleavedProjectionThreads, 0, stream>>>(
                                *buf, const_cast<StepControl*>(d_ctrl), *launch_control);
                        return;
                    }
#endif
                    single_view_fast_project_and_emit_kernel<D, V><<<grid, kInterleavedProjectionThreads, 0, stream>>>(*buf, d_ctrl);
                    return;
                }
#endif
                if (write_z) fast_project_and_emit_kernel<D, V, true, true, true, true><<<grid, kInterleavedProjectionThreads, 0, stream>>>(*buf, d_ctrl);
                else         fast_project_and_emit_kernel<D, V, false, true, true, true><<<grid, kInterleavedProjectionThreads, 0, stream>>>(*buf, d_ctrl);
                return;
            }
            const int grid = 2 * blocks * V;
            if (write_z) fast_project_and_emit_kernel<D, V, true, true, true><<<grid, 64, 0, stream>>>(*buf, d_ctrl);
            else         fast_project_and_emit_kernel<D, V, false, true, true><<<grid, 64, 0, stream>>>(*buf, d_ctrl);
#else
            const dim3 grid(blocks, V);
            if (write_z) fast_project_and_emit_kernel<D, V, true, true><<<grid, 128, 0, stream>>>(*buf, d_ctrl);
            else         fast_project_and_emit_kernel<D, V, false, true><<<grid, 128, 0, stream>>>(*buf, d_ctrl);
#endif
            return;
        }
        if (write_z) fast_project_and_emit_kernel<D, V, true><<<blocks, 128, 0, stream>>>(*buf, d_ctrl);
        else         fast_project_and_emit_kernel<D, V, false><<<blocks, 128, 0, stream>>>(*buf, d_ctrl);
    };
    if (B == 4) {
        if (sh_deg == 0)      launch(std::integral_constant<int, 0>{}, std::integral_constant<int, 4>{});
        else if (sh_deg == 1) launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});
        else if (sh_deg == 2) launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});
        else                  launch(std::integral_constant<int, 3>{}, std::integral_constant<int, 4>{});
    } else if (B == 2) {
        if (sh_deg == 0)      launch(std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{});
        else if (sh_deg == 1) launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
        else if (sh_deg == 2) launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
        else                  launch(std::integral_constant<int, 3>{}, std::integral_constant<int, 2>{});
    } else {
        if (sh_deg == 0)      launch(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
        else if (sh_deg == 1) launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
        else if (sh_deg == 2) launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
        else                  launch(std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{});
    }
#if defined(LITE_PARITY_INTERLEAVED_PROJECTION) && (defined(LITE_PARITY_PACKED_BINNING_FOOTPRINT) || defined(LITE_PARITY_SINGLE_VIEW_PACKED_PROJECT))
    if (packed_footprint) fast_walk_large_kernel<true><<<walk_blocks, 128, 0, stream>>>(*buf, d_ctrl);
    else
#endif
        fast_walk_large_kernel<false><<<walk_blocks, 128, 0, stream>>>(*buf, d_ctrl);
    return cudaGetLastError();
}

extern "C" int fast_clear_visible_grads(const lite_raster::fast::SessionBuffers* buf,
                                        const lite_raster::fast::StepControl* d_ctrl,
                                        int B, bool has_abs, bool has_freq, cudaStream_t stream, int cached_blocks) {
    using namespace lite_raster::fast;
    // 256 blocks (2 blocks/SM) equal-priority __stcs clear concurrent with px2_fwd (finishes before loss!)
    constexpr int blocks = 256;
    auto launch = [&](auto b_tag) {
        constexpr int V = decltype(b_tag)::value;
        if (cached_blocks > 0 && !has_freq) {
            if (has_abs)
                fast_clear_visible_grads_kernel<V, true, false, 32><<<cached_blocks, 32, 0, stream>>>(*buf, d_ctrl);
            else
                fast_clear_visible_grads_kernel<V, false, false, 32><<<cached_blocks, 32, 0, stream>>>(*buf, d_ctrl);
            return;
        }
        if (has_freq)     fast_clear_visible_grads_kernel<V, true, true><<<blocks, 128, 0, stream>>>(*buf, d_ctrl);
        else if (has_abs) fast_clear_visible_grads_kernel<V, true, false><<<blocks, 128, 0, stream>>>(*buf, d_ctrl);
        else              fast_clear_visible_grads_kernel<V, false, false><<<blocks, 128, 0, stream>>>(*buf, d_ctrl);
    };
    if (B == 4)      launch(std::integral_constant<int, 4>{});
    else if (B == 2) launch(std::integral_constant<int, 2>{});
    else             launch(std::integral_constant<int, 1>{});
    return cudaGetLastError();
}

extern "C" int fast_loss_px2_u8_ctrl(const lite_raster::fast::SessionBuffers* buf,
                                     const lite_raster::fast::StepControl* d_ctrl,
                                     int B, int H, int W, cudaStream_t stream) {
    using namespace lite_raster::fast;
    const int strips_x = (W + 27) / 28;
    const int strip_rows = (H <= 256) ? 16 : ((H <= 512) ? 32 : 64);
    const int strips_y = (H + strip_rows - 1) / strip_rows;
    const dim3 grid((strips_x * strips_y + 1) / 2, 1, B * 3);
    if (B == 4)      fast_loss_px2_u8_kernel<4><<<grid, 64, 0, stream>>>(*buf, d_ctrl, H, W, strip_rows, strips_x);
    else if (B == 2) fast_loss_px2_u8_kernel<2><<<grid, 64, 0, stream>>>(*buf, d_ctrl, H, W, strip_rows, strips_x);
    else             fast_loss_px2_u8_kernel<1><<<grid, 64, 0, stream>>>(*buf, d_ctrl, H, W, strip_rows, strips_x);
    return cudaGetLastError();
}

extern "C" int fast_cov2d_sh_adam_step(const lite_raster::fast::SessionBuffers* buf,
                                       const lite_raster::fast::StepControl* d_ctrl,
                                       int sh_deg, int B, bool collect_stats, bool do_ema,
                                       cudaStream_t stream, bool specialize_sh, bool separate_clear, int blocks,
                                       bool single_block, bool sh_position_first, bool stage_covariance,
                                       bool group_commit_loads, bool early_sh_moment, bool coalesced_geometry,
                                       bool align_penalties) {
    using namespace lite_raster::fast;
    if (blocks <= 0) blocks = kGridStrideBlocks;
    auto launch = [&](auto d_tag, auto b_tag) {
        constexpr int D = decltype(d_tag)::value;
        constexpr int V = decltype(b_tag)::value;
        const auto launch_variant = [&](auto specialization, auto clear, auto single, auto position_first,
                                        auto covariance, auto... schedule) {
            constexpr bool S = decltype(specialization)::value;
            constexpr bool C = decltype(clear)::value;
            constexpr bool O = decltype(single)::value;
            constexpr bool P = decltype(position_first)::value;
            constexpr bool G = decltype(covariance)::value;
            constexpr int ReadSchedule = (0 + ... + decltype(schedule)::value);
            constexpr bool L = ReadSchedule == 1;
            constexpr bool E = ReadSchedule >= 2;
            constexpr bool W = ReadSchedule == 3;
            if (do_ema)
                cov2d_sh_adam_step_kernel<D, V, false, true, S, C, O, P, G, L, E, W><<<blocks, 128, 0, stream>>>(*buf, d_ctrl);
            else if (collect_stats)
                cov2d_sh_adam_step_kernel<D, V, true, false, S, C, O, P, G, L, E, W><<<blocks, 128, 0, stream>>>(*buf, d_ctrl);
            else
                cov2d_sh_adam_step_kernel<D, V, false, false, S, C, O, P, G, L, E, W><<<blocks, 128, 0, stream>>>(*buf, d_ctrl);
        };
        if (separate_clear && !stage_covariance) {
            launch_variant(std::false_type{}, std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{});
            return;
        }
        if constexpr (D > 0 && V >= 2) {
            if (specialize_sh) {
                launch_variant(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{});
                return;
            }
        }
        if constexpr (V == 4 || (V == 2 && D == 3)) {
            if (single_block && blocks >= (buf->cap + 127) / 128) {
                if (stage_covariance) {
                    if constexpr (D == 3) {
                        if (early_sh_moment) {
                            const auto launch_early = [&](auto clear) {
                                if (coalesced_geometry)
                                    launch_variant(std::false_type{}, clear, std::true_type{},
                                                   std::false_type{}, std::true_type{}, std::integral_constant<int, 3>{});
                                else
                                    launch_variant(std::false_type{}, clear, std::true_type{},
                                                   std::false_type{}, std::true_type{}, std::integral_constant<int, 2>{});
                            };
                            if (separate_clear) launch_early(std::true_type{});
                            else launch_early(std::false_type{});
                            return;
                        }
                        if (group_commit_loads) {
                            if (separate_clear)
                                launch_variant(std::false_type{}, std::true_type{}, std::true_type{},
                                               std::false_type{}, std::true_type{}, std::true_type{});
                            else
                                launch_variant(std::false_type{}, std::false_type{}, std::true_type{},
                                               std::false_type{}, std::true_type{}, std::true_type{});
                            return;
                        }
                    }
                    if (separate_clear)
                        launch_variant(std::false_type{}, std::true_type{}, std::true_type{},
                                       std::false_type{}, std::true_type{});
                    else
                        launch_variant(std::false_type{}, std::false_type{}, std::true_type{},
                                       std::false_type{}, std::true_type{});
                    return;
                }
                if constexpr (D > 0) {
                    if (sh_position_first) {
                        launch_variant(std::false_type{}, std::false_type{}, std::true_type{},
                                       std::true_type{}, std::false_type{});
                        return;
                    }
                }
                launch_variant(std::false_type{}, std::false_type{}, std::true_type{}, std::false_type{},
                               std::false_type{});
                return;
            }
        }
        if (separate_clear) {
            launch_variant(std::false_type{}, std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{});
            return;
        }
        launch_variant(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{});
    };
    if (B == 4) {
        if (sh_deg == 0)      launch(std::integral_constant<int, 0>{}, std::integral_constant<int, 4>{});
        else if (sh_deg == 1) launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});
        else if (sh_deg == 2) launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});
        else                  launch(std::integral_constant<int, 3>{}, std::integral_constant<int, 4>{});
    } else if (B == 2) {
        if (sh_deg == 0)      launch(std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{});
        else if (sh_deg == 1) launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
        else if (sh_deg == 2) launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
        else                  launch(std::integral_constant<int, 3>{}, std::integral_constant<int, 2>{});
    } else {
        if (sh_deg == 0)      launch(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
        else if (sh_deg == 1) launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
        else if (sh_deg == 2) launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
        else                  launch(std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{});
    }
    return cudaGetLastError();
}

extern "C" int fast_observe_frequency(const lite_raster::fast::SessionBuffers* buf,
                                      const lite_raster::fast::StepControl* d_ctrl,
                                      int B, bool gradient_gated, cudaStream_t stream) {
    using namespace lite_raster::fast;
    constexpr int blocks = kGridStrideBlocks;
    auto launch = [&](auto tag) {
        constexpr int views = decltype(tag)::value;
        if (gradient_gated)
            fast_observe_frequency_kernel<views, true><<<blocks, 128, 0, stream>>>(*buf, d_ctrl);
        else
            fast_observe_frequency_kernel<views><<<blocks, 128, 0, stream>>>(*buf, d_ctrl);
    };
    if (B == 4) launch(std::integral_constant<int, 4>{});
    else if (B == 2) launch(std::integral_constant<int, 2>{});
    else launch(std::integral_constant<int, 1>{});
    return cudaGetLastError();
}

extern "C" int fast_gate_frequency_gradient(const lite_raster::fast::SessionBuffers* buf,
                                            const lite_raster::fast::StepControl* d_ctrl,
                                            int B, cudaStream_t stream) {
    using namespace lite_raster::fast;
    constexpr int blocks = kGridStrideBlocks;
    if (B == 4) gate_frequency_gradient_kernel<4><<<blocks, 128, 0, stream>>>(*buf, d_ctrl);
    else if (B == 2) gate_frequency_gradient_kernel<2><<<blocks, 128, 0, stream>>>(*buf, d_ctrl);
    else gate_frequency_gradient_kernel<1><<<blocks, 128, 0, stream>>>(*buf, d_ctrl);
    return cudaGetLastError();
}

extern "C" int fast_latch_capacity_overflow(const lite_raster::fast::SessionBuffers* buf,
                                                   const lite_raster::fast::StepControl* ctrl,
                                                   cudaStream_t stream) {
    lite_raster::fast::latch_capacity_overflow<<<1, 1, 0, stream>>>(*buf, ctrl);
    return cudaGetLastError();
}

extern "C" int fast_publish_mapped(const lite_raster::fast::SessionBuffers* buf,
                                   const lite_raster::fast::StepControl* d_ctrl, int B, cudaStream_t stream,
                                   int reset_scratch_words) {
    using namespace lite_raster::fast;
    fast_publish_mapped_kernel<<<1, reset_scratch_words >= 0 ? 32 : 1, 0, stream>>>(
        *buf, d_ctrl, reset_scratch_words);
    return cudaGetLastError();
}

extern "C" int fast_quantize_sh_rest_init(const float* src_n15x3, lite_raster::fast::ShRestBlock* dst,
                                          int n, cudaStream_t stream) {
    const int n_al = (n + 31) & ~31;
    const int blocks = (n_al + 127) / 128;
    if (blocks > 0) {
        lite_raster::fast::quantize_sh_rest_init_kernel<<<blocks, 128, 0, stream>>>(
            src_n15x3, dst, n);
    }
    return cudaGetLastError();
}

extern "C" int fast_dequantize_sh_rest(const lite_raster::fast::ShRestBlock* src,
                                       float* dst_n15x3, int n, cudaStream_t stream) {
    const int blocks = (n + 127) / 128;
    if (blocks > 0) {
        lite_raster::fast::dequantize_sh_rest_kernel<<<blocks, 128, 0, stream>>>(
            src, dst_n15x3, n);
    }
    return cudaGetLastError();
}

extern "C" int fast_decode_opacity_variance(const uint16_t* geom_mv, const uint16_t* geom_exp,
                                            float* dst_var, int n, int cap, cudaStream_t stream) {
    const int blocks = (n + 127) / 128;
    if (blocks > 0) {
        lite_raster::fast::decode_opacity_variance_kernel<<<blocks, 128, 0, stream>>>(
            geom_mv, geom_exp, dst_var, n, cap);
    }
    return cudaGetLastError();
}

extern "C" int fast_zero_moments_rows(uint16_t* geom_mv, lite_raster::fast::ShMomentBlock* sh_mv,
                                      const int64_t* rows, int n_rows, int cap, cudaStream_t stream) {
    const int blocks = (n_rows + 127) / 128;
    if (blocks > 0) {
        lite_raster::fast::zero_moments_rows_kernel<<<blocks, 128, 0, stream>>>(
            geom_mv, sh_mv, rows, n_rows, cap);
    }
    return cudaGetLastError();
}

extern "C" int fast_morton_sort_indices(const float* means, int n, void* temp, size_t* temp_bytes,
                                        uint64_t* keys_a, uint64_t* keys_b,
                                        int32_t* idx_a, int32_t* idx_b, cudaStream_t stream) {
    constexpr size_t kBboxPad = 256;
    if (temp == nullptr) {
        size_t cub_bytes = 0;
        cudaError_t st = cub::DeviceRadixSort::SortPairs(
            nullptr, cub_bytes, keys_a, keys_b, idx_a, idx_b, n, 0, 63, stream);
        *temp_bytes = kBboxPad + cub_bytes;
        return st;
    }
    if (n <= 0) return cudaSuccess;
    uint32_t* bbox = static_cast<uint32_t*>(temp);
    void* cub_tmp = static_cast<uint8_t*>(temp) + kBboxPad;
    size_t cub_bytes = *temp_bytes - kBboxPad;
    lite_raster::fast::init_bbox_kernel<<<1, 32, 0, stream>>>(bbox);
    const int rblocks = min(512, (n + 255) / 256);
    lite_raster::fast::reduce_bbox_kernel<<<rblocks, 256, 0, stream>>>(means, n, bbox);
    const int eblocks = min(2048, (n + 255) / 256);
    lite_raster::fast::encode_morton63_kernel<<<eblocks, 256, 0, stream>>>(means, n, bbox, keys_a, idx_a);
    return cub::DeviceRadixSort::SortPairs(
        cub_tmp, cub_bytes, keys_a, keys_b, idx_a, idx_b, n, 0, 63, stream);
}

extern "C" int fast_morton_sort_rebind(const float* src_means, const float* ov_means,
                                       const int32_t* raw_src, int n_keep, int new_n,
                                       void* temp, size_t* temp_bytes,
                                       uint64_t* keys_a, uint64_t* keys_b,
                                       int32_t* idx_a, int32_t* idx_b, cudaStream_t stream) {
    constexpr size_t kBboxPad = 256;
    if (new_n <= 0) return cudaSuccess;
    uint32_t* bbox = static_cast<uint32_t*>(temp);
    void* cub_tmp = static_cast<uint8_t*>(temp) + kBboxPad;
    size_t cub_bytes = *temp_bytes - kBboxPad;
    lite_raster::fast::init_bbox_kernel<<<1, 32, 0, stream>>>(bbox);
    const int rblocks = min(512, (new_n + 255) / 256);
    lite_raster::fast::reduce_bbox_rebind_kernel<<<rblocks, 256, 0, stream>>>(
        src_means, ov_means, raw_src, n_keep, new_n, bbox);
    const int eblocks = min(2048, (new_n + 255) / 256);
    lite_raster::fast::encode_morton63_rebind_kernel<<<eblocks, 256, 0, stream>>>(
        src_means, ov_means, raw_src, n_keep, new_n, bbox, keys_a, idx_a);
    return cub::DeviceRadixSort::SortPairs(
        cub_tmp, cub_bytes, keys_a, keys_b, idx_a, idx_b, new_n, 0, 63, stream);
}

extern "C" int fast_sh_moment_exponent_bytes() {
    return sizeof(lite_raster::planar_adam::ShMomentExponent);
}

extern "C" int fast_transfer_geometry_moments(uint16_t* target, const uint16_t* source, int rows,
                                              int stride, cudaStream_t stream) {
    using namespace lite_raster::fast;
    if (rows <= 0) return cudaSuccess;
    if constexpr (kInterleavedGeometryMoments) {
        size_t offset = 0;
        for (const int width : {3, 3, 4, 1}) {
            const size_t bytes = size_t(rows) * width * sizeof(*target);
            const auto status = source ? cudaMemcpyAsync(target + offset, source + offset, bytes,
                                                          cudaMemcpyDeviceToDevice, stream)
                                       : cudaMemsetAsync(target + offset, 0, bytes, stream);
            if (status != cudaSuccess) return status;
            offset += size_t(stride) * width;
        }
        return cudaSuccess;
    }
    const size_t pitch = size_t(stride) * sizeof(*target);
    const size_t width = size_t(rows) * sizeof(*target);
    if (source)
        return cudaMemcpy2DAsync(target, pitch, source, pitch, width, kGeomChannels, cudaMemcpyDeviceToDevice, stream);
    return cudaMemset2DAsync(target, pitch, 0, width, kGeomChannels, stream);
}

extern "C" int fast_rebind_compact_sh_and_moments(
    const lite_raster::fast::ShRestBlock* src_sh_rest,
    const uint16_t* src_geom_mv, const uint16_t* src_geom_exp,
    const lite_raster::fast::ShMomentBlock* src_sh_mv, const void* src_sh_exp_m,
    lite_raster::fast::ShRestBlock* dst_sh_rest,
    uint16_t* dst_geom_mv, uint16_t* dst_geom_exp,
    lite_raster::fast::ShMomentBlock* dst_sh_mv, void* dst_sh_exp_m,
    const int32_t* order, const int32_t* raw_src,
    int n_keep, int new_n, int source_stride, int target_stride, bool reset_moments, cudaStream_t stream) {
    using lite_raster::planar_adam::ShMomentExponent;
    const auto* src_exp = static_cast<const ShMomentExponent*>(src_sh_exp_m);
    auto* dst_exp = static_cast<ShMomentExponent*>(dst_sh_exp_m);
    if (new_n <= 0) return cudaSuccess;
    const int blocks = min(2048, (((new_n + 31) & ~31) + 127) / 128);
    if (reset_moments) {
        lite_raster::fast::rebind_compact_warp_kernel<true><<<blocks, 128, 0, stream>>>(
            src_sh_rest, src_geom_mv, src_geom_exp, src_sh_mv, src_exp,
            dst_sh_rest, dst_geom_mv, dst_geom_exp, dst_sh_mv, dst_exp,
            order, raw_src, n_keep, new_n, source_stride, target_stride);
    } else {
        lite_raster::fast::rebind_compact_warp_kernel<false><<<blocks, 128, 0, stream>>>(
            src_sh_rest, src_geom_mv, src_geom_exp, src_sh_mv, src_exp,
            dst_sh_rest, dst_geom_mv, dst_geom_exp, dst_sh_mv, dst_exp,
            order, raw_src, n_keep, new_n, source_stride, target_stride);
    }
    return cudaGetLastError();
}

extern "C" int fast_rebind_core_params(
    const float* src_means, const float* src_scales, const float* src_rots,
    const float* src_ops, const float* src_dc,
    const float* ov_means, const float* ov_scales, const float* ov_ops,
    float* dst_means, float* dst_scales, float* dst_rots,
    float* dst_ops, float* dst_dc,
    const int32_t* order, const int32_t* raw_src,
    int n_keep, int new_n, cudaStream_t stream) {
    if (new_n <= 0) return cudaSuccess;
    const int blocks = min(2048, (new_n + 255) / 256);
    lite_raster::fast::rebind_core_params_kernel<<<blocks, 256, 0, stream>>>(
        src_means, src_scales, src_rots, src_ops, src_dc,
        ov_means, ov_scales, ov_ops,
        dst_means, dst_scales, dst_rots, dst_ops, dst_dc,
        order, raw_src, n_keep, new_n);
    return cudaGetLastError();
}

extern "C" int fast_rebind_aux_stats(
    const float* s_grad, const float* s_abs, const int32_t* s_denom,
    const uint8_t* s_evis, const int32_t* s_ms,
    const float* s_vcnt, const float* s_meta, const float* s_ehi, const float* s_elo,
    const uint16_t* s_pseen, const uint16_t* s_phigh, const float* s_ploss,
    float* d_grad, float* d_abs, int32_t* d_denom,
    uint8_t* d_evis, int32_t* d_ms,
    float* d_vcnt, float* d_meta, float* d_ehi, float* d_elo,
    uint16_t* d_pseen, uint16_t* d_phigh, float* d_ploss,
    const int32_t* order, const int32_t* raw_src,
    int n_keep, int new_n, int child_step,
    bool do_grad, bool do_evis, bool do_freq, bool do_ms, cudaStream_t stream,
    const int32_t* probe_slots) {
    if (new_n <= 0 || !(do_grad || do_evis || do_freq || do_ms)) return cudaSuccess;
    const int blocks = min(2048, (new_n + 255) / 256);
    lite_raster::fast::rebind_aux_stats_kernel<<<blocks, 256, 0, stream>>>(
        s_grad, s_abs, s_denom, s_evis, s_ms, s_vcnt, s_meta, s_ehi, s_elo,
        d_grad, d_abs, d_denom, d_evis, d_ms, d_vcnt, d_meta, d_ehi, d_elo,
        order, raw_src, n_keep, new_n, child_step, do_grad, do_evis, do_freq, do_ms);
    if (do_freq && d_pseen) {
        const int pblocks = min(2048, (new_n + 7) / 8);
        lite_raster::fast::rebind_aux_probes_warp_kernel<<<pblocks, 256, 0, stream>>>(
            s_pseen, s_phigh, s_ploss, d_pseen, d_phigh, d_ploss,
            order, raw_src, n_keep, new_n, probe_slots);
    }
    return cudaGetLastError();
}

extern "C" int fast_rebind_probe_slots(const int32_t* src_slots, int32_t* dst_slots,
                                       const int32_t* order, const int32_t* raw_src,
                                       int n_keep, int new_n, int first_child_slot, cudaStream_t stream) {
    const int blocks = min(2048, (new_n + 255) / 256);
    lite_raster::fast::rebind_probe_slots_kernel<<<blocks, 256, 0, stream>>>(
        src_slots, dst_slots, order, raw_src, n_keep, new_n, first_child_slot);
    return cudaGetLastError();
}

extern "C" int fast_opacity_decay(float* opacities, int n, float decay, cudaStream_t stream) {
    if (n <= 0) return cudaSuccess;
    const int blocks = min(2048, (n + 255) / 256);
    lite_raster::fast::opacity_decay_kernel<<<blocks, 256, 0, stream>>>(opacities, n, decay);
    return cudaGetLastError();
}

extern "C" int fast_axis_densify_step(
    const lite_raster::fast::SessionBuffers* buf, int n, int step,
    float grad_thresh, float shrink, float offset_mult, float child_op_scale,
    float prune_min_op, float densify_prune_min_op, bool op_gate, bool clear_probes,
    int32_t* out_raw_src, float* out_ov_means, float* out_ov_scales, float* out_ov_ops,
    int* d_counts, int max_out, cudaStream_t stream) {
    if (n <= 0) return cudaSuccess;
    cudaMemsetAsync(d_counts, 0, 2 * sizeof(int), stream);
    const int blocks = min(2048, (((n + 31) & ~31) + 255) / 256);
    int32_t* out_child_src = out_raw_src + max_out;
#ifdef LITE_PARITY_AXIS_PROBE_CLEAR
    constexpr bool inline_probes = false;
#else
    constexpr bool inline_probes = true;
#endif
    lite_raster::fast::axis_densify_kernel<inline_probes><<<blocks, 256, 0, stream>>>(
        *buf, n, step, grad_thresh, shrink, offset_mult, child_op_scale,
        prune_min_op, densify_prune_min_op, op_gate, clear_probes,
        out_raw_src, out_child_src, out_ov_means, out_ov_scales, out_ov_ops,
        d_counts, max_out);
#ifdef LITE_PARITY_AXIS_PROBE_CLEAR
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    if (clear_probes) {
        // The child list contains exactly the split parents that the next rebind keeps.
        lite_raster::fast::clear_axis_parent_probes_kernel<<<min(512, (n + 7) / 8), 256, 0, stream>>>(
            *buf, out_child_src, d_counts + 1, max_out);
    }
#endif
    return cudaGetLastError();
}

extern "C" int fast_reset_stats(float* xyz_grad, float* xyz_abs, int32_t* denom,
                                float* view_cnt, float* max_eta, float* eta_high, float* eta_low,
                                uint8_t* ever_vis, uint16_t* probe_seen, uint16_t* probe_high, float* probe_loss,
                                int n, bool include_structure, cudaStream_t stream,
                                bool clear_packed_visibility) {
    if (n <= 0) return cudaSuccess;
    const int blocks = min(2048, (n + 255) / 256);
    if (include_structure) {
        lite_raster::fast::reset_stats_kernel<true><<<blocks, 256, 0, stream>>>(
            xyz_grad, xyz_abs, denom, view_cnt, max_eta, eta_high, eta_low, ever_vis,
            probe_seen, probe_high, probe_loss, n, clear_packed_visibility);
    } else {
        lite_raster::fast::reset_stats_kernel<false><<<blocks, 256, 0, stream>>>(
            xyz_grad, xyz_abs, denom, view_cnt, max_eta, eta_high, eta_low, ever_vis,
            probe_seen, probe_high, probe_loss, n, clear_packed_visibility);
    }
    return cudaGetLastError();
}
