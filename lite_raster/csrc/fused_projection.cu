// Dense pinhole projection. Use gsplat's projection,
// quaternion adjoints and center-path moment transform for the basic outputs.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <type_traits>
#include <cooperative_groups.h>
#include <cub/block/block_scan.cuh>
#include "adam.cuh"
#include "pinhole.cuh"
#include "rade_geometry.cuh"
#include "tile_intersections.cuh"

namespace {
using namespace gsplat;
using V = vec3<float>;
using Q = vec4<float>;
using M = mat3<float>;
using M2 = mat2<float>;
enum Output { Radius, XY, Z, Conic, Direction, LegacyNormal, Distance, Compensation, Plane, Normal };
enum Mode { Planes = 1, Normals = 2, Legacy = 4 };

__device__ V grad3(const float *v, int i) { return v ? glm::make_vec3(v + 3*i) : V(0.f); }
__device__ float grad1(const float *v, int i) { return v ? v[i] : 0.f; }
__device__ float *out3(void *p, int i) { return static_cast<float *>(p) + 3*i; }
__device__ void put3(float *p, V v) { p[0] = v.x; p[1] = v.y; p[2] = v.z; }

// Explicit three-term contractions preserve gsplat's FP32 rounding. A changed
// radius at an integer boundary can alter the tile list and every later blend.
__device__ float dot_yxz(V a, V b) {
    return __fmaf_rn(a.z, b.z, __fmaf_rn(a.x, b.x, __fmul_rn(a.y, b.y)));
}
// Adjoint of the symmetric 2D inverse. Thin ellipses amplify rounding in
// these cancelling products, so contract the same pairs as gsplat.
__device__ M2 inverse_adjoint(V p, V g) {
    const float off = .5f * g.y;
    const float shared = __fmul_rn(-p.y, off);
    float aa = __fmaf_rn(-p.x, g.x, shared);
    float ba = __fmaf_rn(-p.y, g.x, __fmul_rn(-p.z, off));
    float ab = __fmaf_rn(-p.x, off, __fmul_rn(-p.y, g.z));
    float bb = __fmaf_rn(-p.z, g.z, shared);
    return M2(__fmaf_rn(p.x, aa, __fmul_rn(p.y, ab)), __fmaf_rn(p.x, ba, __fmul_rn(p.y, bb)),
              __fmaf_rn(p.y, aa, __fmul_rn(p.z, ab)), __fmaf_rn(p.y, ba, __fmul_rn(p.z, bb)));
}
__device__ M covariance(M axes, V s) {
    M rows = glm::transpose(M(axes[0]*s.x, axes[1]*s.y, axes[2]*s.z));
    M cov;
    for (int j = 0; j < 3; ++j) for (int k = j; k < 3; ++k)
        cov[j][k] = cov[k][j] = dot_yxz(rows[j], rows[k]);
    return cov;
}
__device__ M camera_covariance(M R, M cov) {
    M rows = glm::transpose(R), tmp, result;
    for (int c = 0; c < 3; ++c) for (int r = 0; r < 3; ++r) {
        V a = rows[r], b = cov[c];
        tmp[c][r] = c < 2 ? dot_yxz(a,b)
                          : __fmaf_rn(a.z,b.z,__fmaf_rn(a.y,b.y,__fmul_rn(a.x,b.x)));
    }
    tmp = glm::transpose(tmp);
    for (int c = 0; c < 3; ++c) for (int r = 0; r < 3; ++r)
        result[c][r] = dot_yxz(tmp[r], rows[c]);
    return result;
}
__device__ V precision_scale(V s, bool &regular) {
    const int axis = s.x <= s.y && s.x <= s.z ? 0 : (s.y <= s.z ? 1 : 2);
    regular = s[axis] > 1e-7f;
    V inv(0.f);
    if (regular) {
        for (int k = 0; k < 3; ++k) inv[k] = __fdiv_rn(s[axis], s[k]);
    } else {
        inv[axis] = 1.f;
    }
    return inv;
}

// Match the torch matrix products used by the independent RaDe path.
template<bool Batched = false>
__device__ M mm(M a, M b) {
    M result;
    for (int c = 0; c < 3; ++c)
        for (int r = 0; r < 3; ++r) {
            float head = __fmaf_rn(a[1][r], b[c][1], __fmul_rn(a[0][r], b[c][0]));
            result[c][r] = Batched ? __fadd_rn(head, __fmul_rn(a[2][r], b[c][2]))
                                   : __fmaf_rn(a[2][r], b[c][2], head);
        }
    return result;
}

#include "smg_window.cuh"

struct NoStep {};
struct Activated { V mean, scale; Q quat; float alpha, length; };
struct CountOnly { __device__ void span(int, int, int, bool) {} };

__device__ __forceinline__ Activated activate_row(const lite_raster::ProjectionStep &step, int64_t row) {
    const V mean = glm::make_vec3(step.raw[0]+3*row), raw = glm::make_vec3(step.raw[1]+3*row);
    const V scale(expf(raw.x), expf(raw.y), expf(raw.z));
    const Q q = glm::make_vec4(step.raw[2]+4*row);
    const float xy = __fadd_rn(__fmul_rn(q.x,q.x),__fmul_rn(q.y,q.y));
    const float zw = __fadd_rn(__fmul_rn(q.z,q.z),__fmul_rn(q.w,q.w));
    const float length = __fsqrt_rn(__fadd_rn(xy,zw)), norm = fmaxf(length,1e-12f);
    const Q quat(__fdiv_rn(q.x,norm),__fdiv_rn(q.y,norm),__fdiv_rn(q.z,norm),__fdiv_rn(q.w,norm));
    const float alpha = __fdiv_rn(1.f,1.f+expf(-step.raw[3][row]));
    return {mean, scale, quat, alpha, length};
}

__device__ void update_geometry(const lite_raster::ProjectionArgs &a, const lite_raster::ProjectionStep &step,
                                int i, V gm, V gs, Q gq, float opacity_grad, const Activated *active = nullptr) {
    const int64_t row = step.ids[i];
    if (step.geometry_grad) {
        const Q q = active ? active->quat : glm::make_vec4(a.quat + 4*i);
        float length = active ? active->length : step.length[i], norm = fmaxf(length, 1.e-12f);
        float dot = length >= 1.e-12f ? q[0]*gq[0] + q[1]*gq[1] + q[2]*gq[2] + q[3]*gq[3] : 0.f;
        for (int j = 0; j < 3; ++j) lite_raster::adam_update_selected<false>(step.groups[0], row*3+j, gm[j]);
        for (int j = 0; j < 4; ++j)
            lite_raster::adam_update_selected<false>(step.groups[2], row*4+j, __fdiv_rn(gq[j] - q[j]*dot, norm));
    }
    if (step.geometry_grad || step.d_scale) {
        gs += grad3(step.d_scale, i);
        for (int j = 0; j < 3; ++j)
            lite_raster::adam_update_selected<false>(step.groups[1], row*3+j, (active ? active->scale[j] : a.scale[3*i+j]) * gs[j]);
    }
    if (step.d_opacity) {
        float alpha = active ? active->alpha : step.alpha[i];
        lite_raster::adam_update_selected<false>(step.groups[3], row, opacity_grad * (1.f - alpha) * alpha);
    }
}

template<int Mode, bool Back, bool WriteSortKeys, bool Count=false, class Step>
__device__ __forceinline__ void project_view(lite_raster::ProjectionArgs a, Step step, int i,
                                             V &sum_m, V &sum_s, Q &sum_q, float opacity_comp_grad = 0.f,
                                             const Activated *active = nullptr) {
    constexpr bool fused = !std::is_same_v<Step, NoStep>;
    constexpr bool plane = Mode & Planes, normal = Mode & Normals, legacy = Mode & Legacy;
    int *radii = static_cast<int *>(a.out[Radius]);
    if constexpr (Back) {
        if constexpr (fused) if (!step.geometry_grad) return;
        if (!radii[i]) return;
    } else {
        radii[i] = 0;
        if constexpr (Count) a.tile_counts[i] = 0;
        if constexpr (fused) step.opacity[i] = a.out[Compensation] ? 0.f : (active ? active->alpha : step.alpha[i]);
        put3(out3(a.out[Direction], i), V(0.f));
        if (a.out[Compensation]) static_cast<float *>(a.out[Compensation])[i] = 0.f;
        if constexpr (legacy) {
            put3(out3(a.out[LegacyNormal], i), V(0.f));
            static_cast<float *>(a.out[Distance])[i] = 0.f;
        }
        if constexpr (plane) put3(out3(a.out[Plane], i), V(0.f));
        if constexpr (normal) put3(out3(a.out[Normal], i), V(0.f));
    }

    const float *v = a.view;
    const M R(v[0],v[4],v[8], v[1],v[5],v[9], v[2],v[6],v[10]);
    const V mean = active ? active->mean : glm::make_vec3(a.mean + 3*i), t(v[3],v[7],v[11]);
    const V m = R * mean + t;
    if constexpr (!Back) if (!(m.z >= 0.01f && m.z <= 1e10f)) return;
    const V s = active ? active->scale : glm::make_vec3(a.scale + 3*i);
    const Q quat = active ? active->quat : glm::make_vec4(a.quat + 4*i);
    const M axes = quat_to_rotmat(quat), cov = covariance(axes, s);
    const M cov_c = camera_covariance(R, cov);
    const float fx = a.K[0], fy = a.K[4], cx = a.K[2], cy = a.K[5];
    const V dir = mean - glm::make_vec3(a.center);

    if constexpr (!Back) {
        M2 c2, inv;
        vec2<float> xy;
        persp_proj(m, cov_c, fx, fy, cx, cy, a.w, a.h, c2, xy);
        float compensation;
        const float det = add_blur(a.eps, c2, compensation);
        if (det <= 0.f) return;
        inverse(c2, inv);
#ifdef OPACITY_AWARE_RADIUS
        float ext=3.33f;
        if constexpr (fused) {
            const float opacity=(active ? active->alpha : step.alpha[i])*(a.out[Compensation]?compensation:1.f);
            const float compact = a.compact_box_mult;
            const float alpha_scale = compact < 1.f ? 256.f : 255.f;
            if (!(opacity >= 1.f / alpha_scale)) return;
            ext = fminf(ext, sqrtf(fmaxf(0.f, 2.f * compact * __logf(opacity * alpha_scale))));
        }
        const float rx=ceilf(ext*sqrtf(fmaxf(c2[0][0],0.f))),ry=ceilf(ext*sqrtf(fmaxf(c2[1][1],0.f)));
        if (!(rx>0.f && ry>0.f) || (rx<=a.clip && ry<=a.clip) || xy.x+rx<=0 || xy.x-rx>=a.w ||
            xy.y+ry<=0 || xy.y-ry>=a.h) return;
        radii[i]=int(fmaxf(rx,ry));
#else
        const float half_trace = .5f * (c2[0][0] + c2[1][1]);
        const float radius = ceilf(3.f * sqrtf(half_trace + sqrtf(fmaxf(.01f, half_trace*half_trace-det))));
        if (radius <= a.clip || xy.x+radius <= 0 || xy.x-radius >= a.w ||
            xy.y+radius <= 0 || xy.y-radius >= a.h) return;
        radii[i] = int(radius);
#endif
        if constexpr (fused)
            if (a.out[Compensation]) step.opacity[i] = (active ? active->alpha : step.alpha[i]) * compensation;
        float *pos = static_cast<float *>(a.out[XY]) + 2*i;
        pos[0] = xy.x; pos[1] = xy.y;
        static_cast<float *>(a.out[Z])[i] = m.z;
        if constexpr (WriteSortKeys) {
            float sort_z = fmaf(a.sort_direction[0], m.x, fmaf(a.sort_direction[1], m.y, m.z));
            if (isnan(sort_z)) sort_z = m.z;
            // Map signed FP32 to ascending unsigned order, with one representation for zero.
            const uint32_t bits = __float_as_uint(sort_z == 0.f ? 0.f : sort_z);
            a.sort_keys[i] = bits ^ ((0u - (bits >> 31)) | 0x80000000u);
        }
        put3(out3(a.out[Conic], i), V(inv[0][0], inv[0][1], inv[1][1]));
        if constexpr (Count) {
            CountOnly counter;
            a.tile_counts[i] = lite_raster::precise_tiles(
                make_float2(xy.x,xy.y), inv[0][0], inv[0][1], inv[1][1], step.opacity[i], a.tile_width_px, a.tile_height_px,
                (a.w-1)/a.tile_width_px+1, (a.h-1)/a.tile_height_px+1, counter, a.compact_box_mult);
        }
        put3(out3(a.out[Direction], i), dir);
        if (a.out[Compensation]) static_cast<float *>(a.out[Compensation])[i] = compensation;
        if constexpr (legacy) {
            float d = glm::dot(dir, axes[2]);
            float sign = d > 0 ? -1.f : 1.f;
            put3(out3(a.out[LegacyNormal], i), sign * axes[2]);
            static_cast<float *>(a.out[Distance])[i] = sign*d;
        }
    }

    V gm(0.f), gs(0.f), gt(0.f);
    Q gq(0.f);
    M gR(0.f);
    if constexpr (plane || normal) {
        if (!Back || a.up[Plane] || a.up[Normal]) {
            bool regular;
            V inv_scale = precision_scale(s, regular);
            M prec = covariance(axes, inv_scale);
            M pc_row = glm::transpose(mm(mm<true>(R, prec), glm::transpose(R)));
            // torch's separate mean GEMM contracts x,y,z in this order,
            // followed by a separately rounded addition of the translation.
            V rade_m;
            for (int j = 0; j < 3; ++j)
                rade_m[j] = __fadd_rn(t[j], __fmaf_rn(R[2][j], mean.z,
                       __fmaf_rn(R[1][j], mean.y, __fmul_rn(R[0][j], mean.x))));
            V gm_r(0.f);
            M gp_row(0.f);
            const V gplane = grad3(a.up[Plane], i), gnormal = grad3(a.up[Normal], i);
            if (Back && !a.gv) {
                const M Rt = glm::transpose(R);
                rade_geometry<plane, normal, true, true>(
                    glm::value_ptr(rade_m), glm::value_ptr(pc_row), a.K, a.w, a.h,
                    nullptr, nullptr, glm::value_ptr(gplane), glm::value_ptr(gnormal), glm::value_ptr(Rt),
                    glm::value_ptr(gm_r), glm::value_ptr(gp_row));
            } else {
                rade_geometry<plane, normal, Back, false>(
                    glm::value_ptr(rade_m), glm::value_ptr(pc_row), a.K, a.w, a.h,
                    !Back && plane ? out3(a.out[Plane], i) : nullptr, !Back && normal ? out3(a.out[Normal], i) : nullptr,
                    glm::value_ptr(gplane), glm::value_ptr(gnormal), nullptr,
                    glm::value_ptr(gm_r), glm::value_ptr(gp_row));
            }
            if constexpr (Back) {
                M gp = glm::transpose(gp_row);
                if (a.gv) {
                    pos_world_to_cam_vjp(R, t, mean, gm_r, gR, gt, gm);
                    gR += gp * R * glm::transpose(prec) + glm::transpose(gp) * R * prec;
                    gp = mm(glm::transpose(R), mm(gp, R));
                } else gm += gm_r;
                V gi(0.f);
                quat_scale_to_covar_vjp(quat, inv_scale, axes, gp, gq, gi);
                if (regular)
                    for (int k = 0; k < 3; ++k) gs[k] -= __fdiv_rn(gi[k]*inv_scale[k], s[k]);
            }
        }
    }

    if constexpr (Back) {
        V conic = glm::make_vec3(out3(a.out[Conic], i)), gc = grad3(a.up[Conic], i);
        const M2 inv(conic.x,conic.y,conic.y,conic.z);
        M2 gc2 = inverse_adjoint(conic, gc);
        float gcomp = grad1(a.up[Compensation], i) + opacity_comp_grad;
        if (a.out[Compensation] && (a.up[Compensation] || gcomp != 0.f))
            add_blur_vjp(a.eps, inv, static_cast<float *>(a.out[Compensation])[i], gcomp, gc2);
        for (int j = 0; j < 4; j += 2)
            if (a.stats[j])
                project_position_moments(m, R, fx, fy,
                                         a.stats[j]+6*i, a.stats[j+1]+10*i);
        M gcov_c(0.f), gcov(0.f);
        V gmc(0.f);
        persp_proj_vjp(m, cov_c, fx, fy, cx, cy, a.w, a.h, gc2,
                       a.up[XY] ? glm::make_vec2(a.up[XY]+2*i) : vec2<float>(0.f), gmc, gcov_c);
        gmc.z += grad1(a.up[Z], i);
        pos_world_to_cam_vjp(R, t, mean, gmc, gR, gt, gm);
        covar_world_to_cam_vjp(R, cov, gcov_c, gR, gcov);
        gm += grad3(a.up[Direction], i);
        if constexpr (legacy) {
            const float sign = glm::dot(dir, axes[2]) > 0 ? -1.f : 1.f;
            float gd = sign * grad1(a.up[Distance], i);
            gm += gd * axes[2];
            V gn = sign * grad3(a.up[LegacyNormal], i) + gd * dir;
            quat_scale_to_normal_covar_vjp(quat, s, axes, gcov, gn, gq, gs);
        } else {
            quat_scale_to_covar_vjp(quat, s, axes, gcov, gq, gs);
        }
        sum_m += gm;
        sum_s += gs;
        sum_q += gq;
        if (a.gv) {
            auto group = cooperative_groups::coalesced_threads();
            for (int r = 0; r < 3; ++r) for (int c = 0; c < 4; ++c) {
                float value = c == 3 ? gt[r] : gR[c][r];
                for (int step = 1; step < group.size(); step *= 2) {
                    float other = group.shfl_down(value, step);
                    if (int(group.thread_rank()) + step < int(group.size())) value += other;
                }
                if (group.thread_rank() == 0) atomicAdd(a.gv + r*4+c, value);
            }
        }
    }
}

template<bool WriteSortKeys>
__device__ __forceinline__ lite_raster::ProjectionArgs camera_args(lite_raster::ProjectionArgs a, int camera) {
    if (camera == 0) return a;
    const int64_t base = int64_t(camera) * a.n;
    a.view += 16 * camera;
    a.K += 9 * camera;
    a.center += 3 * camera;
    if constexpr (WriteSortKeys) {
        a.sort_direction += 2 * camera;
        a.sort_keys += base;
    }
    if (a.gv) a.gv += 16 * camera;
    if (a.tile_counts) a.tile_counts += base;
    constexpr int widths[] = {1, 2, 1, 3, 3, 3, 1, 1, 3, 3};
    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        if (a.out[k]) a.out[k] = static_cast<char *>(a.out[k]) + 4 * base * widths[k];
        if (a.up[k]) a.up[k] += base * widths[k];
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k)
        if (a.stats[k]) a.stats[k] += base * (k % 2 ? 10 : 6);
    return a;
}

__device__ bool has_projection_gradient(const lite_raster::ProjectionArgs &a,int i) {
    if (!static_cast<const int *>(a.out[Radius])[i]) return false;
    constexpr int widths[] = {0,2,1,3,3,3,1,1,3,3};
    #pragma unroll
    for (int k=1;k<10;++k) if (a.up[k])
        for (int c=0;c<widths[k];++c)
            if (a.up[k][int64_t(i)*widths[k]+c]!=0.f) return true;
    return false;
}

__device__ __forceinline__ float variance_value(const lite_raster::AdamGroup &a, int64_t offset) {
    return a.moment_format == 1 ? lite_raster::load_value<true>(a.second, offset) : a.second[offset];
}

template<int B>
__global__ void project_smg_window(lite_raster::ProjectionArgs a, lite_raster::ProjectionWindow window) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n)
        return;
    unsigned visible = 0;
    #pragma unroll
    for (int c = 0; c < B; ++c)
        visible |= unsigned(window.active[int64_t(c) * a.n + i]) << c;
    if (!visible)
        return;

    Window values(window, i);
    #pragma unroll 1
    for (int c = 0; c < B; ++c) {
        if (!(visible & (1u << c)))
            continue;
        auto view = camera_args<false>(a, c);
        float world[10] = {};
        if (static_cast<const int *>(view.out[Radius])[i]) {
            const float *v = view.view;
            const M R(v[0],v[4],v[8], v[1],v[5],v[9], v[2],v[6],v[10]);
            const V mean = glm::make_vec3(view.mean + 3*i), t(v[3],v[7],v[11]);
            const V m = R * mean + t;
            project_position_moments(m, R, view.K[0], view.K[4], view.stats[0] + 6*i, world);
        }
        values.accumulate(window, int64_t(c) * a.n + i, world);
    }
    values.store(window, i);
}

template<bool Single>
__device__ void accumulate_density(const lite_raster::ProjectionArgs &a, const lite_raster::DensityProjectionStep &step,
                                   int compact_row, int64_t row, bool &visible, float &entropy_views) {
    float signed_sum = 0.f, absolute_sum = 0.f;
    int count = 0;
    if (!step.visible_counts) return;
    for (int c = 0; c < (Single ? 1 : a.cameras); ++c) {
        int64_t p = int64_t(c) * a.n + compact_row;
        if (step.visible_counts[p] <= 0) continue;
        visible = true;
        ++count;
        if (step.view_totals) entropy_views += 1.f / max(step.view_totals[c], 1);
        if (step.gradient_sum) {
            float gx = a.up[XY][2*p] * (.5f * a.w);
            float gy = a.up[XY][2*p+1] * (.5f * a.h);
            const auto ab = step.absolute[p];
            float ax = ab.x * (.5f * a.w), ay = ab.y * (.5f * a.h);
            signed_sum += sqrtf(gx*gx + gy*gy);
            absolute_sum += sqrtf(ax*ax + ay*ay);
        }
    }
    if (step.gradient_sum && count) {
        step.gradient_sum[row] += signed_sum;
        step.absolute_sum[row] += absolute_sum;
        step.observations[row] += count;
        step.seen[row] = true;
    }
}

__device__ void density_epilogue(const lite_raster::DensityProjectionStep &step, int64_t row,
                                 const Activated &active, V old_scale, float old_opacity,
                                 bool visible, float entropy_views, bool optimizer_updated) {
    const auto &scale = step.groups[1], &opacity = step.groups[3];
    if (visible && step.scale_regularization > 0.f) {
        for (int k = 0; k < 3; ++k) {
            const int64_t j = 3*row + k;
            const float denominator = sqrtf(variance_value(scale,j)) * step.inverse_bias_root + step.epsilon;
            const float p = step.scale_regularization * active.scale[k] / denominator;
            scale.param[j] -= step.raw_lr_scale * fminf(10.f, fmaxf(-10.f,p));
        }
    }
    if (entropy_views > 0.f) {
        const float denominator = sqrtf(variance_value(opacity,row)) * step.inverse_bias_root + step.epsilon;
        const float p = -step.opacity_entropy * old_opacity * active.alpha * (1.f - active.alpha) * entropy_views / denominator;
        opacity.param[row] -= step.raw_lr_opacity * fminf(10.f, fmaxf(-10.f,p));
    }
    if (step.ema_scales && optimizer_updated) {
        for (int k = 0; k < 3; ++k) {
            const int64_t j = 3*row + k;
            step.ema_scales[j] -= step.ema_weight * (scale.param[j] - old_scale[k]);
        }
        step.ema_opacity[row] -= step.ema_weight * (opacity.param[row] - old_opacity);
    }
}

template<int Mode, bool Back, bool WriteSortKeys, class Step, bool Recompute = false,
         bool Selective = false, bool Single = false, bool Count = false>
__global__ void project(lite_raster::ProjectionArgs a, Step step) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n) return;
    V gm(0.f), gs(0.f);
    Q gq(0.f);
    constexpr bool fused = !std::is_same_v<Step, NoStep>;
    constexpr bool density = std::is_same_v<Step, lite_raster::DensityProjectionStep>;
    if constexpr (!Back) {
        if constexpr (fused) step.opacity += int64_t(blockIdx.y) * a.n;
        project_view<Mode, false, WriteSortKeys, Count>(camera_args<WriteSortKeys>(a, blockIdx.y), step, i, gm, gs, gq);
    } else {
        if constexpr (Recompute && Selective && Single && fused && !density) {
            if (!step.d_scale && !a.out[Compensation] && !a.stats[0] && !a.stats[2] && !a.gv
                && !has_projection_gradient(a,i) && (!step.d_opacity || step.d_opacity[i]==0.f))
                return;
        }
        int64_t row = 0;
        V old_scale(0.f);
        float old_opacity = 0.f, entropy_views = 0.f;
        bool visible = false;
        if constexpr (density) {
            row = step.ids[i];
            accumulate_density<Single>(a, step, i, row, visible, entropy_views);
            // Exact tile counts are also the support of the raster adjoint.
            if (step.visible_counts && !visible) return;
            if (step.ema_scales) old_scale = glm::make_vec3(step.raw[1] + 3*row);
            if (step.ema_scales || entropy_views > 0.f) old_opacity = step.raw[3][row];
        }
        Activated activated{};
        const Activated *active = nullptr;
        if constexpr (Recompute) {
            activated = activate_row(step, step.ids[i]);
            active = &activated;
        }
        float opacity_grad = 0.f;
        bool signal = false;
        for (int c = 0; c < (Single ? 1 : a.cameras); ++c) {
            auto view = Single ? a : camera_args<false>(a, c);
            float comp_grad = 0.f;
            bool view_signal = true;
            if constexpr (fused) {
                if constexpr (Selective) {
                    view_signal = has_projection_gradient(view,i);
                    signal |= view_signal;
                }
                if (step.d_opacity) {
                    const float g = step.d_opacity[int64_t(c) * a.n + i];
                    if constexpr (Selective) signal |= g!=0.f;
                    if (view.out[Compensation]) {
                        comp_grad = __fmul_rn(g, active ? active->alpha : step.alpha[i]);
                        opacity_grad += g * static_cast<const float *>(view.out[Compensation])[i];
                    } else {
                        opacity_grad += g;
                    }
                }
            }
            if constexpr (Selective)
                if (!view_signal && comp_grad==0.f && !view.stats[0] && !view.stats[2] && !view.gv) continue;
            project_view<Mode, true, false>(view, step, i, gm, gs, gq, comp_grad, active);
        }
        if constexpr (fused) {
            if constexpr (Selective) if (step.d_scale) {
                const V g=grad3(step.d_scale,i);
                signal |= g.x!=0.f || g.y!=0.f || g.z!=0.f;
            }
            if (!Selective || signal) update_geometry(a, step, i, gm, gs, gq, opacity_grad, active);
            if constexpr (density)
                density_epilogue(step, row, activated, old_scale, old_opacity, visible, entropy_views, signal);
        } else {
            if (a.gm) put3(a.gm + 3*i, gm);
            if (a.gs) put3(a.gs + 3*i, gs);
            if (a.gq) for (int j = 0; j < 4; ++j) a.gq[4*i+j] = gq[j];
        }
    }
}

template<int Mode, bool WriteSortKeys, bool Recompute, bool Count, bool Single = false>
__global__ void gather_project(lite_raster::ProjectionArgs a, lite_raster::ProjectionStep step) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n) return;
    const Activated active = activate_row(step, step.ids[i]);
    put3(const_cast<float*>(a.scale)+3*i, active.scale);
    if constexpr (!Recompute) {
        put3(const_cast<float*>(a.mean)+3*i, active.mean);
        for (int j=0;j<4;++j) const_cast<float*>(a.quat)[4*i+j] = active.quat[j];
        const_cast<float*>(step.alpha)[i] = active.alpha;
        const_cast<float*>(step.length)[i] = active.length;
    }
    V gm(0.f), gs(0.f); Q gq(0.f);
    if constexpr (Single) {
        project_view<Mode,false,WriteSortKeys,Count>(a,step,i,gm,gs,gq,0.f,&active);
    } else for (int c=0;c<a.cameras;++c) {
        auto view = camera_args<WriteSortKeys>(a,c);
        auto camera_step = step;
        camera_step.opacity += int64_t(c)*a.n;
        project_view<Mode,false,WriteSortKeys,Count>(view,camera_step,i,gm,gs,gq,0.f,&active);
    }
}

template<bool Single, bool Scan = false>
__global__ void project_pending_rows(lite_raster::ProjectionArgs args,lite_raster::ProjectionStep step,
                                     const int *clusters,const int *count,int cluster,int64_t *ids,
                                     int* starts = nullptr, int64_t* totals = nullptr) {
    const int begin = blockIdx.x * blockDim.x;
    const int i = begin + threadIdx.x, capacity = args.n;
    const int n=*count;
    if constexpr (Scan) {
        if (begin >= n) {
            if (threadIdx.x == 0) totals[blockIdx.x] = 0;
            return;
        }
    } else if (i >= capacity) {
        return;
    } else if (i >= n) {
        // The compact camera-major rows occupy the prefix of every output.
        // Only the count scan reads the unused suffix.
        if constexpr (Single) args.tile_counts[i]=0;
        else for (int c=0;c<args.cameras;++c)
            args.tile_counts[int64_t(args.cameras)*n+int64_t(c)*(capacity-n)+i-n]=0;
        return;
    }
    int local_count = 0;
    if (!Scan || i < n) {
        const int64_t row = int64_t(clusters[i / cluster]) * cluster + i % cluster;
        ids[i] = row;
        if constexpr (!Single) args.n = n;
        const Activated active = activate_row(step, row);
        put3(const_cast<float*>(args.scale) + 3 * i, active.scale);
        V gm(0.f), gs(0.f);
        Q gq(0.f);
        if constexpr (Single) {
            project_view<0, false, false, true>(args, step, i, gm, gs, gq, 0.f, &active);
        } else for (int c = 0; c < args.cameras; ++c) {
            auto camera_step = step;
            camera_step.opacity += int64_t(c) * n;
            project_view<0, false, false, true>(camera_args<false>(args, c), camera_step, i, gm, gs, gq, 0.f, &active);
        }
        if constexpr (Scan) local_count = args.tile_counts[i];
    }
    if constexpr (Scan) {
        using ScanBlock = cub::BlockScan<int, lite_raster::PendingProjectionThreads>;
        __shared__ typename ScanBlock::TempStorage scratch;
        int offset, total;
        ScanBlock(scratch).ExclusiveSum(local_count, offset, total);
        if (i < n) starts[i] = offset;
        if (threadIdx.x == 0) totals[blockIdx.x] = total;
    }
}

// Consecutive CTAs project the same physical block into different views.
__global__ void project_pending_views(lite_raster::ProjectionArgs args, lite_raster::ProjectionStep step,
                                      const int *clusters, const int *count, int cluster, int64_t *ids) {
    const int c=blockIdx.x%args.cameras;
    const int i=(blockIdx.x/args.cameras)*blockDim.x+threadIdx.x;
    const int capacity=args.n;
    if (i>=capacity) return;
    const int n=*count;
    if (i>=n) {
        args.tile_counts[int64_t(args.cameras)*n+int64_t(c)*(capacity-n)+i-n]=0;
        return;
    }
    const int64_t row=int64_t(clusters[i/cluster])*cluster+i%cluster;
    const Activated active=activate_row(step,row);
    if (!c) {
        ids[i]=row;
        put3(const_cast<float*>(args.scale)+3*i,active.scale);
    }
    args.n=n;
    step.opacity+=int64_t(c)*n;
    V gm(0.f),gs(0.f);
    Q gq(0.f);
    project_view<0,false,false,true>(camera_args<false>(args,c),step,i,gm,gs,gq,0.f,&active);
}

__global__ void projection_counts(const int *rows,const int64_t *totals,int64_t *meta,bool two_stage) {
    meta[0]=*rows;
    meta[1]=totals[0];
    if (two_stage) meta[2]=totals[1];
}

template<int Mode,bool Sort,bool Recompute>
void launch_gather(const lite_raster::ProjectionArgs &a,lite_raster::ProjectionStep step,int blocks,cudaStream_t stream) {
    if constexpr (Mode==0) if (a.cameras==1) {
        if (a.tile_counts) gather_project<Mode,Sort,Recompute,true,true><<<blocks,128,0,stream>>>(a,step);
        else gather_project<Mode,Sort,Recompute,false,true><<<blocks,128,0,stream>>>(a,step);
        return;
    }
    if (a.tile_counts) gather_project<Mode,Sort,Recompute,true><<<blocks,128,0,stream>>>(a,step);
    else gather_project<Mode,Sort,Recompute,false><<<blocks,128,0,stream>>>(a,step);
}

template<int Mode, class Step>
void launch(const lite_raster::ProjectionArgs &a, cudaStream_t stream, bool back, Step step) {
    const int blocks = (a.n - 1) / 128 + 1;
    if constexpr (!std::is_same_v<Step,NoStep>) {
        if (step.raw[0]) {
            if (back && step.recompute) {
                if constexpr (Mode==0) if (a.cameras==1 && step.selective) {
                    project<Mode,true,false,Step,true,true,true><<<blocks,128,0,stream>>>(a,step);
                    return;
                }
                if (step.selective) project<Mode,true,false,Step,true,true><<<blocks,128,0,stream>>>(a,step);
                else project<Mode,true,false,Step,true><<<blocks,128,0,stream>>>(a,step);
                return;
            }
            if (!back) {
                if (step.recompute) {
                    if (a.sort_keys) launch_gather<Mode,true,true>(a,step,blocks,stream);
                    else launch_gather<Mode,false,true>(a,step,blocks,stream);
                } else {
                    if (a.sort_keys) launch_gather<Mode,true,false>(a,step,blocks,stream);
                    else launch_gather<Mode,false,false>(a,step,blocks,stream);
                }
                return;
            }
        }
    }
    if constexpr (!std::is_same_v<Step, NoStep>) {
        if (!back && a.tile_counts) {
            // Prepared parameter rows are shared across the camera grid.
            const dim3 grid(blocks, a.cameras);
            if (a.sort_keys)
                project<Mode, false, true, Step, false, false, false, true><<<grid,128,0,stream>>>(a, step);
            else
                project<Mode, false, false, Step, false, false, false, true><<<grid,128,0,stream>>>(a, step);
            return;
        }
    }
    if (back) {
        if constexpr (!std::is_same_v<Step,NoStep>) {
            if (step.selective) {
                project<Mode,true,false,Step,false,true><<<blocks,128,0,stream>>>(a,step);
                return;
            }
        }
        project<Mode, true, false><<<blocks,128,0,stream>>>(a, step);
    } else if (a.sort_keys) {
        project<Mode, false, true><<<dim3(blocks, a.cameras),128,0,stream>>>(a, step);
    } else {
        project<Mode, false, false><<<dim3(blocks, a.cameras),128,0,stream>>>(a, step);
    }
}
template<class Step>
int dispatch(const lite_raster::ProjectionArgs *a, int mode, cudaStream_t stream, bool back, Step step) {
    if (!a->n) return cudaSuccess;
    switch (mode) {
        case 0: launch<0>(*a, stream, back, step); break;
        case Planes: launch<Planes>(*a, stream, back, step); break;
        case Normals: launch<Normals>(*a, stream, back, step); break;
        case Planes | Normals: launch<Planes | Normals>(*a, stream, back, step); break;
        case Legacy: launch<Legacy>(*a, stream, back, step); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

} // namespace

#include "dense_projection.cuh"

extern "C" int projection(const lite_raster::ProjectionArgs *a, int mode, cudaStream_t stream, bool back) {
    return dispatch(a, mode, stream, back, NoStep{});
}

extern "C" int projection_smg_window(const lite_raster::ProjectionArgs *a,
                                     const lite_raster::ProjectionWindow *window, cudaStream_t stream) {
    if (a->cameras < 1 || a->cameras > 4 || a->gv || !a->stats[0] || a->stats[1] || a->stats[2] || a->stats[3])
        return cudaErrorInvalidValue;
    if (!a->n) return cudaSuccess;
    auto plain = *a;
    plain.stats[0] = nullptr;
    launch<0>(plain, stream, true, NoStep{});
    if (auto error = cudaGetLastError()) return error;
    const int blocks = (a->n + 127) / 128;
    switch (a->cameras) {
        case 1: project_smg_window<1><<<blocks,128,0,stream>>>(*a,*window); break;
        case 2: project_smg_window<2><<<blocks,128,0,stream>>>(*a,*window); break;
        case 3: project_smg_window<3><<<blocks,128,0,stream>>>(*a,*window); break;
        case 4: project_smg_window<4><<<blocks,128,0,stream>>>(*a,*window); break;
    }
    return cudaGetLastError();
}

extern "C" int projection_adam(const lite_raster::ProjectionArgs *a, int mode, cudaStream_t stream, bool back,
                               const lite_raster::ProjectionStep *step) {
    return dispatch(a, mode, stream, back, *step);
}

extern "C" int projection_adam_density(const lite_raster::ProjectionArgs *a,
                                       const lite_raster::DensityProjectionStep *step, cudaStream_t stream) {
    if (!a->n) return cudaSuccess;
    using Density = lite_raster::DensityProjectionStep;
    const int blocks = (a->n + 127) / 128;
    if (a->cameras == 1) project<0,true,false,Density,true,true,true><<<blocks,128,0,stream>>>(*a,*step);
    else project<0,true,false,Density,true,true><<<blocks,128,0,stream>>>(*a,*step);
    return cudaGetLastError();
}

extern "C" int projection_pending(const lite_raster::ProjectionArgs *args,const lite_raster::ProjectionStep *step,
                                  const int *clusters,const int *count,int cluster,int64_t *ids,cudaStream_t stream) {
    constexpr int PendingProjectionThreads = lite_raster::PendingProjectionThreads;
    const int blocks = (args->n - 1) / PendingProjectionThreads + 1;
    if (args->cameras==1)
        project_pending_rows<true><<<blocks,PendingProjectionThreads,0,stream>>>(*args,*step,clusters,count,cluster,ids);
    else
        project_pending_rows<false><<<blocks,PendingProjectionThreads,0,stream>>>(*args,*step,clusters,count,cluster,ids);
    return cudaGetLastError();
}

extern "C" int projection_pending_scan(const lite_raster::ProjectionArgs* args, const lite_raster::ProjectionStep* step,
                                        const int* clusters, const int* count, int cluster, int64_t* ids,
                                        int* starts, int64_t* totals, cudaStream_t stream) {
    constexpr int PendingProjectionThreads = lite_raster::PendingProjectionThreads;
    const int blocks = (args->n - 1) / PendingProjectionThreads + 1;
    project_pending_rows<true, true><<<blocks, PendingProjectionThreads, 0, stream>>>(
        *args, *step, clusters, count, cluster, ids, starts, totals);
    return cudaGetLastError();
}

extern "C" int projection_pending_interleaved(const lite_raster::ProjectionArgs *args,const lite_raster::ProjectionStep *step,
                                              const int *clusters,const int *count,int cluster,int64_t *ids,cudaStream_t stream) {
    constexpr int threads=64;
    const int blocks=(args->n-1)/threads+1;
    project_pending_views<<<blocks*args->cameras,threads,0,stream>>>(*args,*step,clusters,count,cluster,ids);
    return cudaGetLastError();
}

extern "C" int projection_pending_counts(const int *rows,const int64_t *totals,int64_t *meta,
                                          bool two_stage,cudaStream_t stream) {
    projection_counts<<<1,1,0,stream>>>(rows,totals,meta,two_stage);
    return cudaGetLastError();
}
