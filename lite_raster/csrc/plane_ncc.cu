// Fast CUDA C++ half-pixel plane-warped NCC matching m_plane_ncc.py and m_lattice_plane.py.
// Zero-array two-pass streaming design: ZERO local-memory spills!
//   Pass 1: accumulate sum_a, sum_a2, sum_b, sum_b2, sum_ab in registers (5 floats!)
//           with early exit on alpha <= 0.999 or out-of-bounds.
//   Pass 2: runs ONLY when pixel passes variance & min_corr gates, re-reading L1-hot
//           neighbor (__ldg) & shared-memory ref (s_ref) to compute exact analytical grads.

#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

namespace {

__device__ __forceinline__ void bilinear_ldg(
    const float* __restrict__ img, int W, float x, float y,
    float& val, float& gx, float& gy
) {
    const int ix = __float2int_rd(x);
    const int iy = __float2int_rd(y);
    const float dx = x - float(ix);
    const float dy = y - float(iy);
    const int base = iy * W + ix;
    const float a = __ldg(img + base);
    const float b = __ldg(img + base + 1);
    const float c = __ldg(img + base + W);
    const float d = __ldg(img + base + W + 1);
    const float left = fmaf(c - a, dy, a);
    const float right = fmaf(d - b, dy, b);
    val = fmaf(right - left, dx, left);
    gx = right - left;
    gy = fmaf(d - b, dx, (c - a) * (1.f - dx));
}

__device__ __forceinline__ float bilinear_ldg_val(
    const float* __restrict__ img, int W, float x, float y
) {
    const int ix = __float2int_rd(x);
    const int iy = __float2int_rd(y);
    const float dx = x - float(ix);
    const float dy = y - float(iy);
    const int base = iy * W + ix;
    const float a = __ldg(img + base);
    const float b = __ldg(img + base + 1);
    const float c = __ldg(img + base + W);
    const float d = __ldg(img + base + W + 1);
    const float left = fmaf(c - a, dy, a);
    const float right = fmaf(d - b, dy, b);
    return fmaf(right - left, dx, left);
}

// Fast exact half-pixel sample from 20x20 shared memory tile for FULL_RES (tx in 0..15, ty in 0..15).
// oy_i, ox_i in [0..6] correspond to offset (oy_i - 3)*0.5.
__device__ __forceinline__ float ref_smem_sample(
    const float s_ref[20][20], int tx, int ty, int oy_i, int ox_i
) {
    // 0 -> avg(0,1), 1 -> 1, 2 -> avg(1,2), 3 -> 2, 4 -> avg(2,3), 5 -> 3, 6 -> avg(3,4)
    const int y0 = ty + ((oy_i + 1) >> 1);
    const int y1 = ty + ((oy_i + 2) >> 1);
    const int x0 = tx + ((ox_i + 1) >> 1);
    const int x1 = tx + ((ox_i + 2) >> 1);
    if (y0 == y1 && x0 == x1) return s_ref[y0][x0];
    if (y0 == y1) return 0.5f * (s_ref[y0][x0] + s_ref[y0][x1]);
    if (x0 == x1) return 0.5f * (s_ref[y0][x0] + s_ref[y1][x0]);
    return 0.25f * (s_ref[y0][x0] + s_ref[y0][x1] + s_ref[y1][x0] + s_ref[y1][x1]);
}

__device__ __forceinline__ void block_sum5(
    float v0, float v1, float v2, float v3, float v4, float* __restrict__ totals
) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v0 += __shfl_down_sync(0xffffffffu, v0, off);
        v1 += __shfl_down_sync(0xffffffffu, v1, off);
        v2 += __shfl_down_sync(0xffffffffu, v2, off);
        v3 += __shfl_down_sync(0xffffffffu, v3, off);
        v4 += __shfl_down_sync(0xffffffffu, v4, off);
    }
    __shared__ float smem[5][8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        smem[0][warp] = v0;
        smem[1][warp] = v1;
        smem[2][warp] = v2;
        smem[3][warp] = v3;
        smem[4][warp] = v4;
    }
    __syncthreads();
    if (warp == 0) {
        float s0 = lane < 8 ? smem[0][lane] : 0.f;
        float s1 = lane < 8 ? smem[1][lane] : 0.f;
        float s2 = lane < 8 ? smem[2][lane] : 0.f;
        float s3 = lane < 8 ? smem[3][lane] : 0.f;
        float s4 = lane < 8 ? smem[4][lane] : 0.f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            s0 += __shfl_down_sync(0xffffffffu, s0, off);
            s1 += __shfl_down_sync(0xffffffffu, s1, off);
            s2 += __shfl_down_sync(0xffffffffu, s2, off);
            s3 += __shfl_down_sync(0xffffffffu, s3, off);
            s4 += __shfl_down_sync(0xffffffffu, s4, off);
        }
        if (lane == 0) {
            if (s0 != 0.f) atomicAdd(totals + 0, s0);
            if (s1 != 0.f) atomicAdd(totals + 1, s1);
            if (s2 != 0.f) atomicAdd(totals + 2, s2);
            if (s3 != 0.f) atomicAdd(totals + 3, s3);
            if (s4 != 0.f) atomicAdd(totals + 4, s4);
        }
    }
}

template <bool FULL_RES, bool HAS_CONF, bool POSITIVE_ONLY>
__global__ void plane_ncc_fwd_kernel(
    const float* __restrict__ depth,
    const float* __restrict__ normal,
    const float* __restrict__ intrinsics,
    const float* __restrict__ matrix,
    const float* __restrict__ trans,
    const float* __restrict__ gray_all,
    const float* __restrict__ alpha_all,
    const int64_t* __restrict__ cam_ids,
    const bool* __restrict__ valid,
    const float* __restrict__ confidence,
    float* __restrict__ adjoint,
    float* __restrict__ totals,
    int W, int H, int IMG_W, int IMG_H,
    float variance_floor, float min_corr
) {
    const int view = blockIdx.z;
    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4;
    const int col = blockIdx.x * 16 + tx;
    const int row = blockIdx.y * 16 + ty;

    const int64_t src_cam = cam_ids[view];
    const int64_t dst_cam = cam_ids[1 - view];
    const int64_t img_area = int64_t(IMG_W) * IMG_H;
    const float* __restrict__ ref_img = gray_all + src_cam * img_area;
    const float* __restrict__ nbr_img = gray_all + dst_cam * img_area;
    const float* __restrict__ ref_alp = alpha_all + src_cam * img_area;
    const float* __restrict__ nbr_alp = alpha_all + dst_cam * img_area;

    __shared__ float s_ref[20][20];
    __shared__ float s_alp[20][20];
    if constexpr (FULL_RES) {
        const int x0 = blockIdx.x * 16 - 2;
        const int y0 = blockIdx.y * 16 - 2;
        for (int i = threadIdx.x; i < 400; i += 256) {
            const int sy = i / 20;
            const int sx = i - sy * 20;
            const int gx = x0 + sx;
            const int gy = y0 + sy;
            if (gx >= 0 && gx < IMG_W && gy >= 0 && gy < IMG_H) {
                const int idx = gy * IMG_W + gx;
                s_ref[sy][sx] = __ldg(ref_img + idx);
                s_alp[sy][sx] = __ldg(ref_alp + idx);
            } else {
                s_ref[sy][sx] = 0.f;
                s_alp[sy][sx] = 0.f;
            }
        }
        __syncthreads();
    }

    const int area = W * H;
    const int pix = (view * H + row) * W + col;
    const bool in_bounds = (col < W && row < H);

    float dg = 0.f, nxg = 0.f, nyg = 0.f, nzg = 0.f;
    float l_loss = 0.f, l_weight = 0.f, l_acc = 0.f, l_neg = 0.f, l_elig = 0.f;

    float px, py;
    if constexpr (FULL_RES) {
        px = float(col);
        py = float(row);
    } else {
        px = (float(col) + 0.5f) * (float(IMG_W) / float(W)) - 0.5f;
        py = (float(row) + 0.5f) * (float(IMG_H) / float(H)) - 0.5f;
    }

    bool center = in_bounds && (FULL_RES ? (col >= 2 && col < W - 2 && row >= 2 && row < H - 2)
                                         : (px >= 1.5f && px < float(IMG_W) - 2.5f && py >= 1.5f && py < float(IMG_H) - 2.5f));
    if (center) center = valid[pix];
    float rel = center ? 1.f : 0.f;
    if constexpr (HAS_CONF) {
        if (center) {
            rel = confidence[pix];
            center = (rel > 0.f);
        }
    }

    // Fast alpha_src check (zero per-thread arrays!)
    bool ref_ok = false;
    if (center) {
        ref_ok = true;
        if constexpr (FULL_RES) {
            #pragma unroll
            for (int dy = 0; dy <= 4 && ref_ok; ++dy) {
                #pragma unroll
                for (int dx = 0; dx <= 4; ++dx) {
                    if (s_alp[ty + dy][tx + dx] <= 0.999f) { ref_ok = false; break; }
                }
            }
        } else {
            const int ix0 = __float2int_rd(px - 1.5f);
            const int iy0 = __float2int_rd(py - 1.5f);
            #pragma unroll
            for (int r = 0; r < 5 && ref_ok; ++r) {
                const int rb = (iy0 + r) * IMG_W + ix0;
                #pragma unroll
                for (int c = 0; c < 5; ++c) {
                    if (__ldg(ref_alp + rb + c) <= 0.999f) { ref_ok = false; break; }
                }
            }
        }
    }

    if (center && ref_ok) {
        const float z = depth[pix];
        const int n_base = (view * 3) * area + (row * W + col);
        const float nx = normal[n_base];
        const float ny = normal[n_base + area];
        const float nz = normal[n_base + 2 * area];
        const float* K = intrinsics + view * 9;
        const float inv_fx = 1.f / K[0];
        const float inv_fy = 1.f / K[4];
        const float rayx = (px - K[2]) * inv_fx;
        const float rayy = (py - K[5]) * inv_fy;
        const float dot = nx * rayx + ny * rayy + nz;
        if (fabsf(dot) > 1.e-5f && isfinite(dot) && z > 1.e-4f && isfinite(z)) {
            const float inv_dot = 1.f / dot;
            const float sx = nx * inv_fx * inv_dot;
            const float sy = ny * inv_fy * inv_dot;
            const float* P = matrix + view * 9;
            const float p00 = P[0], p01 = P[1], p02 = P[2];
            const float p10 = P[3], p11 = P[4], p12 = P[5];
            const float p20 = P[6], p21 = P[7], p22 = P[8];
            const float* T = trans + view * 3;
            const float tx_ = T[0], ty_ = T[1], tz_ = T[2];

            const float ax0 = p00 * px + p01 * py + p02;
            const float ay0 = p10 * px + p11 * py + p12;
            const float az0 = p20 * px + p21 * py + p22;
            const float hax = 0.5f * p00, hay = 0.5f * p10, haz = 0.5f * p20;
            const float vax = 0.5f * p01, vay = 0.5f * p11, vaz = 0.5f * p21;
            const float hsx = 0.5f * sx, hsy = 0.5f * sy;
            const float w_lim = float(IMG_W - 1);
            const float h_lim = float(IMG_H - 1);

            // Pass 1: streaming moments (zero arrays!)
            float sum_a = 0.f, sum_a2 = 0.f, sum_b = 0.f, sum_b2 = 0.f, sum_ab = 0.f;
            bool ok = true;

            // Quick 4-corner bounding check first to reject out-of-frame / occluded patches fast!
            #pragma unroll
            for (int cy = -3; cy <= 3 && ok; cy += 6) {
                #pragma unroll
                for (int cx = -3; cx <= 3; cx += 6) {
                    const float ax = ax0 + float(cx) * hax + float(cy) * vax;
                    const float ay = ay0 + float(cx) * hay + float(cy) * vay;
                    const float az = az0 + float(cx) * haz + float(cy) * vaz;
                    const float tan_ = 1.f + float(cx) * hsx + float(cy) * hsy;
                    const float qz = z * az + tz_ * tan_;
                    if (tan_ <= 1.e-4f || qz <= 1.e-4f * tan_) { ok = false; break; }
                    const float rz = 1.f / qz;
                    const float qx = (z * ax + tx_ * tan_) * rz;
                    const float qy = (z * ay + ty_ * tan_) * rz;
                    if (qx < 0.f || qx >= w_lim || qy < 0.f || qy >= h_lim) { ok = false; break; }
                    if (bilinear_ldg_val(nbr_alp, IMG_W, qx, qy) <= 0.999f) { ok = false; break; }
                }
            }

            // Full 7x7 Pass 1
            for (int oy = -3; oy <= 3 && ok; ++oy) {
                const float fo_y = float(oy);
                const float a_row_x = ax0 + fo_y * vax;
                const float a_row_y = ay0 + fo_y * vay;
                const float a_row_z = az0 + fo_y * vaz;
                const float t_row = 1.f + fo_y * hsy;
                #pragma unroll
                for (int ox = -3; ox <= 3; ++ox) {
                    const float fo_x = float(ox);
                    const float ax = a_row_x + fo_x * hax;
                    const float ay = a_row_y + fo_x * hay;
                    const float az = a_row_z + fo_x * haz;
                    const float tan_ = t_row + fo_x * hsx;
                    const float qz = z * az + tz_ * tan_;
                    if (tan_ <= 1.e-4f || qz <= 1.e-4f * tan_) { ok = false; break; }
                    const float rz = 1.f / qz;
                    const float qx = (z * ax + tx_ * tan_) * rz;
                    const float qy = (z * ay + ty_ * tan_) * rz;
                    if (qx < 0.f || qx >= w_lim || qy < 0.f || qy >= h_lim) { ok = false; break; }
                    if (bilinear_ldg_val(nbr_alp, IMG_W, qx, qy) <= 0.999f) { ok = false; break; }
                    float av;
                    if constexpr (FULL_RES) {
                        av = ref_smem_sample(s_ref, tx, ty, oy + 3, ox + 3);
                    } else {
                        av = bilinear_ldg_val(ref_img, IMG_W, px + 0.5f * fo_x, py + 0.5f * fo_y);
                    }
                    const float bv = bilinear_ldg_val(nbr_img, IMG_W, qx, qy);
                    sum_a += av;
                    sum_a2 = fmaf(av, av, sum_a2);
                    sum_b += bv;
                    sum_b2 = fmaf(bv, bv, sum_b2);
                    sum_ab = fmaf(av, bv, sum_ab);
                }
            }

            if (ok) {
                constexpr float inv49 = 1.f / 49.f;
                const float mean_a = sum_a * inv49;
                const float mean_b = sum_b * inv49;
                const float va = fmaxf(sum_a2 - sum_a * mean_a, 0.f);
                const float vb = fmaxf(sum_b2 - sum_b * mean_b, 0.f);
                const float cross = sum_ab - sum_a * mean_b;
                if (va > variance_floor && vb > variance_floor) {
                    l_elig = 1.f;
                    const float inv_dev = rsqrtf(va * vb + 1.e-8f);
                    const float corr = cross * inv_dev;
                    if (corr < 0.f) l_neg = 1.f;
                    const float metric = POSITIVE_ONLY ? corr : fabsf(corr);
                    if (metric > min_corr) {
                        l_acc = 1.f;
                        l_weight = rel;
                        const float bc = fminf(fmaxf(corr, -1.f), 1.f);
                        l_loss = (1.f - bc * bc) * rel;
                        if (fabsf(corr) <= 1.f) {
                            const float mult = -2.f * corr * rel * inv_dev;
                            const float cv_scale = cross * va * inv_dev * inv_dev;
                            float s_x = 0.f, s_y = 0.f;
                            // Pass 2: L1-hot exact analytical gradients (zero arrays!)
                            for (int oy = -3; oy <= 3; ++oy) {
                                const float fo_y = float(oy);
                                const float off_y = 0.5f * fo_y;
                                const float a_row_x = ax0 + fo_y * vax;
                                const float a_row_y = ay0 + fo_y * vay;
                                const float a_row_z = az0 + fo_y * vaz;
                                const float t_row = 1.f + fo_y * hsy;
                                #pragma unroll
                                for (int ox = -3; ox <= 3; ++ox) {
                                    const float fo_x = float(ox);
                                    const float off_x = 0.5f * fo_x;
                                    const float ax = a_row_x + fo_x * hax;
                                    const float ay = a_row_y + fo_x * hay;
                                    const float az = a_row_z + fo_x * haz;
                                    const float tan_ = t_row + fo_x * hsx;
                                    const float rz = 1.f / (z * az + tz_ * tan_);
                                    const float qx = (z * ax + tx_ * tan_) * rz;
                                    const float qy = (z * ay + ty_ * tan_) * rz;
                                    float av;
                                    if constexpr (FULL_RES) {
                                        av = ref_smem_sample(s_ref, tx, ty, oy + 3, ox + 3);
                                    } else {
                                        av = bilinear_ldg_val(ref_img, IMG_W, px + off_x, py + off_y);
                                    }
                                    float bv, dbx, dby;
                                    bilinear_ldg(nbr_img, IMG_W, qx, qy, bv, dbx, dby);
                                    const float ca = av - mean_a;
                                    const float cb = bv - mean_b;
                                    const float dl = mult * (ca - cv_scale * cb);
                                    const float xg = dl * dbx * rz;
                                    const float yg = dl * dby * rz;
                                    dg = fmaf(xg, ax - qx * az, fmaf(yg, ay - qy * az, dg));
                                    const float tg = fmaf(xg, tx_ - qx * tz_, yg * (ty_ - qy * tz_));
                                    s_x = fmaf(tg, off_x, s_x);
                                    s_y = fmaf(tg, off_y, s_y);
                                }
                            }
                            const float sdot = s_x * sx + s_y * sy;
                            nxg = (s_x * inv_fx - sdot * rayx) * inv_dot;
                            nyg = (s_y * inv_fy - sdot * rayy) * inv_dot;
                            nzg = -sdot * inv_dot;
                        }
                    }
                }
            }
        }
    }

    if (in_bounds) {
        const int cap = 2 * area;
        adjoint[pix] = dg;
        adjoint[cap + pix] = nxg;
        adjoint[2 * cap + pix] = nyg;
        adjoint[3 * cap + pix] = nzg;
    }
    block_sum5(l_loss, l_weight, l_acc, l_neg, l_elig, totals);
}

__global__ void summarize_kernel(const float* __restrict__ totals, float* __restrict__ out, float true_samples, int by_weight) {
    const float loss = totals[0];
    const float weight = totals[1];
    const float count = totals[2];
    const float neg = totals[3];
    const float elig = fmaxf(totals[4], 1.f);
    const float denom = fmaxf(by_weight ? weight : count, 1.f);
    out[0] = loss / denom;
    out[1] = count / true_samples;
    out[2] = neg / elig;
    out[3] = denom;
}

__global__ void plane_ncc_bwd_kernel(
    const float* __restrict__ adjoint,
    const float* __restrict__ denom,
    const float* __restrict__ upstream,
    float* __restrict__ depth_grad,
    float* __restrict__ normal_grad,
    int area
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = 2 * area;
    if (i >= total) return;
    const float scale = (*upstream) / (*denom);
    depth_grad[i] = adjoint[i] * scale;
    const int view = i / area;
    const int pix = i - view * area;
    const int nb = view * 3 * area + pix;
    normal_grad[nb] = adjoint[total + i] * scale;
    normal_grad[nb + area] = adjoint[2 * total + i] * scale;
    normal_grad[nb + 2 * area] = adjoint[3 * total + i] * scale;
}

} // namespace

extern "C" int fast_plane_ncc_fwd(
    const void* depth, const void* normal, const void* intrinsics,
    const void* matrix, const void* trans,
    const void* gray_all, const void* alpha_all, const void* cam_ids,
    const void* valid, const void* confidence,
    void* adjoint, void* totals, void* scalars,
    int W, int H, int IMG_W, int IMG_H,
    float variance_floor, float min_corr,
    int full_res, int has_conf, int positive_only, int by_weight,
    cudaStream_t stream
) {
    auto err = cudaMemsetAsync(totals, 0, 5 * sizeof(float), stream);
    if (err != cudaSuccess) return err;
    dim3 block(256);
    dim3 grid((W + 15) / 16, (H + 15) / 16, 2);
    #define LAUNCH(F, C, P) \
        plane_ncc_fwd_kernel<F, C, P><<<grid, block, 0, stream>>>( \
            (const float*)depth, (const float*)normal, (const float*)intrinsics, \
            (const float*)matrix, (const float*)trans, \
            (const float*)gray_all, (const float*)alpha_all, (const int64_t*)cam_ids, \
            (const bool*)valid, (const float*)confidence, \
            (float*)adjoint, (float*)totals, W, H, IMG_W, IMG_H, variance_floor, min_corr)
    if (full_res) {
        if (has_conf) LAUNCH(true, true, true);
        else LAUNCH(true, false, true);
    } else {
        if (has_conf) LAUNCH(false, true, true);
        else LAUNCH(false, false, true);
    }
    #undef LAUNCH
    summarize_kernel<<<1, 1, 0, stream>>>((const float*)totals, (float*)scalars, float(2 * W * H), by_weight);
    return cudaGetLastError();
}

extern "C" int fast_plane_ncc_bwd(
    const void* adjoint, const void* denom, const void* upstream,
    void* depth_grad, void* normal_grad, int W, int H, cudaStream_t stream
) {
    const int total = 2 * W * H;
    plane_ncc_bwd_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        (const float*)adjoint, (const float*)denom, (const float*)upstream,
        (float*)depth_grad, (float*)normal_grad, W * H
    );
    return cudaGetLastError();
}

// ============================================================================
// Rotating-offset STRIDE=2 kernel (100% active threads, 4x fewer blocks!).
// CUDA-graph safe: reads phase (ox_off, oy_off) from GPU int64 step_ptr.
// Phase cycles through (0,0), (1,0), (0,1), (1,1) every 4 steps.
// ============================================================================
namespace {

__device__ __forceinline__ float ref_smem_sample_36(
    const float s_ref[36][36], int tx_s, int ty_s, int oy_i, int ox_i
) {
    const int y0 = ty_s + ((oy_i + 1) >> 1);
    const int y1 = ty_s + ((oy_i + 2) >> 1);
    const int x0 = tx_s + ((ox_i + 1) >> 1);
    const int x1 = tx_s + ((ox_i + 2) >> 1);
    if (y0 == y1 && x0 == x1) return s_ref[y0][x0];
    if (y0 == y1) return 0.5f * (s_ref[y0][x0] + s_ref[y0][x1]);
    if (x0 == x1) return 0.5f * (s_ref[y0][x0] + s_ref[y1][x0]);
    return 0.25f * (s_ref[y0][x0] + s_ref[y0][x1] + s_ref[y1][x0] + s_ref[y1][x1]);
}

template <bool FULL_RES, bool HAS_CONF, bool POSITIVE_ONLY>
__global__ void plane_ncc_fwd_stride2_kernel(
    const float* __restrict__ depth,
    const float* __restrict__ normal,
    const float* __restrict__ intrinsics,
    const float* __restrict__ matrix,
    const float* __restrict__ trans,
    const float* __restrict__ gray_all,
    const float* __restrict__ alpha_all,
    const int64_t* __restrict__ cam_ids,
    const bool* __restrict__ valid,
    const float* __restrict__ confidence,
    const int64_t* __restrict__ step_ptr,
    float* __restrict__ adjoint,
    float* __restrict__ totals,
    int W, int H, int IMG_W, int IMG_H, int w_s, int h_s,
    float variance_floor, float min_corr
) {
    const int phase = int(step_ptr[0] & 3);
    const int ox_off = phase & 1;
    const int oy_off = (phase >> 1) & 1;

    const int view = blockIdx.z;
    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4;
    const int s_col = blockIdx.x * 16 + tx;
    const int s_row = blockIdx.y * 16 + ty;
    const int col = s_col * 2 + ox_off;
    const int row = s_row * 2 + oy_off;

    const int64_t src_cam = cam_ids[view];
    const int64_t dst_cam = cam_ids[1 - view];
    const int64_t img_area = int64_t(IMG_W) * IMG_H;
    const float* __restrict__ ref_img = gray_all + src_cam * img_area;
    const float* __restrict__ nbr_img = gray_all + dst_cam * img_area;
    const float* __restrict__ ref_alp = alpha_all + src_cam * img_area;
    const float* __restrict__ nbr_alp = alpha_all + dst_cam * img_area;

    __shared__ float s_ref[36][36];
    __shared__ float s_alp[36][36];
    if constexpr (FULL_RES) {
        const int x0 = blockIdx.x * 32 + ox_off - 2;
        const int y0 = blockIdx.y * 32 + oy_off - 2;
        for (int i = threadIdx.x; i < 1296; i += 256) {
            const int sy = i / 36;
            const int sx = i - sy * 36;
            const int gx = x0 + sx;
            const int gy = y0 + sy;
            if (gx >= 0 && gx < IMG_W && gy >= 0 && gy < IMG_H) {
                const int idx = gy * IMG_W + gx;
                s_ref[sy][sx] = __ldg(ref_img + idx);
                s_alp[sy][sx] = __ldg(ref_alp + idx);
            } else {
                s_ref[sy][sx] = 0.f;
                s_alp[sy][sx] = 0.f;
            }
        }
        __syncthreads();
    }

    const int area = W * H;
    const int pix = (view * H + row) * W + col;
    const bool in_bounds = (col < W && row < H);

    float dg = 0.f, nxg = 0.f, nyg = 0.f, nzg = 0.f;
    float l_loss = 0.f, l_weight = 0.f, l_acc = 0.f, l_neg = 0.f, l_elig = 0.f;

    float px, py;
    if constexpr (FULL_RES) {
        px = float(col);
        py = float(row);
    } else {
        px = (float(col) + 0.5f) * (float(IMG_W) / float(W)) - 0.5f;
        py = (float(row) + 0.5f) * (float(IMG_H) / float(H)) - 0.5f;
    }

    bool center = in_bounds && (FULL_RES ? (col >= 2 && col < W - 2 && row >= 2 && row < H - 2)
                                         : (px >= 1.5f && px < float(IMG_W) - 2.5f && py >= 1.5f && py < float(IMG_H) - 2.5f));
    if (center) center = valid[pix];
    float rel = center ? 1.f : 0.f;
    if constexpr (HAS_CONF) {
        if (center) {
            rel = confidence[pix];
            center = (rel > 0.f);
        }
    }

    bool ref_ok = false;
    if (center) {
        ref_ok = true;
        if constexpr (FULL_RES) {
            const int ty_s = ty * 2;
            const int tx_s = tx * 2;
            #pragma unroll
            for (int dy = 0; dy <= 4 && ref_ok; ++dy) {
                #pragma unroll
                for (int dx = 0; dx <= 4; ++dx) {
                    if (s_alp[ty_s + dy][tx_s + dx] <= 0.999f) { ref_ok = false; break; }
                }
            }
        } else {
            const int ix0 = __float2int_rd(px - 1.5f);
            const int iy0 = __float2int_rd(py - 1.5f);
            #pragma unroll
            for (int r = 0; r < 5 && ref_ok; ++r) {
                const int rb = (iy0 + r) * IMG_W + ix0;
                #pragma unroll
                for (int c = 0; c < 5; ++c) {
                    if (__ldg(ref_alp + rb + c) <= 0.999f) { ref_ok = false; break; }
                }
            }
        }
    }

    if (center && ref_ok) {
        const float z = depth[pix];
        const int n_base = (view * 3) * area + (row * W + col);
        const float nx = normal[n_base];
        const float ny = normal[n_base + area];
        const float nz = normal[n_base + 2 * area];
        const float* K = intrinsics + view * 9;
        const float inv_fx = 1.f / K[0];
        const float inv_fy = 1.f / K[4];
        const float rayx = (px - K[2]) * inv_fx;
        const float rayy = (py - K[5]) * inv_fy;
        const float dot = nx * rayx + ny * rayy + nz;
        if (fabsf(dot) > 1.e-5f && isfinite(dot) && z > 1.e-4f && isfinite(z)) {
            const float inv_dot = 1.f / dot;
            const float sx = nx * inv_fx * inv_dot;
            const float sy = ny * inv_fy * inv_dot;
            const float* P = matrix + view * 9;
            const float p00 = P[0], p01 = P[1], p02 = P[2];
            const float p10 = P[3], p11 = P[4], p12 = P[5];
            const float p20 = P[6], p21 = P[7], p22 = P[8];
            const float* T = trans + view * 3;
            const float tx_ = T[0], ty_ = T[1], tz_ = T[2];

            const float ax0 = p00 * px + p01 * py + p02;
            const float ay0 = p10 * px + p11 * py + p12;
            const float az0 = p20 * px + p21 * py + p22;
            const float hax = 0.5f * p00, hay = 0.5f * p10, haz = 0.5f * p20;
            const float vax = 0.5f * p01, vay = 0.5f * p11, vaz = 0.5f * p21;
            const float hsx = 0.5f * sx, hsy = 0.5f * sy;
            const float w_lim = float(IMG_W - 1);
            const float h_lim = float(IMG_H - 1);

            float sum_a = 0.f, sum_a2 = 0.f, sum_b = 0.f, sum_b2 = 0.f, sum_ab = 0.f;
            bool ok = true;

            #pragma unroll
            for (int cy = -3; cy <= 3 && ok; cy += 6) {
                #pragma unroll
                for (int cx = -3; cx <= 3; cx += 6) {
                    const float ax = ax0 + float(cx) * hax + float(cy) * vax;
                    const float ay = ay0 + float(cx) * hay + float(cy) * vay;
                    const float az = az0 + float(cx) * haz + float(cy) * vaz;
                    const float tan_ = 1.f + float(cx) * hsx + float(cy) * hsy;
                    const float qz = z * az + tz_ * tan_;
                    if (tan_ <= 1.e-4f || qz <= 1.e-4f * tan_) { ok = false; break; }
                    const float rz = 1.f / qz;
                    const float qx = (z * ax + tx_ * tan_) * rz;
                    const float qy = (z * ay + ty_ * tan_) * rz;
                    if (qx < 0.f || qx >= w_lim || qy < 0.f || qy >= h_lim) { ok = false; break; }
                    if (bilinear_ldg_val(nbr_alp, IMG_W, qx, qy) <= 0.999f) { ok = false; break; }
                }
            }

            const int tx_s = tx * 2;
            const int ty_s = ty * 2;
            for (int oy = -3; oy <= 3 && ok; ++oy) {
                const float fo_y = float(oy);
                const float a_row_x = ax0 + fo_y * vax;
                const float a_row_y = ay0 + fo_y * vay;
                const float a_row_z = az0 + fo_y * vaz;
                const float t_row = 1.f + fo_y * hsy;
                #pragma unroll
                for (int ox = -3; ox <= 3; ++ox) {
                    const float fo_x = float(ox);
                    const float ax = a_row_x + fo_x * hax;
                    const float ay = a_row_y + fo_x * hay;
                    const float az = a_row_z + fo_x * haz;
                    const float tan_ = t_row + fo_x * hsx;
                    const float qz = z * az + tz_ * tan_;
                    if (tan_ <= 1.e-4f || qz <= 1.e-4f * tan_) { ok = false; break; }
                    const float rz = 1.f / qz;
                    const float qx = (z * ax + tx_ * tan_) * rz;
                    const float qy = (z * ay + ty_ * tan_) * rz;
                    if (qx < 0.f || qx >= w_lim || qy < 0.f || qy >= h_lim) { ok = false; break; }
                    if (bilinear_ldg_val(nbr_alp, IMG_W, qx, qy) <= 0.999f) { ok = false; break; }
                    float av;
                    if constexpr (FULL_RES) {
                        av = ref_smem_sample_36(s_ref, tx_s, ty_s, oy + 3, ox + 3);
                    } else {
                        av = bilinear_ldg_val(ref_img, IMG_W, px + 0.5f * fo_x, py + 0.5f * fo_y);
                    }
                    const float bv = bilinear_ldg_val(nbr_img, IMG_W, qx, qy);
                    sum_a += av;
                    sum_a2 = fmaf(av, av, sum_a2);
                    sum_b += bv;
                    sum_b2 = fmaf(bv, bv, sum_b2);
                    sum_ab = fmaf(av, bv, sum_ab);
                }
            }

            if (ok) {
                constexpr float inv49 = 1.f / 49.f;
                const float mean_a = sum_a * inv49;
                const float mean_b = sum_b * inv49;
                const float va = fmaxf(sum_a2 - sum_a * mean_a, 0.f);
                const float vb = fmaxf(sum_b2 - sum_b * mean_b, 0.f);
                const float cross = sum_ab - sum_a * mean_b;
                if (va > variance_floor && vb > variance_floor) {
                    l_elig = 1.f;
                    const float inv_dev = rsqrtf(va * vb + 1.e-8f);
                    const float corr = cross * inv_dev;
                    if (corr < 0.f) l_neg = 1.f;
                    const float metric = POSITIVE_ONLY ? corr : fabsf(corr);
                    if (metric > min_corr) {
                        l_acc = 1.f;
                        l_weight = rel;
                        const float bc = fminf(fmaxf(corr, -1.f), 1.f);
                        l_loss = (1.f - bc * bc) * rel;
                        if (fabsf(corr) <= 1.f) {
                            const float mult = -2.f * corr * rel * inv_dev;
                            const float cv_scale = cross * va * inv_dev * inv_dev;
                            float s_x = 0.f, s_y = 0.f;
                            for (int oy = -3; oy <= 3; ++oy) {
                                const float fo_y = float(oy);
                                const float off_y = 0.5f * fo_y;
                                const float a_row_x = ax0 + fo_y * vax;
                                const float a_row_y = ay0 + fo_y * vay;
                                const float a_row_z = az0 + fo_y * vaz;
                                const float t_row = 1.f + fo_y * hsy;
                                #pragma unroll
                                for (int ox = -3; ox <= 3; ++ox) {
                                    const float fo_x = float(ox);
                                    const float off_x = 0.5f * fo_x;
                                    const float ax = a_row_x + fo_x * hax;
                                    const float ay = a_row_y + fo_x * hay;
                                    const float az = a_row_z + fo_x * haz;
                                    const float tan_ = t_row + fo_x * hsx;
                                    const float rz = 1.f / (z * az + tz_ * tan_);
                                    const float qx = (z * ax + tx_ * tan_) * rz;
                                    const float qy = (z * ay + ty_ * tan_) * rz;
                                    float av;
                                    if constexpr (FULL_RES) {
                                        av = ref_smem_sample_36(s_ref, tx_s, ty_s, oy + 3, ox + 3);
                                    } else {
                                        av = bilinear_ldg_val(ref_img, IMG_W, px + off_x, py + off_y);
                                    }
                                    float bv, dbx, dby;
                                    bilinear_ldg(nbr_img, IMG_W, qx, qy, bv, dbx, dby);
                                    const float ca = av - mean_a;
                                    const float cb = bv - mean_b;
                                    const float dl = mult * (ca - cv_scale * cb);
                                    const float xg = dl * dbx * rz;
                                    const float yg = dl * dby * rz;
                                    dg = fmaf(xg, ax - qx * az, fmaf(yg, ay - qy * az, dg));
                                    const float tg = fmaf(xg, tx_ - qx * tz_, yg * (ty_ - qy * tz_));
                                    s_x = fmaf(tg, off_x, s_x);
                                    s_y = fmaf(tg, off_y, s_y);
                                }
                            }
                            const float sdot = s_x * sx + s_y * sy;
                            nxg = (s_x * inv_fx - sdot * rayx) * inv_dot;
                            nyg = (s_y * inv_fy - sdot * rayy) * inv_dot;
                            nzg = -sdot * inv_dot;
                        }
                    }
                }
            }
        }
    }

    if (s_col < w_s && s_row < h_s) {
        const int s_area = w_s * h_s;
        const int s_cap = 2 * s_area;
        const int s_pix = (view * h_s + s_row) * w_s + s_col;
        adjoint[s_pix] = dg;
        adjoint[s_cap + s_pix] = nxg;
        adjoint[2 * s_cap + s_pix] = nyg;
        adjoint[3 * s_cap + s_pix] = nzg;
    }
    block_sum5(l_loss, l_weight, l_acc, l_neg, l_elig, totals);
}

__global__ void summarize_stride2_kernel(
    const float* __restrict__ totals, const int64_t* __restrict__ step_ptr,
    float* __restrict__ out, int W, int H, int by_weight
) {
    const int phase = int(step_ptr[0] & 3);
    const int ox_off = phase & 1;
    const int oy_off = (phase >> 1) & 1;
    const int nw = (W - ox_off + 1) >> 1;
    const int nh = (H - oy_off + 1) >> 1;
    const float true_samples = fmaxf(float(2 * nw * nh), 1.f);
    const float loss = totals[0];
    const float weight = totals[1];
    const float count = totals[2];
    const float neg = totals[3];
    const float elig = fmaxf(totals[4], 1.f);
    const float denom = fmaxf(by_weight ? weight : count, 1.f);
    out[0] = loss / denom;
    out[1] = count / true_samples;
    out[2] = neg / elig;
    out[3] = denom;
}

__global__ void plane_ncc_bwd_stride2_kernel(
    const float* __restrict__ adjoint,
    const float* __restrict__ denom,
    const float* __restrict__ upstream,
    const int64_t* __restrict__ step_ptr,
    float* __restrict__ depth_grad,
    float* __restrict__ normal_grad,
    int W, int H, int w_s, int h_s
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int s_area = w_s * h_s;
    const int s_cap = 2 * s_area;
    if (i >= s_cap) return;
    const int phase = int(step_ptr[0] & 3);
    const int ox_off = phase & 1;
    const int oy_off = (phase >> 1) & 1;
    const int view = i / s_area;
    const int rem = i - view * s_area;
    const int s_row = rem / w_s;
    const int s_col = rem - s_row * w_s;
    const int col = s_col * 2 + ox_off;
    const int row = s_row * 2 + oy_off;
    if (col >= W || row >= H) return;
    const float scale = (*upstream) / (*denom);
    const int area = W * H;
    const int pix = (view * H + row) * W + col;
    depth_grad[pix] = adjoint[i] * scale;
    const int nb = view * 3 * area + (row * W + col);
    normal_grad[nb] = adjoint[s_cap + i] * scale;
    normal_grad[nb + area] = adjoint[2 * s_cap + i] * scale;
    normal_grad[nb + 2 * area] = adjoint[3 * s_cap + i] * scale;
}

} // namespace

extern "C" int fast_plane_ncc_fwd_stride2(
    const void* depth, const void* normal, const void* intrinsics,
    const void* matrix, const void* trans,
    const void* gray_all, const void* alpha_all, const void* cam_ids,
    const void* valid, const void* confidence, const void* step_ptr,
    void* adjoint, void* totals, void* scalars,
    int W, int H, int IMG_W, int IMG_H,
    float variance_floor, float min_corr,
    int full_res, int has_conf, int positive_only, int by_weight,
    cudaStream_t stream
) {
    auto err = cudaMemsetAsync(totals, 0, 5 * sizeof(float), stream);
    if (err != cudaSuccess) return err;
    const int w_s = (W + 1) >> 1;
    const int h_s = (H + 1) >> 1;
    dim3 block(256);
    dim3 grid((w_s + 15) / 16, (h_s + 15) / 16, 2);
    #define LAUNCH_S2(F, C, P) \
        plane_ncc_fwd_stride2_kernel<F, C, P><<<grid, block, 0, stream>>>( \
            (const float*)depth, (const float*)normal, (const float*)intrinsics, \
            (const float*)matrix, (const float*)trans, \
            (const float*)gray_all, (const float*)alpha_all, (const int64_t*)cam_ids, \
            (const bool*)valid, (const float*)confidence, (const int64_t*)step_ptr, \
            (float*)adjoint, (float*)totals, W, H, IMG_W, IMG_H, w_s, h_s, variance_floor, min_corr)
    if (full_res) {
        if (has_conf) LAUNCH_S2(true, true, true);
        else LAUNCH_S2(true, false, true);
    } else {
        if (has_conf) LAUNCH_S2(false, true, true);
        else LAUNCH_S2(false, false, true);
    }
    #undef LAUNCH_S2
    summarize_stride2_kernel<<<1, 1, 0, stream>>>(
        (const float*)totals, (const int64_t*)step_ptr, (float*)scalars, W, H, by_weight
    );
    return cudaGetLastError();
}

extern "C" int fast_plane_ncc_bwd_stride2(
    const void* adjoint, const void* denom, const void* upstream, const void* step_ptr,
    void* depth_grad, void* normal_grad, int W, int H, cudaStream_t stream
) {
    const int area = W * H;
    auto err = cudaMemsetAsync(depth_grad, 0, size_t(2 * area) * sizeof(float), stream);
    if (err != cudaSuccess) return err;
    err = cudaMemsetAsync(normal_grad, 0, size_t(6 * area) * sizeof(float), stream);
    if (err != cudaSuccess) return err;
    const int w_s = (W + 1) >> 1;
    const int h_s = (H + 1) >> 1;
    const int total = 2 * w_s * h_s;
    plane_ncc_bwd_stride2_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        (const float*)adjoint, (const float*)denom, (const float*)upstream, (const int64_t*)step_ptr,
        (float*)depth_grad, (float*)normal_grad, W, H, w_s, h_s
    );
    return cudaGetLastError();
}
