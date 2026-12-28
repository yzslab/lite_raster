#pragma once
// Fast 4x4 inline tile mask + 128-thread block-cooperative large-splat tile emitter.
// Shares exact quadratic ellipse-tile intersection math with tile_intersections.cuh
// and works for RGB, RaDe, Depth, Second-Moment, and Sort-Perturbation projections.

#include <cuda_runtime.h>
#include <cstdint>

namespace lite_raster {

struct LargeSplatTask {
    float2 mean2d;
    float A, B, C, t;
    uint32_t cam_tile_base;
    uint32_t local_row;
    uint32_t q_depth;
    uint16_t rx0, rx1, ry0, ry1;
};

// Exact minimum of Q(dx, dy) = A*dx^2 + 2*B*dx*dy + C*dy^2 over axis-aligned rectangle [x0, x1] x [y0, y1]
// relative to mean2d. Returns true iff min Q <= t.
__device__ __forceinline__ bool tile_box_hits_ellipse(float2 mu, float A, float B, float C, float invA, float invC, float t,
                                                      float bx0, float bx1, float by0, float by1) {
    const float dx0 = bx0 - mu.x, dx1 = bx1 - mu.x;
    const float dy0 = by0 - mu.y, dy1 = by1 - mu.y;
    if (dx0 <= 0.f && dx1 >= 0.f && dy0 <= 0.f && dy1 >= 0.f) return true;

    const float x_bot = fminf(dx1, fmaxf(dx0, -B * dy0 * invA));
    if (fmaf(x_bot, fmaf(A, x_bot, 2.f * B * dy0), C * dy0 * dy0) <= t) return true;

    const float x_top = fminf(dx1, fmaxf(dx0, -B * dy1 * invA));
    if (fmaf(x_top, fmaf(A, x_top, 2.f * B * dy1), C * dy1 * dy1) <= t) return true;

    const float y_lft = fminf(dy1, fmaxf(dy0, -B * dx0 * invC));
    if (fmaf(y_lft, fmaf(C, y_lft, 2.f * B * dx0), A * dx0 * dx0) <= t) return true;

    const float y_rgt = fminf(dy1, fmaxf(dy0, -B * dx1 * invC));
    return fmaf(y_rgt, fmaf(C, y_rgt, 2.f * B * dx1), A * dx1 * dx1) <= t;
}

struct SmallTileMaskResult {
    int rx0, ry0;
    uint16_t mask;
    int count;
    bool is_large;
    int rx1, ry1;
    float t;
};

__device__ __forceinline__ SmallTileMaskResult compute_inline_tile_mask(
    float2 mean2d, float A, float B, float C, float opacity,
    int tile_w, int tile_h, int tw, int th, float compact_box_mult) {
    SmallTileMaskResult r{};
    const float disc = B * B - A * C;
    if (!(A > 0.f && C > 0.f && disc < 0.f)) return r;
    const float alpha_scale = (compact_box_mult < 1.0f) ? 256.0f : 255.0f;
    const float t = compact_box_mult * 2.0f * __logf(opacity * alpha_scale);
    if (!(t > 0.f)) return r;
    r.t = t;

    // Exact tight ellipse axis-aligned bounding box half-extents:
    // max |dx| = sqrt(t * C / (-disc)), max |dy| = sqrt(t * A / (-disc))
    const float inv_neg_disc = __fdividef(t, -disc);
    const float ext_x = sqrtf(fmaxf(0.f, C * inv_neg_disc));
    const float ext_y = sqrtf(fmaxf(0.f, A * inv_neg_disc));

    const int rx0 = max(0, min(tw, __float2int_rd((mean2d.x - ext_x) / float(tile_w))));
    const int rx1 = max(0, min(tw, __float2int_rd((mean2d.x + ext_x) / float(tile_w)) + 1));
    const int ry0 = max(0, min(th, __float2int_rd((mean2d.y - ext_y) / float(tile_h))));
    const int ry1 = max(0, min(th, __float2int_rd((mean2d.y + ext_y) / float(tile_h)) + 1));
    const int x_span = rx1 - rx0;
    const int y_span = ry1 - ry0;
    if (x_span <= 0 || y_span <= 0) return r;

    r.rx0 = rx0; r.ry0 = ry0; r.rx1 = rx1; r.ry1 = ry1;
    if (x_span == 1 && y_span == 1) {
        r.mask = 1u;
        r.count = 1;
        return r;
    }
    if (x_span <= 4 && y_span <= 4) {
        const float invA = __fdividef(1.f, A);
        const float invC = __fdividef(1.f, C);
        uint16_t mask = 0u;
        int cnt = 0;
        for (int dy = 0; dy < y_span; ++dy) {
            const float by0 = float((ry0 + dy) * tile_h);
            const float by1 = by0 + float(tile_h);
            for (int dx = 0; dx < x_span; ++dx) {
                const float bx0 = float((rx0 + dx) * tile_w);
                const float bx1 = bx0 + float(tile_w);
                if (tile_box_hits_ellipse(mean2d, A, B, C, invA, invC, t, bx0, bx1, by0, by1)) {
                    mask |= static_cast<uint16_t>(1u << (dy * 4 + dx));
                    ++cnt;
                }
            }
        }
        r.mask = mask;
        r.count = cnt;
        return r;
    }
    r.is_large = true;
    return r;
}

// 128-thread block-cooperative large-splat tile walker.
// One CTA cooperates across the [rx0..rx1) x [ry0..ry1) tile rectangle of each large splat.
__global__ __launch_bounds__(128)
void walk_large_splats_kernel(const LargeSplatTask* __restrict__ tasks,
                              const int* __restrict__ d_large_count,
                              int large_cap,
                              uint64_t* __restrict__ keys_out,
                              int* __restrict__ d_pair_count,
                              uint32_t* __restrict__ d_overflow,
                              int pair_cap,
                              int tw, int tile_w, int tile_h, int depth_bits) {
    const int raw_large = *d_large_count;
    if (raw_large > large_cap) {
        if (blockIdx.x == 0 && threadIdx.x == 0 && d_overflow) atomicOr(d_overflow, 2u);
        return;
    }
    const int n_large = raw_large;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ uint32_t warp_totals[4];
    __shared__ int s_base;

    for (int task_id = blockIdx.x; task_id < n_large; task_id += gridDim.x) {
        const LargeSplatTask task = tasks[task_id];
        const int x_span = int(task.rx1) - int(task.rx0);
        const int y_span = int(task.ry1) - int(task.ry0);
        const int area = x_span * y_span;
        const int tile_shift = 32 + depth_bits;
        const uint64_t row_depth = (uint64_t(task.q_depth) << 32) | uint64_t(task.local_row);

        const float invA = __fdividef(1.f, task.A);
        const float invC = __fdividef(1.f, task.C);
        for (int chunk = 0; chunk < area; chunk += 128) {
            const int idx = chunk + tid;
            bool hit = false;
            uint32_t tile_id = 0u;
            if (idx < area) {
                const int dy = idx / x_span;
                const int dx = idx - dy * x_span;
                const int tx = int(task.rx0) + dx;
                const int ty = int(task.ry0) + dy;
                const float bx0 = float(tx * tile_w);
                const float by0 = float(ty * tile_h);
                hit = tile_box_hits_ellipse(task.mean2d, task.A, task.B, task.C, invA, invC, task.t,
                                            bx0, bx0 + float(tile_w), by0, by0 + float(tile_h));
                tile_id = task.cam_tile_base + static_cast<uint32_t>(ty * tw + tx);
            }

            // Block-level prefix sum of `hit` across 128 threads
            const uint32_t wmask = __ballot_sync(0xffffffffu, hit);
            const uint32_t wprefix = __popc(wmask & ((1u << lane) - 1u));
            const uint32_t wcnt = __popc(wmask);
            if (lane == 0) warp_totals[warp] = wcnt;
            __syncthreads();

            uint32_t block_total = 0u;
            uint32_t warp_off = 0u;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (w == warp) warp_off = block_total;
                block_total += warp_totals[w];
            }
            if (block_total == 0u) {
                __syncthreads();
                continue;
            }
            if (tid == 0) {
                s_base = atomicAdd(d_pair_count, static_cast<int>(block_total));
            }
            __syncthreads();

            const int dst = s_base + static_cast<int>(warp_off + wprefix);
            if (hit) {
                if (dst < pair_cap) {
                    keys_out[dst] = (uint64_t(tile_id) << tile_shift) | row_depth;
                } else if (d_overflow) {
                    atomicOr(d_overflow, 1u);
                }
            }
            __syncthreads();
        }
    }
}

}  // namespace lite_raster
