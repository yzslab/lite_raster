#pragma once
// Shared vertical pixel-pair (__half2) types, packing helpers, and constants
// for lite_raster's accelerated Stage 3 RGB forward, loss, and 1-warp MMA backward.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace lite_raster {
namespace px2 {

constexpr int kTileW = 16;
constexpr int kTileH = 8;
constexpr int kTilePixels = kTileW * kTileH;  // 128
constexpr int kHalfWarp = 16;
constexpr int kMaxBucketShift = 6;            // max 64 splats per bucket
constexpr int kMaxBucketLen = 1 << kMaxBucketShift;

constexpr float kHalfColorScale = 128.0f;
constexpr float kHalfColorInvScale = 1.0f / kHalfColorScale;
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kHalfLog2e = 0.5f * kLog2e;
constexpr float kMinAlpha = 1.0f / 255.0f;
constexpr float kMinAlphaLog2 = -7.994353436858858f;  // log2(1/255)
constexpr float kMaxAlpha = 0.99f;
constexpr float kStopTransmittance = 0.0001f;

constexpr uint32_t kContributorBits = 16u;
constexpr uint32_t kContributorMask = (1u << kContributorBits) - 1u;
constexpr uint32_t kDeadBucket = 0xffffffffu;
constexpr uint32_t kTileSplitStopped = 0x80000000u;

__host__ __device__ __forceinline__ int px2_rows(int H) { return (H + 1) >> 1; }

#ifdef __CUDACC__
__device__ __forceinline__ uint32_t half2_bits(__half2 v) {
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ __half2 bits_half2(uint32_t u) {
    return *reinterpret_cast<const __half2*>(&u);
}

__device__ __forceinline__ __half2 half2_mask(__half2 v, uint32_t mask) {
    return bits_half2(half2_bits(v) & mask);
}

__device__ __forceinline__ __half2 h2_exp2(__half2 x) {
    __half2 out;
    asm("ex2.approx.f16x2 %0, %1;" : "=r"(*reinterpret_cast<uint32_t*>(&out))
                                   : "r"(*reinterpret_cast<const uint32_t*>(&x)));
    return out;
}

__device__ __forceinline__ __half2 h2_rcp(__half2 x) {
    const float2 f = __half22float2(x);
    float rx, ry;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rx) : "f"(f.x));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(ry) : "f"(f.y));
    return __floats2half2_rn(rx, ry);
}

// CUDA 11.8 lacks the half2 mask intrinsics. PTX returns 0xffff per true lane.
__device__ __forceinline__ uint32_t h2_ge_mask(__half2 a, __half2 b) {
#if CUDART_VERSION >= 12000
    return __hge2_mask(a, b);
#else
    uint32_t mask;
    asm("set.ge.u32.f16x2 %0, %1, %2;" : "=r"(mask) : "r"(half2_bits(a)), "r"(half2_bits(b)));
    return mask;
#endif
}

__device__ __forceinline__ uint32_t h2_lt_mask(__half2 a, __half2 b) {
#if CUDART_VERSION >= 12000
    return __hlt2_mask(a, b);
#else
    uint32_t mask;
    asm("set.lt.u32.f16x2 %0, %1, %2;" : "=r"(mask) : "r"(half2_bits(a)), "r"(half2_bits(b)));
    return mask;
#endif
}

__device__ __forceinline__ uint32_t h2_gt_mask(__half2 a, __half2 b) {
#if CUDART_VERSION >= 12000
    return __hgt2_mask(a, b);
#else
    uint32_t mask;
    asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(mask) : "r"(half2_bits(a)), "r"(half2_bits(b)));
    return mask;
#endif
}

// Pack (T, r, g, b) into uint2 (8 bytes) using __half, where T and rgb are already scaled by kHalfColorScale.
__device__ __forceinline__ uint2 pack_checkpoint(__half T, __half r, __half g, __half b) {
    const __half2 tr = __halves2half2(T, r);
    const __half2 gb = __halves2half2(g, b);
    return make_uint2(half2_bits(tr), half2_bits(gb));
}

__device__ __forceinline__ void unpack_checkpoint(uint2 packed, __half& T, __half (&rgb)[3]) {
    const __half2 tr = bits_half2(packed.x);
    const __half2 gb = bits_half2(packed.y);
    T = __low2half(tr);
    rgb[0] = __high2half(tr);
    rgb[1] = __low2half(gb);
    rgb[2] = __high2half(gb);
}

// Store checkpoint indexed so vertical pixel pairs (2p, 2p+1) at column c are adjacent uint2s (16B uint4 load!).
// For tile pixel (x, y) in 16x8: local pair index = ((y >> 1) * 16 + x) * 2 + (y & 1).
__device__ __forceinline__ uint32_t checkpoint_slot_offset(uint32_t bucket_slot, int lx, int ly) {
    return bucket_slot * kTilePixels + (uint32_t)(((ly >> 1) * kTileW + lx) * 2 + (ly & 1));
}
#endif

// 32-byte aligned per-splat record for coalesced cp.async staging in forward & backward.
// Stores full FP32 xy & conic (A, B, C) for exact numerical stability, plus FP16 (r, g, b, log2_op) and gid.
struct alignas(16) Px2Splat {
    float2 xy;          // 8B: pixel-space center
    float c0, c1, c2;   // 12B: conic (A, B, C) where sigma = 0.5*(A*dx^2 + 2*B*dx*dy + C*dy^2)
    int32_t gid;        // 4B: global camera-major Gaussian index
    __half2 rg;         // 4B: (r, g)
    __half2 bo;         // 4B: (b, log2(min(opacity, kMaxAlpha)))
};
static_assert(sizeof(Px2Splat) == 32, "Px2Splat must be 32 bytes for 2x16B cp.async");

struct alignas(16) Px2CompactGeometry {
    float2 xy;
    __half2 q_ab;
    __half2 q_c_opacity;
};

struct alignas(8) Px2CompactColor {
    __half2 rg;
    __half2 bo;
};

static_assert(sizeof(Px2CompactGeometry) == 16 && sizeof(Px2CompactColor) == 8,
              "Compact projection needs aligned 16B geometry and 8B color");


// Device-side dynamic bucket & heavy-tile split plan computed from actual pair_count.
__host__ __device__ constexpr int bucket_shift_for(int tiles, int pairs) {
    constexpr int warp_budget = 2560;
    const int small = tiles < warp_budget ? 32 * (warp_budget - tiles) : 0;
    const int medium = tiles < 8 * warp_budget ? 32 * (8 * warp_budget - tiles) : 0;
    return pairs < small ? 4 : (pairs < medium ? 5 : 6);
}

struct BucketPlan {
    uint32_t bucket_shift;      // 4 (16), 5 (32), or 6 (64)
    uint32_t total_buckets;
    uint32_t order_base;        // buckets [0..order_base) direct; [order_base..total_buckets) reordered
    uint32_t total_split_parts; // total split-tile blocks in wave 0
    uint32_t split_len;         // splats per heavy-tile split chunk (multiple of 64)
};

constexpr int kParallelPlanThreads = 128;
constexpr int kParallelPlanItems = 4;
constexpr int kMinParallelPlanBlocks = 17;
__host__ __device__ constexpr int parallel_plan_blocks(int tiles) {
    constexpr int chunk = kParallelPlanThreads * kParallelPlanItems;
    return (tiles + chunk - 1) / chunk;
}

// Arguments shared across forward, bucket-planning, and backward kernels.
struct Px2ForwardArgs {
    int cameras;
    int W, H;
    int tw, th;
    int n_per_cam;
    float pixel_offset;         // 0.5f for lite_raster pixel-corner coords, 0.0f if pre-shifted
    float alpha_cap;            // 0.99f (standard) or 0.999f
    const float* bg_color;      // [cameras, 3] or nullptr for black background
    // Inputs (either packed Px2Splat* OR separate lite_raster arrays)
    const Px2Splat* splats;     // optional pre-packed [cameras * n_per_cam]; if nullptr read separate arrays
    const Px2CompactGeometry* compact_geometry;
    const Px2CompactColor* compact_color;
    const float2* xy;           // [cameras * n_per_cam]
    const float* conics;        // [cameras * n_per_cam, 3]
    const float* colors;        // [cameras * n_per_cam, 3]
    const float* opacities;     // [cameras * n_per_cam]
    const int* pair_ids;        // sorted camera-major Gaussian IDs [pair_count]
    const uint2* tile_ranges;   // [num_tiles] (begin, end)
    // Bucket & split planning workspace
    BucketPlan* plan;           // [1] device struct
    uint32_t* tile_bucket_off;  // [num_tiles + 1] prefix sum of buckets per tile
    uint32_t* bucket_to_tile;   // [max_buckets] tile_id or kDeadBucket
    uint32_t* bucket_order;     // [8192] tail reordered bucket indices
    uint32_t* split_tile_list;  // [max_split_parts] tile_id for each split part
    uint32_t* split_first;      // [num_tiles] first split-part index for tile
    uint32_t* split_ready;      // [max_split_parts] release/acquire flags
    uint2* split_exit;          // [max_split_parts * 128] packed (exit_T, exit_rgb)
    uint32_t* split_last;       // [max_split_parts * 128] last_contrib | kTileSplitStopped
    int max_buckets;
    int max_split_parts;
    // Outputs
    __half2* out_px2;           // [cameras, 3, px2_rows(H), W]
    uint32_t* n_contrib;        // [cameras, 2 * px2_rows(H) * W] packed (last | exit_T<<16)
    uint32_t* max_contrib;      // [num_tiles]
    uint2* checkpoints;         // [max_buckets * 128] packed (T, prefix_rgb)
    uint32_t* tile_order;       // optional per-resolution cache of camera-local tile permutations
    const int* tile_order_read; // [cameras] cache offsets for this batch
    bool predict_bucket_work;
    int preferred_split_parts;
    const int* tile_order_write; // [cameras] refresh offsets (-1 means ready)
    uint32_t* split_work_counter;
    int split_workers;
#ifdef LITE_RASTER_PX2_AUTOGRAD
    uint32_t* last_full;
    int* hit;
    float* rgb_image;
    float* alpha_image;
    float* transmittance;
#endif
};

// 32-byte aligned interleaved projected gradient record: all 8 floats in ONE 32B L2 sector!
// Cuts L2 traffic 3x in px2_backward, clear_visible_grads, and cov2d_sh_adam_step!
struct alignas(16) ProjectedGradRecord {
    float d_xy_x, d_xy_y;
    float d_conic_a, d_conic_b, d_conic_c;
    float d_rgb_r, d_rgb_g, d_rgb_b;
};
static_assert(sizeof(ProjectedGradRecord) == 32, "ProjectedGradRecord must be 32 bytes");

struct Px2BackwardArgs {
    int cameras;
    int W, H;
    int tw, th;
    int n_per_cam;
    float pixel_offset;         // 0.5f or 0.0f
    float inv_grad_scale;       // 1.0f / grad_scale used in loss_px2_u8
    float max_t_threshold;      // for FreqStats (e.g. 0.9f)
    const float* bg_color;      // [cameras, 3] or nullptr
    const Px2Splat* splats;     // optional pre-packed; if nullptr read separate arrays
    const Px2CompactGeometry* compact_geometry;
    const Px2CompactColor* compact_color;
    const float2* xy;
    const float* conics;
    const float* colors;
    const float* opacities;
    const int* pair_ids;
    const uint2* tile_ranges;
    const BucketPlan* plan;
    const uint32_t* tile_bucket_off;
    const uint32_t* bucket_to_tile;
    const uint32_t* bucket_order;
    uint32_t* work_counter;     // [1] zeroed before launch
    const uint32_t* n_contrib;
    const uint32_t* max_contrib;
    const uint2* checkpoints;
    const __half2* out_px2;
    const __half2* dL_dpx2;     // [cameras, 3, px2_rows(H), W] pre-scaled by grad_scale
    // Output gradients: either packed 32B ProjectedGradRecord* (fast path) OR separate lite_raster arrays
    uint32_t* gradient_epoch;
    const uint32_t* gradient_generation;
    ProjectedGradRecord* d_packed; // optional [cameras * n_per_cam]; if non-null replaces d_xy/d_conic/d_color!
    float* d_xy;                // [cameras * n_per_cam, 2]
    float* d_conic;             // [cameras * n_per_cam, 3]
    float* d_color;             // [cameras * n_per_cam, 3]
    float* d_opacity;           // [cameras * n_per_cam] (or [n_per_cam] if opacity_shared_across_cams)
    float* d_absgrad;           // [cameras * n_per_cam, 2] (when AbsGrad)
    float* d_moments;           // [cameras * n_per_cam, 6] (when Moments: gx, gy, xx, xy, yy, samples)
    float* freq_max_t;          // [cameras * n_per_cam] (when FreqStats: 1.0f if hit T > thresh)
    const int* camera_row_stride;
    bool prepare_compact_slots;
    bool reference_pixel_adjoint;
    bool opacity_shared_across_cams;
    bool xy_grad_ndc;           // false = pixel units (lite_raster), true = NDC units (*W/2, *H/2)
#ifdef LITE_RASTER_PX2_AUTOGRAD
    const uint32_t* last_full;
    const __half2* dL_dalpha;
    const float* device_inv_grad_scale;
    const float* rgb_image;
#endif
};

}  // namespace px2
}  // namespace lite_raster

extern "C" {
int px2_plan_and_forward(const lite_raster::px2::Px2ForwardArgs* args,
                         const int* d_pair_count, int max_pairs,
                         bool enable_splits, cudaStream_t stream);
int px2_plan_only(const lite_raster::px2::Px2ForwardArgs* args,
                  const int* d_pair_count, int max_pairs,
                  bool enable_splits, cudaStream_t stream);
int px2_plan_parallel(const lite_raster::px2::Px2ForwardArgs* args, const int* d_pair_count,
                      int max_pairs, bool enable_splits, uint64_t* scratch, cudaStream_t stream,
                      bool scratch_already_cleared = false);
int px2_forward_only(const lite_raster::px2::Px2ForwardArgs* args,
                     bool enable_splits, cudaStream_t stream);
int px2_forward_split_workers(int device, bool compact, int* workers);
int px2_refresh_tile_order(const lite_raster::px2::Px2ForwardArgs* args,
                          bool cold, cudaStream_t stream);
int px2_plan_and_forward_only(const lite_raster::px2::Px2ForwardArgs* args,
                              const int* d_pair_count, int max_pairs,
                              bool enable_splits, cudaStream_t stream);
int px2_reorder_and_clear_work(const lite_raster::px2::Px2ForwardArgs* args,
                               uint32_t* work_counter, cudaStream_t stream);
int px2_backward(const lite_raster::px2::Px2BackwardArgs* args,
                 bool abs_grad, bool moments, bool freq_stats, bool has_bg,
                 int num_warps, cudaStream_t stream);
int px2_backward_noclear(const lite_raster::px2::Px2BackwardArgs* args,
                         bool abs_grad, bool moments, bool freq_stats, bool has_bg,
                         int num_warps, cudaStream_t stream);
int px2_backward_optimal_warps();
int joint_loss_px2_u8(const void* img_px2, const uint8_t* const* targets_u8, void* dL_dpx2,
                      int views, int H, int W, float lambda_l1, float lambda_dssim, float lambda_l2,
                      float grad_scale, cudaStream_t stream);
}
