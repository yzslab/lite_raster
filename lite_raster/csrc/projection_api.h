#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>

namespace lite_raster {
inline constexpr int PendingProjectionThreads = 128;

struct AdamGroup {
    float *param, *first, *second;
    float lr, beta1, beta2, eps;
    int moment_format;  // 0 FP32, 1 BF16, 2 row Adam, 3 row RMSProp.
    bool parameter_bf16;
    uint32_t seed;
};

struct ProjectionArgs {
    const float *mean, *scale, *quat, *view, *K, *center;
    void *out[10];
    const float *up[10];
    float *gm, *gs, *gq, *gv;
    float *stats[4]; // pixel, world, pixel_ssim, world_ssim
    int n, w, h;
    float eps, clip;
    int cameras;
    const float *sort_direction;  // [B, 2] camera-space slopes
    uint32_t *sort_keys;  // [B, N] optional sortable depth keys
    int *tile_counts;
    int tile_width_px, tile_height_px;
    float compact_box_mult = 1.f;
};
struct ProjectionWindow {
    const bool *active;
    const float2 *absolute;
    const float *scale;
    float *magnitude, *views;
    double *first, *second;
    int64_t *samples;
    double loss_inverse, moment_inverse;
};

struct ProjectionStep {
    AdamGroup groups[4]; // mean, log scale, raw quaternion, opacity logit
    const int64_t *ids;
    const float *alpha, *length;
    float *opacity;
    const float *d_opacity, *d_scale;
    bool geometry_grad;
    const float *raw[4]; // Read-only raw geometry, independent of active optimizer groups.
    bool recompute;
    bool selective;
};

struct DensityProjectionStep : ProjectionStep {
    const int *visible_counts, *view_totals;
    const float2 *absolute;
    float *gradient_sum, *absolute_sum, *observations;
    bool *seen;
    float *ema_scales, *ema_opacity;
    float scale_regularization, opacity_entropy, raw_lr_scale, raw_lr_opacity;
    float inverse_bias_root, epsilon, ema_weight;
};

struct TilePairs {
    const float *opacity;
    int *counts;
    int64_t *keys;
    int *ids;
    int tile_width_px, tile_height_px, width, height, points_per_camera;  // width and height in tiles
    const uint32_t *sort_keys;
    float compact_box_mult = 1.f;
};
} // namespace lite_raster

extern "C" {
int projection(const lite_raster::ProjectionArgs*, int, cudaStream_t, bool);
int projection_dense(const lite_raster::ProjectionArgs*, const float*, float*, float*, bool*, bool*, cudaStream_t);
int projection_adam(const lite_raster::ProjectionArgs*, int, cudaStream_t, bool, const lite_raster::ProjectionStep*);
int projection_adam_density(const lite_raster::ProjectionArgs*, const lite_raster::DensityProjectionStep*, cudaStream_t);
int projection_pending(const lite_raster::ProjectionArgs*,const lite_raster::ProjectionStep*,
                       const int*,const int*,int,int64_t*,cudaStream_t);
int projection_pending_scan(const lite_raster::ProjectionArgs*, const lite_raster::ProjectionStep*,
                            const int*, const int*, int, int64_t*, int*, int64_t*, cudaStream_t);
int projection_pending_interleaved(const lite_raster::ProjectionArgs*,const lite_raster::ProjectionStep*,
                                   const int*,const int*,int,int64_t*,cudaStream_t);
int projection_pending_counts(const int*,const int64_t*,int64_t*,bool,cudaStream_t);
int pending_emit_pairs(int, const lite_raster::TilePairs*, const float2*, const float*, const float*,
                       const int*, const int64_t*, uint32_t*, uint32_t*, int,
                       const int64_t*, int, int, cudaStream_t);
int pending_sort_pairs(void*, size_t*, uint32_t*, uint32_t*, uint32_t*, uint32_t*,
                       int, int, int*, cudaStream_t);
int pending_finish_pairs(const uint32_t*, uint32_t*, const float*, int, int*, int, int, cudaStream_t);
int intersect_tiles(const lite_raster::TilePairs*, int, const float2*, const int*, const float*, const float*,
                    const int64_t*, cudaStream_t);
int emit_intersection_slots(const lite_raster::TilePairs*, int, const float2*, const int*, const float*, const float*,
                            const int64_t*, int*, cudaStream_t);
int restore_intersections(int*, const int*, const int*, int, cudaStream_t);
int sort_pairs(void*, size_t*, int64_t*, int64_t*, int*, int*, int, int, int*, cudaStream_t);
int encode_offsets(const int64_t*, int, int*, int, cudaStream_t);
}
