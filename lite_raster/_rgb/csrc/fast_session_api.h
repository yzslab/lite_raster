#pragma once
// Shared C++ / CUDA interfaces for lite_raster's native C++ FastRgbSession (Stage 4).
// Unified Step 1-999 planar block-32 int8 SH + warp-32 grouped-exp quantized Adam moments,
// 32-byte packed ProjectedGradRecord, grid-stride CUDA Graphs, and GPU Morton rebind.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "../../csrc/px2_common.cuh"

namespace lite_raster {
namespace fast {

constexpr int kMaxViews = 4;
constexpr int kGeomChannels = 11;  // 0..2: means, 3..5: scales, 6..9: rotations, 10: opacity
constexpr int kShPlanes = 16;      // 0: DC, 1..15: SH rest coefficients k=0..14
constexpr int kWorkloadWords = 4 + kMaxViews;
constexpr int kInterleavedProjectionThreads = 64;

constexpr int interleaved_projection_blocks(int rows, int cameras) {
    const int threads = kInterleavedProjectionThreads;
    const int row_blocks = rows > 0 ? ((rows - 1) / threads + 1) : 1;
    return row_blocks * cameras;
}

struct alignas(16) StepControl {
    int n;
    int raster_stride;
    int moment_stride;
    int step;
    uint32_t gradient_generation;
    int W, H;
    int tw, th;
    int depth_bits;
    int cam_idx[kMaxViews];
    int tile_order_read[kMaxViews];
    int tile_order_write[kMaxViews];
    const uint8_t* targets[kMaxViews];
    const __half* freq_maps[kMaxViews];
    float extent;
    float compact_box_mult;
    float eps2d;
    float lambda_l1;
    float lambda_dssim;
    float lambda_l2;
    float grad_scale;
    float inv_grad_scale;
    // Adam hyperparameters (lr_* = raw_lr / (1 - beta1^step); inv_root_b2 = 1 / sqrt(1 - beta2^step); eps_raw = adam_eps)
    float lr_mean;
    float lr_scale;
    float lr_rot;
    float lr_op;
    float lr_dc;
    float lr_rest;
    float beta1;
    float beta2;
    float eps_raw;
    float inv_root_b2;
    float scale_reg;
    bool align_penalties;
    bool clear_absolute_projection_gradients;
    float raw_lr_scale;
    float raw_lr_op;
    float entropy_weight;
    float ema_inv_pow;
    int mapped_slot;
    float freq_op_thresh;
    float freq_t_thresh;
    float freq_grad_thresh2;
    float eta_high;
    float eta_low;
    float probe_radius;
    uint32_t freq_seed;
};

struct SessionBuffers {
    int cap;         // always a multiple of 32
    int exp_stride;  // == cap / 32
    int moment_stride;
    bool clear_gradients_at_projection;

    // Parameters
    float* means;         // [cap, 3]
    float* scales;        // [cap, 3]
    float* rotations;     // [cap, 4]
    float* opacities;     // [cap]
    float* sh_dc;         // [3, cap] planar FP32
    uint16_t* sh_rest_rg; // [15, cap] packed (int8 r, int8 g) -> 64B/warp coalesced!
    int8_t* sh_rest_b;    // [15, cap] int8 b -> 32B/warp coalesced!
    int8_t* sh_rest_exp;  // Raw block-major storage for shared exponent records.

    // Stage 4B warp-coalesced grouped-exponent quantized Adam moments
    uint16_t* geom_mv;    // Quantized m and root-v words, organized by plane or interleaved group.
    uint16_t* geom_exp;   // [exp_stride, 12] block-major (lo=exp_m, hi=exp_v -> 1 warp load!)
    uint32_t* sh_mv;      // [16, cap] ([int8 mr, mg, mb, uint8 rms_rgb]; 0=DC, 1..15=rest)
    void* sh_exp;     // [exp_stride, 16] block-major (lo=exp_m, hi=exp_v -> 1 warp load!)

    // EMA residuals
    void* ema_scales;    // [cap, 3], float or half
    void* ema_opacities; // [cap], float or half
    bool half_ema;

    // Densification & frequency observation statistics
    float* xyz_grad_accum;      // [cap]
    float* xyz_grad_accum_abs;  // [cap]
    int32_t* denom;             // [cap]
    uint8_t* ever_visible;      // [cap]
    int32_t* moment_start;      // [cap]
    float* accum_view_count;    // [cap]
    float* max_eta_3ch;         // [cap, 3]
    float* eta_high_count;      // [cap]
    float* eta_low_count;       // [cap]
    uint16_t* probe_seen;       // [cap, 27]
    uint16_t* probe_high;       // [cap, 27]
    float* probe_loss;          // [cap, 27]
    const int32_t* probe_slots; // optional mapping from Gaussian rows to physical probe rows

    // Pre-staged camera table
    const float* all_views;
    const float* all_K;
    const float* all_centers;

    // Per-step transient projection & packed gradient buffers
    px2::Px2CompactGeometry* compact_geometry;
    px2::Px2CompactColor* compact_color;
    px2::Px2Splat* splats;                // [kMaxViews * cap] (32B/splat)
    uint32_t* vis_words;                   // optional camera-major warp visibility masks
    uint8_t* vis_bits;                    // [cap]
    bool separate_projection_cameras;
    uint8_t* clamp_bits;                  // Storage for byte masks or packed channel bitmaps.
    float* z_view;                        // [kMaxViews * cap]
    int* d_vis_counts;                    // [kMaxViews]
    float* entropy_reciprocals;           // [kMaxViews] when published before backward
    uint32_t* gradient_epoch;             // optional generation for each projected gradient record
    px2::ProjectedGradRecord* d_packed;   // [kMaxViews * cap] (32B interleaved xy+conic+rgb!)
    float* d_opacity;                     // [kMaxViews * cap]
    float* d_absgrad;                     // [kMaxViews * cap, 2]
    float* freq_max_t;                    // [kMaxViews * cap]

    // Binning buffers
    uint64_t* keys_a;
    uint64_t* keys_b;
    int* pair_ids;
    uint2* tile_ranges;
    int* offsets_scratch;
    void* large_tasks;
    int* d_pair_count;
    int* d_large_count;
    uint32_t* d_overflow;
    int* capacity_retry;
    int pair_cap;
    int large_cap;

    // Mapped pinned pair-count ring
    int* mapped_counts;
    uint32_t* mapped_flags;
    int* workload;                     // one record per effective training step
    int workload_slots;

    // Rasterizer workspace
    px2::BucketPlan* bucket_plan;
    uint64_t* parallel_plan_scratch;
    uint32_t* tile_bucket_off;
    uint32_t* bucket_to_tile;
    uint32_t* bucket_order;
    uint32_t* tile_order;
    uint32_t* split_tile_list;
    uint32_t* split_first;
    uint32_t* split_ready;
    uint2* split_exit;
    uint32_t* split_last;
    uint32_t* work_counter;
    uint32_t* n_contrib;
    uint32_t* max_contrib;
    uint2* checkpoints;
    __half2* out_px2;
    __half2* dL_dpx2;
    int max_buckets;
    int max_splits;
};

}  // namespace fast
}  // namespace lite_raster

extern "C" {
int fast_project_and_emit(const lite_raster::fast::SessionBuffers* buf,
                          const lite_raster::fast::StepControl* d_ctrl,
                          int sh_deg, int B, bool write_z, cudaStream_t stream,
                          int active_rows = -1, bool clear_counters = true,
                          const lite_raster::fast::StepControl* launch_control = nullptr);
int fast_clear_visible_grads(const lite_raster::fast::SessionBuffers* buf,
                             const lite_raster::fast::StepControl* d_ctrl,
                             int B, bool has_abs, bool has_freq, cudaStream_t stream, int cached_blocks = 0);
int fast_loss_px2_u8_ctrl(const lite_raster::fast::SessionBuffers* buf,
                          const lite_raster::fast::StepControl* d_ctrl,
                          int B, int H, int W, cudaStream_t stream);
int fast_cov2d_sh_adam_step(const lite_raster::fast::SessionBuffers* buf,
                            const lite_raster::fast::StepControl* d_ctrl,
                            int sh_deg, int B, bool collect_stats, bool do_ema,
                            cudaStream_t stream, bool specialize_sh = false,
                            bool separate_clear = false, int blocks = 0, bool single_block = false,
                            bool sh_position_first = false, bool stage_covariance = false,
                            bool group_commit_loads = false, bool early_sh_moment = false,
                            bool coalesced_geometry = false, bool align_penalties = false);
int fast_observe_frequency(const lite_raster::fast::SessionBuffers* buf,
                           const lite_raster::fast::StepControl* d_ctrl,
                           int B, bool gradient_gated, cudaStream_t stream);
int fast_gate_frequency_gradient(const lite_raster::fast::SessionBuffers* buf,
                                 const lite_raster::fast::StepControl* d_ctrl,
                                 int B, cudaStream_t stream);
int fast_publish_mapped(const lite_raster::fast::SessionBuffers* buf,
                        const lite_raster::fast::StepControl* d_ctrl, int B, cudaStream_t stream,
                        int reset_scratch_words = -1);

// Stage 4B SH & quantized moment encode/decode + GPU rebind, CUB Morton & warmup helpers
int fast_warmup_kernels();
int fast_sh_rest_exponent_group_bytes();
int fast_sh_moment_exponent_bytes();
int fast_transfer_geometry_moments(uint16_t* target, const uint16_t* source, int rows,
                                   int stride, cudaStream_t stream);
int fast_quantize_sh_rest_init(const float* src_n15x3, uint16_t* dst_rg, int8_t* dst_b, int8_t* dst_exp,
                               int n, int cap, cudaStream_t stream);
int fast_dequantize_sh_rest(const uint16_t* src_rg, const int8_t* src_b, const int8_t* src_exp,
                            float* dst_n15x3, int n, int cap, cudaStream_t stream);
int fast_decode_opacity_variance(const uint16_t* geom_mv, const uint16_t* geom_exp,
                                 float* dst_var, int n, int cap, cudaStream_t stream);
int fast_zero_moments_rows(uint16_t* geom_mv, uint32_t* sh_mv,
                           const int64_t* rows, int n_rows, int cap, cudaStream_t stream);
int fast_morton_sort_indices(const float* means, int n, void* temp, size_t* temp_bytes,
                             uint64_t* keys_a, uint64_t* keys_b, int32_t* idx_a, int32_t* idx_b,
                             cudaStream_t stream);
int fast_morton_sort_rebind(const float* src_means, const float* ov_means,
                            const int32_t* raw_src, int n_keep, int new_n,
                            void* temp, size_t* temp_bytes,
                            uint64_t* keys_a, uint64_t* keys_b, int32_t* idx_a, int32_t* idx_b,
                            cudaStream_t stream);
int fast_rebind_compact_sh_and_moments(
    const uint16_t* src_sh_rg, const int8_t* src_sh_b, const int8_t* src_sh_exp,
    const uint16_t* src_geom_mv, const uint16_t* src_geom_exp,
    const uint32_t* src_sh_mv, const void* src_sh_exp_m,
    uint16_t* dst_sh_rg, int8_t* dst_sh_b, int8_t* dst_sh_exp,
    uint16_t* dst_geom_mv, uint16_t* dst_geom_exp,
    uint32_t* dst_sh_mv, void* dst_sh_exp_m,
    const int32_t* order, const int32_t* raw_src,
    int n_keep, int new_n, int source_stride, int target_stride, bool reset_moments, cudaStream_t stream);
int fast_rebind_core_params(
    const float* src_means, const float* src_scales, const float* src_rots,
    const float* src_ops, const float* src_dc,
    const float* ov_means, const float* ov_scales, const float* ov_ops,
    float* dst_means, float* dst_scales, float* dst_rots,
    float* dst_ops, float* dst_dc,
    const int32_t* order, const int32_t* raw_src,
    int n_keep, int new_n, int cap, cudaStream_t stream);
int fast_rebind_aux_stats(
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
    const int32_t* probe_slots = nullptr);
int fast_rebind_probe_slots(const int32_t* src_slots, int32_t* dst_slots,
                            const int32_t* order, const int32_t* raw_src,
                            int n_keep, int new_n, int first_child_slot, cudaStream_t stream);
int fast_opacity_decay(float* opacities, int n, float decay, cudaStream_t stream);
int fast_axis_densify_step(
    const lite_raster::fast::SessionBuffers* buf, int n, int step,
    float grad_thresh, float shrink, float offset_mult, float child_op_scale,
    float prune_min_op, float densify_prune_min_op, bool op_gate, bool clear_probes,
    int32_t* out_raw_src, float* out_ov_means, float* out_ov_scales, float* out_ov_ops,
    int* d_counts, int max_out, cudaStream_t stream);
int fast_reset_stats(float* xyz_grad, float* xyz_abs, int32_t* denom,
                     float* view_cnt, float* max_eta, float* eta_high, float* eta_low,
                     uint8_t* ever_vis, uint16_t* probe_seen, uint16_t* probe_high, float* probe_loss,
                     int n, bool include_structure, cudaStream_t stream,
                     bool clear_packed_visibility = false);
}
