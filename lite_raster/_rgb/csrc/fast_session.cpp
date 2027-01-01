// Native C++ FastRgbSession for lite_raster (Stage 4B):
// - Unified Step 1-999 warp-coalesced packed SH rest (uint16 rg + int8 b) & block-major exp tables
// - L2-prefetched <=80-reg 0-spill joint Cov2D + SH + quantized Adam
// - O(1) warp-ballot tie ranking + zero-division global gid keys + zero empty-tile fill loop
// - Grid-stride CUDA Graphs + low-priority overlapped gradient clearing + explicit kernel warmup
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "fast_session_api.h"
#include "training_workspace.h"

#if defined(LITE_PARITY_COMPRESS_PROJECTED_GRADIENTS) || defined(LITE_PARITY_COMPRESS_ADAM_ARRAYS) || \
    defined(LITE_PARITY_COMPRESS_PAIR_KEYS) || defined(LITE_PARITY_COMPRESS_PROJECTION_RECORDS)
#define LITE_PARITY_COMPRESSIBLE_TENSORS
#include "../../csrc/vmm_allocator.h"
#include <memory>
#endif

extern "C" int quantized_sort_24bit(void*, size_t*, uint64_t*, uint64_t*, const int*, int, cudaStream_t);
extern "C" int quantized_sort_warmup();
extern "C" int px2_warmup_tile_order();
extern "C" int quantized_sort_24bit_and_clear_ranges(void*, size_t*, uint64_t*, uint64_t*, const int*, int,
                                                     uint2*, int, cudaStream_t);
extern "C" int quantized_ranges_and_rank(const uint64_t*, const int*, int, int, int, int, int,
                                         int*, int*, uint2*, cudaStream_t);
extern "C" int quantized_ranges_and_rank_noclear(const uint64_t*, const int*, int, int, int, int, int,
                                                 int*, int*, uint2*, cudaStream_t);

extern "C" int fast_latch_capacity_overflow(const lite_raster::fast::SessionBuffers*,
                                              const lite_raster::fast::StepControl*, cudaStream_t);

#ifdef LITE_RASTER_IMAGE_PIPELINE
extern "C" int instant_unpack_rgb(const __half2*, float*, int, int, int, cudaStream_t);
extern "C" int instant_pack_grad(const float*, __half2*, int, int, int, float, cudaStream_t);

extern "C" int instant_image_loss(const float*, const uint8_t* const*, const int64_t*, float*, float*, float*,
                                    int, int, int, float, float, float, cudaStream_t);

#endif
namespace {
#ifdef LITE_PARITY_COMPRESSIBLE_TENSORS
void check_driver(CUresult result, const char* operation) {
    if (result == CUDA_SUCCESS) return;
    const char* description = nullptr;
    cuGetErrorString(result, &description);
    TORCH_CHECK(false, operation, ": ", description ? description : "CUDA driver call failed");
}

at::Tensor try_compressible_tensor(at::IntArrayRef shape, at::TensorOptions options, bool initialize) {
    int device = -1;
    const auto runtime_result = cudaGetDevice(&device);
    TORCH_CHECK(runtime_result == cudaSuccess, "Cannot identify the compression allocation GPU");
    size_t bytes = options.dtype().itemsize();
    for (const auto extent : shape) bytes *= size_t(extent);
    CUresult status;
    std::shared_ptr<lite_raster::VmmAllocation> allocation =
        lite_raster::try_compressed_allocation(device, bytes, status);
    check_driver(status, "Allocate compressible tensor");
    if (!allocation) return {};
    at::Tensor tensor = at::from_blob(reinterpret_cast<void*>(allocation->address),
                                     shape, [allocation](void*) {}, options);
    if (initialize) {
        tensor.zero_();
        const auto initialized = cudaStreamSynchronize(c10::cuda::getCurrentCUDAStream().stream());
        TORCH_CHECK(initialized == cudaSuccess, "Initialize the compressible tensor");
    }
    return tensor;
}

at::Tensor compressible_tensor(at::IntArrayRef shape, at::TensorOptions options, bool initialize) {
    const char* disable = std::getenv("LITE_RASTER_DISABLE_VMM_COMPRESSION");
    if (!disable || std::strcmp(disable, "1") != 0) {
        auto tensor = try_compressible_tensor(shape, options, initialize);
        if (tensor.defined()) return tensor;
    }
    return initialize ? at::zeros(shape, options) : at::empty(shape, options);
}
#endif
using at::Tensor;
using namespace lite_raster;
using namespace lite_raster::fast;

constexpr int kGeomExpStride = 12;
constexpr int kShExpStride = 16;

void check_cu(int status, const char* what = "") {
    TORCH_CHECK(status == cudaSuccess, "[FastRgbSession] ", what, ": ",
                cudaGetErrorString(static_cast<cudaError_t>(status)));
}

struct CapturedGraphEntry {
    uint64_t key = 0;
    uint64_t stamp = 0;
    float grad_scale = 0;
    float freq_t_thresh = 0;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    std::vector<cudaGraphNode_t> model_nodes;
    cudaGraphNode_t projection_node = nullptr;
#ifdef LITE_PARITY_PROJECT_STEP_CONTROL
    bool project_step_control = false;
    cudaKernelNodeParams projection_params{};
    SessionBuffers projection_buffers{};
#endif
    cudaGraphNode_t adam_node = nullptr;
    int adam_blocks = 0;
    cudaGraphNode_t cached_clear_node = nullptr;
    int cached_clear_blocks = 0;
    uint64_t model_revision = 0;

    void destroy() {
        if (exec) { cudaGraphExecDestroy(exec); exec = nullptr; }
        if (graph) { cudaGraphDestroy(graph); graph = nullptr; }
        key = 0;
        stamp = 0;
        model_nodes.clear();
        projection_node = nullptr;
#ifdef LITE_PARITY_PROJECT_STEP_CONTROL
        project_step_control = false;
#endif
        adam_node = nullptr;
        adam_blocks = 0;
        cached_clear_node = nullptr;
        cached_clear_blocks = 0;
    }
};

struct TimingEvent {
    cudaEvent_t event = nullptr;
    TimingEvent() { check_cu(cudaEventCreate(&event), "adam_timing_event"); }
    ~TimingEvent() { cudaEventDestroy(event); }
    TimingEvent(const TimingEvent&) = delete;
    TimingEvent& operator=(const TimingEvent&) = delete;
};

class FastRgbSessionImpl {
public:
    static constexpr int kGraphSlots = 16;
    static constexpr int kCtrlRing = 1024;

    int cap_ = 0;
    int exp_stride_ = 0;
    int moment_stride_ = 0;
    int n_ = 0;
    int num_warps_ = 3072;
    int graph_instantiations_ = 0;
    int graph_launches_ = 0;
    int graph_rebind_updates_ = 0;
    float frequency_grad_squared_ = 1e-10f;
    bool frequency_after_adam_ = false;
    bool specialize_sh_ = false;
    bool separate_clear_ = false;
    uint32_t gradient_generation_ = 0;
    bool cached_clear_ = false;
    bool early_clear_ = false;
    bool clear_before_forward_ = false;
    bool clear_beside_loss_ = false;
    bool clear_beside_forward_ = false;
    int beside_forward_clear_blocks_ = 0;
    int forward_clear_blocks_ = 0;
    bool clear_at_projection_ = false;
    bool adam_full_grid_ = false;
    bool adam_single_block_ = false;
    bool adam_sh_position_first_ = false;
    bool adam_stage_covariance_ = false;
    bool adam_group_commit_loads_ = false;
    bool adam_early_sh_moment_ = false;
    bool adam_coalesced_geometry_ = false;
    bool adam_active_grid_ = false;
    bool align_penalties_ = false;
    bool tile_order_enabled_ = false;
    bool compact_stride_ = false;
    bool compact_moment_stride_ = false;
    bool separate_projection_cameras_ = false;
    bool active_projection_grid_ = false;
    bool swap_rebind_buffers_ = false;
    bool patch_rebind_graphs_ = false;
    bool swap_rebind_stats_ = false;
    uint64_t parameter_bank_ = 0;
    uint64_t model_revision_ = 0;
    bool predict_bucket_work_ = false;
    bool prepare_compact_slots_ = false;
    bool reference_pixel_adjoint_ = false;
    int preferred_split_parts_ = 0;
    int tile_order_epoch_ = 0;
    int adam_replay_rounds_ = 0;
    int adam_replay_mode_ = 0;
    using AdamReplay = std::tuple<int, int, std::vector<float>, std::vector<float>, std::vector<std::string>, float>;
    std::map<int, AdamReplay> adam_replays_;
    Tensor workload_;
    Tensor capacity_retry_;
    int capacity_retries_ = 0;
    bool submitting_range_ = false;
    uint64_t lru_stamp_ = 0;
    std::array<CapturedGraphEntry, kGraphSlots> graph_cache_{};
#ifdef LITE_RASTER_IMAGE_PIPELINE
    std::array<CapturedGraphEntry, kGraphSlots> image_backward_graphs_{};
    bool image_forward_ = false;
    int pending_image_step_ = -1;
    Tensor image_rgb_, image_grad_;
    Tensor loss_gradient_, loss_partials_, loss_values_;
    bool image_deferred_ = false;
    bool image_projection_control_ = false;
    cudaStream_t image_torch_stream_ = nullptr;
    cudaEvent_t ev_bridge_ready_ = nullptr, ev_adjoint_ready_ = nullptr;
    int* h_image_status_ = nullptr;

#else
    static constexpr bool image_forward_ = false;
    static constexpr bool image_deferred_ = false;
    static constexpr bool image_projection_control_ = false;
#endif

    cudaStream_t main_stream_ = nullptr;
    cudaStream_t side_stream_ = nullptr;
    cudaStream_t clear_stream_ = nullptr;
    cudaEvent_t ev_fwd_done_ = nullptr;
    cudaEvent_t ev_plan_done_ = nullptr;
    cudaEvent_t ev_projection_done_ = nullptr;
    cudaEvent_t ev_reorder_done_ = nullptr;
    cudaEvent_t ev_rank_done_ = nullptr;
    cudaEvent_t ev_clear_done_ = nullptr;
    int* h_axis_counts_ = nullptr;

    StepControl* h_ctrl_ring_ = nullptr;
    StepControl* d_ctrl_ = nullptr;
    MappedPairSlots mapped_;

    // Persistent GPU parameters & Stage 4B warp-coalesced quantized state
    Tensor means_, scales_, rotations_, opacities_, sh_dc_;
    Tensor sh_rest_;
    Tensor geom_mv_, geom_exp_;
    Tensor sh_mv_, sh_exp_;
    // Scratch buffers for fixed-pointer GPU rebind + CUB Morton sort
    Tensor means_tmp_, scales_tmp_, rotations_tmp_, opacities_tmp_, sh_dc_tmp_;
    Tensor sh_rest_tmp_;
    Tensor geom_mv_tmp_, geom_exp_tmp_;
    Tensor sh_mv_tmp_, sh_exp_tmp_;
    Tensor morton_idx_a_, morton_idx_b_, morton_temp_;

    Tensor ema_scales_, ema_opacities_;
    Tensor xyz_grad_accum_, xyz_grad_accum_abs_, denom_, ever_visible_, moment_start_;
    Tensor accum_view_count_, max_eta_3ch_, eta_high_count_, eta_low_count_;
    Tensor probe_seen_, probe_high_, probe_loss_;
    Tensor probe_slots_, probe_slots_tmp_;
    int probe_slots_used_ = 0;
    // Aux rebind scratch buffers
    Tensor xyz_grad_tmp_, xyz_abs_tmp_, denom_tmp_, ever_vis_tmp_, moment_start_tmp_;
    Tensor view_cnt_tmp_, max_eta_tmp_, eta_high_tmp_, eta_low_tmp_;
    Tensor probe_seen_tmp_, probe_high_tmp_, probe_loss_tmp_;
    Tensor axis_raw_src_, axis_ov_means_, axis_ov_scales_, axis_ov_ops_, axis_counts_;
    int probe_tmp_cap_ = 0;

    struct ResLevel {
        int W = 0, H = 0;
        Tensor views;
        Tensor K;
        Tensor centers;
        std::vector<Tensor> targets_u8;
        std::vector<Tensor> freq_maps;
        Tensor tile_order;
        struct TileCache {
            int epoch = -1;
            int slot = -1;
        };
        std::vector<TileCache> tile_cache;
    };
    std::vector<ResLevel> levels_;

    // Transient & binning & rasterizer workspace tensors
    Tensor splats_, compact_geometry_, compact_color_;
    Tensor vis_bits_, vis_words_, clamp_bits_, z_view_, d_vis_counts_;
    Tensor entropy_reciprocals_;
    Tensor d_packed_, d_opacity_, d_absgrad_, freq_max_t_, gradient_epoch_;
    Tensor keys_a_, keys_b_, pair_ids_, sort_temp_, tile_ranges_;
    Tensor large_tasks_, d_pair_count_, d_large_count_, d_overflow_;
    Tensor bucket_plan_, tile_bucket_off_, bucket_to_tile_, bucket_order_;
    Tensor parallel_plan_scratch_;
    Tensor split_tile_list_, split_first_, split_ready_, split_exit_, split_last_;
    Tensor split_work_counter_;
    Tensor work_counter_, n_contrib_, max_contrib_, checkpoints_, out_px2_, dL_dpx2_;

    static constexpr int kMaxLevels = 8;  // The graph key reserves three bits for the level.
    const int max_views_;
    const int max_width_;
    const int max_height_;
    bool allow_pair_growth_ = false;
    int pair_cap_ = 0;
    int large_cap_ = 262144;
    int max_tiles_ = 0;
    int max_buckets_ = 0;
    int max_splits_ = 512;
    int split_workers_ = 0;
    int max_pixels_ = 0;

    static int round_capacity(int capacity) {
        TORCH_CHECK(capacity > 0 && capacity <= INT32_MAX / kMaxViews - 31,
                    "Invalid Gaussian capacity");
        return ((capacity + 31) / 32) * 32;
    }

    FastRgbSessionImpl(int capacity, int max_W, int max_H, int init_pair_cap, int max_views)
        : cap_(round_capacity(capacity)), exp_stride_(cap_ / 32), moment_stride_(cap_),
          max_views_(max_views), max_width_(max_W), max_height_(max_H) {
        TORCH_CHECK(max_views == 4 || max_views == kMaxViews, "Expected capacity for 4 or 8 views");
        TORCH_CHECK(max_W > 0 && max_H > 0 && int64_t(max_W) * max_H <= INT32_MAX / (3 * kMaxViews),
                    "Invalid maximum image dimensions");
        TORCH_CHECK(init_pair_cap > 0, "Initial intersection capacity must be positive");
        c10::cuda::CUDAGuard guard(at::Device(at::kCUDA, 0));
        int least_prio = 0, greatest_prio = 0;
        cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
        check_cu(cudaStreamCreateWithPriority(&main_stream_, cudaStreamNonBlocking, greatest_prio), "main_stream");
        check_cu(cudaStreamCreateWithPriority(&side_stream_, cudaStreamNonBlocking, least_prio), "side_stream");
        check_cu(cudaEventCreateWithFlags(&ev_fwd_done_, cudaEventDisableTiming), "ev_fwd");
        check_cu(cudaEventCreateWithFlags(&ev_plan_done_, cudaEventDisableTiming), "ev_plan");
        check_cu(cudaEventCreateWithFlags(&ev_projection_done_, cudaEventDisableTiming), "ev_projection");
        check_cu(cudaEventCreateWithFlags(&ev_reorder_done_, cudaEventDisableTiming), "ev_reorder");
        check_cu(cudaHostAlloc(reinterpret_cast<void**>(&h_axis_counts_), 2 * sizeof(int), cudaHostAllocDefault), "h_axis");
        num_warps_ = px2_backward_optimal_warps();
        check_cu(cudaHostAlloc(reinterpret_cast<void**>(&h_ctrl_ring_),
                               kCtrlRing * sizeof(StepControl), cudaHostAllocDefault), "h_ctrl_ring");
        check_cu(cudaMalloc(reinterpret_cast<void**>(&d_ctrl_), sizeof(StepControl)), "d_ctrl");
        mapped_.init();

        auto opts = at::TensorOptions().device(at::kCUDA).dtype(at::kFloat);
        means_ = at::zeros({cap_, 3}, opts);
        scales_ = at::zeros({cap_, 3}, opts);
        rotations_ = at::zeros({cap_, 4}, opts);
        opacities_ = at::zeros({cap_}, opts);
        sh_dc_ = at::zeros({cap_, 3}, opts);

        sh_rest_ = at::zeros({exp_stride_, sizeof(ShRestBlock)}, opts.dtype(at::kByte));

        const int16_t init_ep = static_cast<int16_t>(
            static_cast<uint16_t>(static_cast<uint8_t>(int8_t(-126)))
            | (static_cast<uint16_t>(static_cast<uint8_t>(int8_t(-126))) << 8));
        geom_mv_ = at::zeros({kGeomChannels, cap_}, opts.dtype(at::kShort));
        geom_exp_ = at::full({exp_stride_, kGeomExpStride}, init_ep, opts.dtype(at::kShort));
        sh_mv_ = at::zeros({exp_stride_, kShPlanes, kShBlockSize}, opts.dtype(at::kInt));
        if (fast_sh_moment_exponent_bytes() == 4)
            sh_exp_ = at::full({exp_stride_, kShExpStride}, int32_t(0x82828282u), opts.dtype(at::kInt));
        else
            sh_exp_ = at::full({exp_stride_, kShExpStride}, init_ep, opts.dtype(at::kShort));

        means_tmp_ = at::empty_like(means_);
        scales_tmp_ = at::empty_like(scales_);
        rotations_tmp_ = at::empty_like(rotations_);
        opacities_tmp_ = at::empty_like(opacities_);
        sh_dc_tmp_ = at::empty_like(sh_dc_);
        sh_rest_tmp_ = at::zeros_like(sh_rest_);
        geom_mv_tmp_ = at::empty_like(geom_mv_);
        geom_exp_tmp_ = at::empty_like(geom_exp_);
        sh_mv_tmp_ = at::empty_like(sh_mv_);
        sh_exp_tmp_ = at::empty_like(sh_exp_);
        morton_idx_a_ = at::empty({cap_}, opts.dtype(at::kInt));
        morton_idx_b_ = at::empty({cap_}, opts.dtype(at::kInt));
        size_t mbytes = 0;
        check_cu(fast_morton_sort_indices(nullptr, cap_, nullptr, &mbytes,
                                          nullptr, nullptr, nullptr, nullptr, nullptr), "morton_bytes");
        morton_temp_ = at::empty({static_cast<int64_t>(mbytes)}, opts.dtype(at::kByte));

        ema_scales_ = at::zeros({cap_, 3}, opts);
        ema_opacities_ = at::zeros({cap_}, opts);

        xyz_grad_accum_ = at::zeros({cap_}, opts);
        xyz_grad_accum_abs_ = at::zeros({cap_}, opts);
        denom_ = at::zeros({cap_}, opts.dtype(at::kInt));
        ever_visible_ = at::zeros({cap_}, opts.dtype(at::kByte));
        xyz_grad_tmp_ = at::empty({cap_}, opts);
        xyz_abs_tmp_ = at::empty({cap_}, opts);
        denom_tmp_ = at::empty({cap_}, opts.dtype(at::kInt));
        ever_vis_tmp_ = at::empty({cap_}, opts.dtype(at::kByte));
        moment_start_ = at::zeros({cap_}, opts.dtype(at::kInt));
        accum_view_count_ = at::zeros({cap_}, opts);
        max_eta_3ch_ = at::zeros({cap_, 3}, opts);
        eta_high_count_ = at::zeros({cap_}, opts);
        eta_low_count_ = at::zeros({cap_}, opts);
        probe_seen_ = at::zeros({cap_, 27}, opts.dtype(at::kShort));
        probe_high_ = at::zeros({cap_, 27}, opts.dtype(at::kShort));
        probe_loss_ = at::zeros({cap_, 27}, opts);
#ifdef LITE_PARITY_STABLE_PROBE_SLOTS
        probe_slots_ = at::arange(cap_, opts.dtype(at::kInt));
        probe_slots_tmp_ = at::empty_like(probe_slots_);
#endif

        moment_start_tmp_ = at::empty({cap_}, opts.dtype(at::kInt));
        view_cnt_tmp_ = at::empty({cap_}, opts);
        max_eta_tmp_ = at::empty({cap_, 3}, opts);
        eta_high_tmp_ = at::empty({cap_}, opts);
        eta_low_tmp_ = at::empty({cap_}, opts);
        probe_tmp_cap_ = std::min(cap_, 1600000);
        probe_seen_tmp_ = at::empty({probe_tmp_cap_, 27}, opts.dtype(at::kShort));
        probe_high_tmp_ = at::empty({probe_tmp_cap_, 27}, opts.dtype(at::kShort));
        probe_loss_tmp_ = at::empty({probe_tmp_cap_, 27}, opts);
        axis_raw_src_ = at::empty({int64_t(cap_) * 2}, opts.dtype(at::kInt));
        axis_ov_means_ = at::empty({cap_, 3}, opts);
        axis_ov_scales_ = at::empty({cap_, 3}, opts);
        axis_ov_ops_ = at::empty({cap_}, opts);
        axis_counts_ = at::zeros({2}, opts.dtype(at::kInt));

        splats_ = at::empty({int64_t(max_views_) * cap_ * 8}, opts.dtype(at::kInt));
        vis_bits_ = at::zeros({cap_}, opts.dtype(at::kByte));
        clamp_bits_ = at::zeros({int64_t(max_views_) * cap_}, opts.dtype(at::kByte));
        z_view_ = at::empty({int64_t(max_views_) * cap_}, opts);
        d_vis_counts_ = at::zeros({kMaxViews}, opts.dtype(at::kInt));
#ifdef LITE_PARITY_COMPRESS_PROJECTED_GRADIENTS
        d_packed_ = compressible_tensor({int64_t(max_views_) * cap_, 8}, opts, true);
#else
        d_packed_ = at::zeros({int64_t(max_views_) * cap_, 8}, opts);
#endif
        d_opacity_ = at::zeros({cap_}, opts);
#ifdef LITE_PARITY_COMPRESS_PROJECTED_GRADIENTS
        d_absgrad_ = compressible_tensor({int64_t(max_views_) * cap_, 2}, opts, true);
#else
        d_absgrad_ = at::zeros({int64_t(max_views_) * cap_, 2}, opts);
#endif
        freq_max_t_ = at::zeros({int64_t(max_views_) * cap_}, opts);

        large_tasks_ = at::empty({large_cap_ * 12}, opts.dtype(at::kInt));
        d_pair_count_ = at::zeros({1}, opts.dtype(at::kInt));
        d_large_count_ = at::zeros({1}, opts.dtype(at::kInt));
        d_overflow_ = at::zeros({1}, opts.dtype(at::kInt));
        bucket_plan_ = at::zeros({int64_t(sizeof(px2::BucketPlan) / 4)}, opts.dtype(at::kInt));
        bucket_order_ = at::empty({8192}, opts.dtype(at::kInt));
        split_tile_list_ = at::empty({max_splits_}, opts.dtype(at::kInt));
        split_ready_ = at::zeros({max_splits_}, opts.dtype(at::kInt));
        split_exit_ = at::empty({max_splits_ * px2::kTilePixels, 2}, opts.dtype(at::kInt));
        split_last_ = at::empty({max_splits_ * px2::kTilePixels}, opts.dtype(at::kInt));
        work_counter_ = at::zeros({1}, opts.dtype(at::kInt));

        const int tw = (max_W + px2::kTileW - 1) / px2::kTileW;
        const int th = (max_H + px2::kTileH - 1) / px2::kTileH;
        max_tiles_ = std::max(32768, max_views_ * tw * th + 64);
        tile_ranges_ = at::empty({max_tiles_, 2}, opts.dtype(at::kInt));
        tile_bucket_off_ = at::empty({max_tiles_ + 1}, opts.dtype(at::kInt));
        split_first_ = at::empty({max_tiles_}, opts.dtype(at::kInt));
        max_contrib_ = at::empty({max_tiles_}, opts.dtype(at::kInt));

        const int px2_h = px2::px2_rows(max_H);
        max_pixels_ = px2_h * max_W;
        out_px2_ = at::empty({max_views_, 3, px2_h, max_W, 2}, opts.dtype(at::kHalf));
        dL_dpx2_ = at::empty({max_views_, 3, px2_h, max_W, 2}, opts.dtype(at::kHalf));
        n_contrib_ = at::empty({max_views_, 2 * max_pixels_}, opts.dtype(at::kInt));

        ensure_pair_capacity(std::max(init_pair_cap, cap_));
    }

    ~FastRgbSessionImpl() {
#ifdef LITE_RASTER_IMAGE_PIPELINE
        if (image_deferred_) cudaStreamSynchronize(image_torch_stream_);
#endif
#ifdef LITE_PARITY_COMPRESSIBLE_TENSORS
        // These mapped tensors are outside the Torch CUDA allocator.
        if (main_stream_) cudaStreamSynchronize(main_stream_);
        if (side_stream_) cudaStreamSynchronize(side_stream_);
        if (clear_stream_) cudaStreamSynchronize(clear_stream_);
#endif
        for (auto& e : graph_cache_) e.destroy();
#ifdef LITE_RASTER_IMAGE_PIPELINE
        for (auto& e : image_backward_graphs_) e.destroy();
#endif
        if (d_ctrl_) cudaFree(d_ctrl_);
        if (h_ctrl_ring_) cudaFreeHost(h_ctrl_ring_);
        if (h_axis_counts_) cudaFreeHost(h_axis_counts_);
#ifdef LITE_RASTER_IMAGE_PIPELINE
        if (h_image_status_) cudaFreeHost(h_image_status_);
        if (ev_bridge_ready_) cudaEventDestroy(ev_bridge_ready_);
        if (ev_adjoint_ready_) cudaEventDestroy(ev_adjoint_ready_);
#endif
        if (ev_fwd_done_) cudaEventDestroy(ev_fwd_done_);
        if (ev_plan_done_) cudaEventDestroy(ev_plan_done_);
        if (ev_projection_done_) cudaEventDestroy(ev_projection_done_);
        if (ev_reorder_done_) cudaEventDestroy(ev_reorder_done_);
        if (ev_rank_done_) cudaEventDestroy(ev_rank_done_);
        if (ev_clear_done_) cudaEventDestroy(ev_clear_done_);
        if (clear_stream_) cudaStreamDestroy(clear_stream_);
        if (side_stream_) cudaStreamDestroy(side_stream_);
        if (main_stream_) cudaStreamDestroy(main_stream_);
    }

    void warmup() {
        check_cu(quantized_sort_warmup(), "warmup_sort");
        check_cu(fast_warmup_kernels(), "warmup");
        if (tile_order_enabled_) check_cu(px2_warmup_tile_order(), "warmup_tile_order");
    }

    void clear_graphs() {
        for (auto& e : graph_cache_) e.destroy();
#ifdef LITE_RASTER_IMAGE_PIPELINE
        for (auto& e : image_backward_graphs_) e.destroy();
#endif
    }

    void ensure_pair_capacity(int need_pairs) {
        TORCH_CHECK(need_pairs <= INT32_MAX - 2097152, "Intersection capacity exceeds the supported range");
        if (need_pairs <= pair_cap_) return;
        int cap = std::max(1048576, pair_cap_);
        while (cap < need_pairs) cap = (cap < 4194304) ? (cap * 2) : (cap + 2097152);
        auto opts = means_.options();
        keys_a_ = at::empty({cap}, opts.dtype(at::kLong));
        keys_b_ = at::empty({cap}, opts.dtype(at::kLong));
        pair_ids_ = at::empty({cap}, opts.dtype(at::kInt));
        size_t sbytes = 0;
        check_cu(quantized_sort_24bit(nullptr, &sbytes, nullptr, nullptr, nullptr, cap, nullptr), "sort_bytes");
        sort_temp_ = at::zeros({static_cast<int64_t>(sbytes)}, opts.dtype(at::kByte));
        pair_cap_ = cap;

        const int need_buckets = max_tiles_ + cap / 16 + 4096;
        if (need_buckets > max_buckets_) {
            max_buckets_ = std::max(need_buckets, std::max(131072, max_buckets_ + max_buckets_ / 2));
            bucket_to_tile_ = at::empty({max_buckets_}, opts.dtype(at::kInt));
            checkpoints_ = at::empty({int64_t(max_buckets_) * px2::kTilePixels, 2}, opts.dtype(at::kInt));
        }
        clear_graphs();
    }

    int capacity() const { return cap_; }

    void ensure_gaussian_capacity(int min_cap) {
        if (min_cap <= cap_) return;
        const int64_t max_cap = (int64_t(INT32_MAX) / kMaxViews - 31) & ~int64_t(31);
        TORCH_CHECK(min_cap <= max_cap, "Gaussian capacity exceeds supported range");
        int64_t target = cap_;
        while (target < min_cap) {
            const int64_t next = (target < 2097152) ? (target * 2) : (target + target / 2);
            target = (next > target) ? std::min(next, max_cap) : max_cap;
        }
        const int new_cap = round_capacity(static_cast<int>(target));
        const int new_exp_stride = new_cap / 32;
        const int old_exp_blocks = (n_ > 0) ? sh_block_count(n_) : 0;
        const int next_moment_stride = compact_moment_stride_ ? moment_stride_ : new_cap;
        const int probe_used = probe_slots_.defined() ? probe_slots_used_ : n_;

        c10::cuda::CUDAGuard guard(means_.device());
        cudaStream_t st = c10::cuda::getCurrentCUDAStream();
        if (main_stream_) check_cu(cudaStreamSynchronize(main_stream_), "grow_sync_main");
        if (side_stream_) check_cu(cudaStreamSynchronize(side_stream_), "grow_sync_side");
        if (clear_stream_) check_cu(cudaStreamSynchronize(clear_stream_), "grow_sync_clear");
#ifdef LITE_RASTER_IMAGE_PIPELINE
        if (image_deferred_ && image_torch_stream_) check_cu(cudaStreamSynchronize(image_torch_stream_), "grow_sync_img");
#endif
        check_cu(cudaStreamSynchronize(st), "grow_sync_torch");
        clear_graphs();

        auto opts = means_.options();
        auto ema_opts = opts.dtype(ema_scales_.scalar_type());
        const int16_t init_ep = static_cast<int16_t>(
            static_cast<uint16_t>(static_cast<uint8_t>(int8_t(-126)))
            | (static_cast<uint16_t>(static_cast<uint8_t>(int8_t(-126))) << 8));

        auto grow_rows = [&](Tensor& t, std::initializer_list<int64_t> shape, int64_t keep_rows,
                             c10::TensorOptions t_opts) {
            Tensor next = at::zeros(shape, t_opts);
            if (keep_rows > 0) next.narrow(0, 0, keep_rows).copy_(t.narrow(0, 0, keep_rows));
            t = std::move(next);
        };
        auto grow_full = [&](Tensor& t, std::initializer_list<int64_t> shape, const at::Scalar& fill,
                             int64_t keep_rows, c10::TensorOptions t_opts) {
            Tensor next = at::full(shape, fill, t_opts);
            if (keep_rows > 0) next.narrow(0, 0, keep_rows).copy_(t.narrow(0, 0, keep_rows));
            t = std::move(next);
        };

        // Release transient scratch buffers first to minimize peak VRAM during reallocation.
        means_tmp_ = Tensor();
        scales_tmp_ = Tensor();
        rotations_tmp_ = Tensor();
        opacities_tmp_ = Tensor();
        sh_dc_tmp_ = Tensor();
        sh_rest_tmp_ = Tensor();
        geom_mv_tmp_ = Tensor();
        geom_exp_tmp_ = Tensor();
        sh_mv_tmp_ = Tensor();
        sh_exp_tmp_ = Tensor();
        morton_idx_a_ = Tensor();
        morton_idx_b_ = Tensor();
        morton_temp_ = Tensor();
        xyz_grad_tmp_ = Tensor();
        xyz_abs_tmp_ = Tensor();
        denom_tmp_ = Tensor();
        ever_vis_tmp_ = Tensor();
        moment_start_tmp_ = Tensor();
        view_cnt_tmp_ = Tensor();
        max_eta_tmp_ = Tensor();
        eta_high_tmp_ = Tensor();
        eta_low_tmp_ = Tensor();
        probe_seen_tmp_ = Tensor();
        probe_high_tmp_ = Tensor();
        probe_loss_tmp_ = Tensor();
        probe_slots_tmp_ = Tensor();
        axis_raw_src_ = Tensor();
        axis_ov_means_ = Tensor();
        axis_ov_scales_ = Tensor();
        axis_ov_ops_ = Tensor();
        splats_ = Tensor();
        vis_bits_ = Tensor();
        clamp_bits_ = Tensor();
        z_view_ = Tensor();
        d_packed_ = Tensor();
        d_opacity_ = Tensor();
        d_absgrad_ = Tensor();
        freq_max_t_ = Tensor();
        const bool had_vis_words = vis_words_.defined();
        const bool had_grad_epoch = gradient_epoch_.defined();
        const bool had_compact_geom = compact_geometry_.defined();
        const bool had_compact_color = compact_color_.defined();
        vis_words_ = Tensor();
        gradient_epoch_ = Tensor();
        compact_geometry_ = Tensor();
        compact_color_ = Tensor();

        // Grow and preserve live parameters, moments, EMA, and stats one tensor at a time.
        grow_rows(means_, {new_cap, 3}, n_, opts);
        grow_rows(scales_, {new_cap, 3}, n_, opts);
        grow_rows(rotations_, {new_cap, 4}, n_, opts);
        grow_rows(opacities_, {new_cap}, n_, opts);
        grow_rows(sh_dc_, {new_cap, 3}, n_, opts);
        grow_rows(sh_rest_, {new_exp_stride, sizeof(ShRestBlock)}, old_exp_blocks, opts.dtype(at::kByte));

        {
            Tensor next_gmv = at::zeros({kGeomChannels, new_cap}, opts.dtype(at::kShort));
            if (n_ > 0) {
                if (compact_moment_stride_) {
                    const size_t bytes = size_t(kGeomChannels) * size_t(moment_stride_) * sizeof(int16_t);
                    check_cu(cudaMemcpyAsync(next_gmv.data_ptr<int16_t>(), geom_mv_.data_ptr<int16_t>(),
                                             bytes, cudaMemcpyDeviceToDevice, st), "grow_gmv_compact");
                } else {
                    for (int ch = 0; ch < kGeomChannels; ++ch) {
                        check_cu(cudaMemcpyAsync(
                            next_gmv.data_ptr<int16_t>() + int64_t(ch) * next_moment_stride,
                            geom_mv_.data_ptr<int16_t>() + int64_t(ch) * moment_stride_,
                            size_t(n_) * sizeof(int16_t), cudaMemcpyDeviceToDevice, st), "grow_gmv");
                    }
                }
            }
            geom_mv_ = std::move(next_gmv);
        }
        grow_full(geom_exp_, {new_exp_stride, kGeomExpStride}, init_ep, old_exp_blocks, opts.dtype(at::kShort));
        grow_rows(sh_mv_, {new_exp_stride, kShPlanes, kShBlockSize}, old_exp_blocks, opts.dtype(at::kInt));
        if (fast_sh_moment_exponent_bytes() == 4) {
            grow_full(sh_exp_, {new_exp_stride, kShExpStride}, int32_t(0x82828282u), old_exp_blocks, opts.dtype(at::kInt));
        } else {
            grow_full(sh_exp_, {new_exp_stride, kShExpStride}, init_ep, old_exp_blocks, opts.dtype(at::kShort));
        }

        grow_rows(ema_scales_, {new_cap, 3}, n_, ema_opts);
        grow_rows(ema_opacities_, {new_cap}, n_, ema_opts);
        grow_rows(xyz_grad_accum_, {new_cap}, n_, opts);
        grow_rows(xyz_grad_accum_abs_, {new_cap}, n_, opts);
        grow_rows(denom_, {new_cap}, n_, opts.dtype(at::kInt));
        grow_rows(ever_visible_, {new_cap}, n_, opts.dtype(at::kByte));
        grow_rows(moment_start_, {new_cap}, n_, opts.dtype(at::kInt));
        grow_rows(accum_view_count_, {new_cap}, n_, opts);
        grow_rows(max_eta_3ch_, {new_cap, 3}, n_, opts);
        grow_rows(eta_high_count_, {new_cap}, n_, opts);
        grow_rows(eta_low_count_, {new_cap}, n_, opts);
        grow_rows(probe_seen_, {new_cap, 27}, probe_used, opts.dtype(at::kShort));
        grow_rows(probe_high_, {new_cap, 27}, probe_used, opts.dtype(at::kShort));
        grow_rows(probe_loss_, {new_cap, 27}, probe_used, opts);
        if (probe_slots_.defined()) {
            Tensor next_slots = at::arange(new_cap, probe_slots_.options());
            if (n_ > 0) next_slots.narrow(0, 0, n_).copy_(probe_slots_.narrow(0, 0, n_));
            probe_slots_ = std::move(next_slots);
            probe_slots_tmp_ = at::empty_like(probe_slots_);
        }

        // Reallocate transient scratch & rasterizer workspace buffers at new_cap.
        means_tmp_ = at::empty_like(means_);
        scales_tmp_ = at::empty_like(scales_);
        rotations_tmp_ = at::empty_like(rotations_);
        opacities_tmp_ = at::empty_like(opacities_);
        sh_dc_tmp_ = at::empty_like(sh_dc_);
        sh_rest_tmp_ = at::zeros_like(sh_rest_);
        geom_mv_tmp_ = at::empty_like(geom_mv_);
        geom_exp_tmp_ = at::empty_like(geom_exp_);
        sh_mv_tmp_ = at::empty_like(sh_mv_);
        sh_exp_tmp_ = at::empty_like(sh_exp_);
        morton_idx_a_ = at::empty({new_cap}, opts.dtype(at::kInt));
        morton_idx_b_ = at::empty({new_cap}, opts.dtype(at::kInt));
        size_t mbytes = 0;
        check_cu(fast_morton_sort_indices(nullptr, new_cap, nullptr, &mbytes,
                                          nullptr, nullptr, nullptr, nullptr, nullptr), "morton_bytes");
        morton_temp_ = at::empty({static_cast<int64_t>(mbytes)}, opts.dtype(at::kByte));

        xyz_grad_tmp_ = at::empty({new_cap}, opts);
        xyz_abs_tmp_ = at::empty({new_cap}, opts);
        denom_tmp_ = at::empty({new_cap}, opts.dtype(at::kInt));
        ever_vis_tmp_ = at::empty({new_cap}, opts.dtype(at::kByte));
        moment_start_tmp_ = at::empty({new_cap}, opts.dtype(at::kInt));
        view_cnt_tmp_ = at::empty({new_cap}, opts);
        max_eta_tmp_ = at::empty({new_cap, 3}, opts);
        eta_high_tmp_ = at::empty({new_cap}, opts);
        eta_low_tmp_ = at::empty({new_cap}, opts);
        probe_tmp_cap_ = swap_rebind_stats_ ? new_cap : std::min(new_cap, 1600000);
        probe_seen_tmp_ = at::empty({probe_tmp_cap_, 27}, opts.dtype(at::kShort));
        probe_high_tmp_ = at::empty({probe_tmp_cap_, 27}, opts.dtype(at::kShort));
        probe_loss_tmp_ = at::empty({probe_tmp_cap_, 27}, opts);
        axis_raw_src_ = at::empty({int64_t(new_cap) * 2}, opts.dtype(at::kInt));
        axis_ov_means_ = at::empty({new_cap, 3}, opts);
        axis_ov_scales_ = at::empty({new_cap, 3}, opts);
        axis_ov_ops_ = at::empty({new_cap}, opts);

        splats_ = at::empty({int64_t(max_views_) * new_cap * 8}, opts.dtype(at::kInt));
        vis_bits_ = at::zeros({new_cap}, opts.dtype(at::kByte));
        clamp_bits_ = at::zeros({int64_t(max_views_) * new_cap}, opts.dtype(at::kByte));
        z_view_ = at::empty({int64_t(max_views_) * new_cap}, opts);
#ifdef LITE_PARITY_COMPRESS_PROJECTED_GRADIENTS
        d_packed_ = compressible_tensor({int64_t(max_views_) * new_cap, 8}, opts, true);
#else
        d_packed_ = at::zeros({int64_t(max_views_) * new_cap, 8}, opts);
#endif
        d_opacity_ = at::zeros({new_cap}, opts);
#ifdef LITE_PARITY_COMPRESS_PROJECTED_GRADIENTS
        d_absgrad_ = compressible_tensor({int64_t(max_views_) * new_cap, 2}, opts, true);
#else
        d_absgrad_ = at::zeros({int64_t(max_views_) * new_cap, 2}, opts);
#endif
        freq_max_t_ = at::zeros({int64_t(max_views_) * new_cap}, opts);
        if (had_vis_words) vis_words_ = at::empty({max_views_, new_exp_stride}, opts.dtype(at::kInt));
        if (had_grad_epoch) gradient_epoch_ = at::zeros({int64_t(max_views_) * new_cap}, opts.dtype(at::kInt));
        if (had_compact_geom) compact_geometry_ = at::empty({int64_t(max_views_) * new_cap, 4}, opts.dtype(at::kInt));
        if (had_compact_color) compact_color_ = at::empty({int64_t(max_views_) * new_cap, 2}, opts.dtype(at::kInt));

        cap_ = new_cap;
        exp_stride_ = new_exp_stride;
        moment_stride_ = next_moment_stride;
        parameter_bank_ ^= 1;
        ++model_revision_;
        ensure_pair_capacity(std::max(pair_cap_, new_cap));
        check_cu(cudaStreamSynchronize(st), "grow_sync_end");
    }

    void load_init(const Tensor& means, const Tensor& scales, const Tensor& rotations,
                   const Tensor& opacities, const Tensor& sh_dc, const Tensor& sh_rest) {
        const int64_t count = means.size(0);
        TORCH_CHECK(count > 0 && count <= INT32_MAX / kMaxViews - 31, "Initial Gaussian count outside supported range");
        if (count > cap_) ensure_gaussian_capacity(static_cast<int>(count));
        TORCH_CHECK(means.sizes() == at::IntArrayRef({count, 3})
                    && scales.sizes() == at::IntArrayRef({count, 3})
                    && rotations.sizes() == at::IntArrayRef({count, 4})
                    && opacities.numel() == count && sh_dc.numel() == 3 * count
                    && sh_rest.numel() == 45 * count, "Invalid initial model tensor shapes");
        n_ = static_cast<int>(count);
        moment_stride_ = moment_stride_for(n_);
        means_.narrow(0, 0, n_).copy_(means.to(at::kFloat));
        scales_.narrow(0, 0, n_).copy_(scales.to(at::kFloat));
        rotations_.narrow(0, 0, n_).copy_(rotations.to(at::kFloat));
        opacities_.narrow(0, 0, n_).copy_(opacities.reshape({n_}).to(at::kFloat));
        sh_dc_.narrow(0, 0, n_).copy_(sh_dc.reshape({n_, 3}).to(at::kFloat));

        auto rest_gpu = sh_rest.reshape({n_, 45}).to(at::kCUDA, at::kFloat).contiguous();
        cudaStream_t st = c10::cuda::getCurrentCUDAStream();
        check_cu(fast_quantize_sh_rest_init(
            rest_gpu.data_ptr<float>(),
            reinterpret_cast<ShRestBlock*>(sh_rest_.data_ptr()),
            n_, st), "quant_sh_init");
        clear_moments(n_);
        if (probe_slots_.defined()) {
            reset_probe_mapping(n_);
            clear_probe_rows(0, n_, st);
        }
    }

    int add_level(int W, int H, const Tensor& views, const Tensor& K, const Tensor& centers,
                  const std::vector<Tensor>& targets_u8, const std::vector<Tensor>& freq_maps) {
        TORCH_CHECK(levels_.size() < kMaxLevels, "FastRgbSession supports at most ", kMaxLevels, " image levels");
        TORCH_CHECK(W > 0 && W <= max_width_ && H > 0 && H <= max_height_,
                    "Image level exceeds the session dimensions");
        TORCH_CHECK(views.dim() == 3 && views.size(1) == 4 && views.size(2) == 4,
                    "World-to-camera transforms must have shape [N, 4, 4]");
        const int64_t n_cameras = views.size(0);
        TORCH_CHECK(K.sizes() == at::IntArrayRef({n_cameras, 3, 3})
                    && centers.sizes() == at::IntArrayRef({n_cameras, 3}),
                    "Intrinsics and camera centers must have shapes [N, 3, 3] and [N, 3]");
        TORCH_CHECK(targets_u8.empty() || targets_u8.size() == n_cameras,
                    "Expected one RGB target per camera");
        TORCH_CHECK(freq_maps.empty() || freq_maps.size() == n_cameras,
                    "Expected one frequency map per camera");
        for (const auto& target : targets_u8)
            TORCH_CHECK(target.sizes() == at::IntArrayRef({3, H, W}), "Expected CHW RGB targets");
        for (const auto& map : freq_maps)
            TORCH_CHECK(map.sizes() == at::IntArrayRef({H, W}), "Frequency maps must match the image dimensions");

        ResLevel lv;
        lv.W = W; lv.H = H;
        lv.views = views.to(at::kCUDA, at::kFloat).contiguous();
        lv.K = K.to(at::kCUDA, at::kFloat).contiguous();
        lv.centers = centers.to(at::kCUDA, at::kFloat).contiguous();
        for (const auto& t : targets_u8) lv.targets_u8.push_back(t.to(at::kCUDA, at::kByte).contiguous());
        for (const auto& f : freq_maps) lv.freq_maps.push_back(f.to(at::kCUDA, at::kHalf).contiguous());
        if (tile_order_enabled_) {
            const int plane = ((W + px2::kTileW - 1) / px2::kTileW) * ((H + px2::kTileH - 1) / px2::kTileH);
            TORCH_CHECK(plane <= 8192 && int64_t(2) * views.size(0) * plane <= INT32_MAX,
                        "Resolution or camera count exceeds the tile order cache limit");
            lv.tile_order = at::empty({views.size(0), 2, plane}, means_.options().dtype(at::kInt));
            lv.tile_cache.resize(views.size(0));
        }
        int id = static_cast<int>(levels_.size());
        levels_.push_back(std::move(lv));
        return id;
    }

    SessionBuffers make_buffers(int level_id) const {
        const auto& lv = levels_.at(level_id);
        SessionBuffers b{};
        b.cap = cap_;
        b.exp_stride = exp_stride_;
        b.moment_stride = moment_stride_;
        b.clear_gradients_at_projection = clear_at_projection_;
        b.means = means_.data_ptr<float>();
        b.scales = scales_.data_ptr<float>();
        b.rotations = rotations_.data_ptr<float>();
        b.opacities = opacities_.data_ptr<float>();
        b.sh_dc = sh_dc_.data_ptr<float>();
        b.sh_rest = reinterpret_cast<ShRestBlock*>(sh_rest_.data_ptr());
        b.geom_mv = reinterpret_cast<uint16_t*>(geom_mv_.data_ptr<int16_t>());
        b.geom_exp = reinterpret_cast<uint16_t*>(geom_exp_.data_ptr<int16_t>());
        b.sh_mv = reinterpret_cast<ShMomentBlock*>(sh_mv_.data_ptr());
        b.sh_exp = sh_exp_.data_ptr();
        b.ema_scales = ema_scales_.data_ptr();
        b.ema_opacities = ema_opacities_.data_ptr();
        b.half_ema = ema_scales_.scalar_type() == at::kHalf;
        b.xyz_grad_accum = xyz_grad_accum_.data_ptr<float>();
        b.xyz_grad_accum_abs = xyz_grad_accum_abs_.data_ptr<float>();
        b.denom = denom_.data_ptr<int32_t>();
        b.ever_visible = ever_visible_.data_ptr<uint8_t>();
        b.moment_start = moment_start_.data_ptr<int32_t>();
        b.accum_view_count = accum_view_count_.data_ptr<float>();
        b.max_eta_3ch = max_eta_3ch_.data_ptr<float>();
        b.eta_high_count = eta_high_count_.data_ptr<float>();
        b.eta_low_count = eta_low_count_.data_ptr<float>();
        b.probe_seen = reinterpret_cast<uint16_t*>(probe_seen_.data_ptr<int16_t>());
        b.probe_high = reinterpret_cast<uint16_t*>(probe_high_.data_ptr<int16_t>());
        b.probe_loss = probe_loss_.data_ptr<float>();
        b.probe_slots = probe_slots_.defined() ? probe_slots_.data_ptr<int32_t>() : nullptr;
        b.all_views = lv.views.data_ptr<float>();
        b.all_K = lv.K.data_ptr<float>();
        b.all_centers = lv.centers.data_ptr<float>();
        b.splats = reinterpret_cast<px2::Px2Splat*>(splats_.data_ptr<int>());
        if (compact_geometry_.defined()) {
            b.compact_geometry = reinterpret_cast<px2::Px2CompactGeometry*>(compact_geometry_.data_ptr<int>());
            b.compact_color = reinterpret_cast<px2::Px2CompactColor*>(compact_color_.data_ptr<int>());
        }
        b.vis_bits = vis_bits_.data_ptr<uint8_t>();
        b.vis_words = vis_words_.defined() ? reinterpret_cast<uint32_t*>(vis_words_.data_ptr<int>()) : nullptr;
        b.separate_projection_cameras = separate_projection_cameras_;
        b.clamp_bits = clamp_bits_.data_ptr<uint8_t>();
        b.z_view = z_view_.data_ptr<float>();
        b.d_vis_counts = d_vis_counts_.data_ptr<int>();
        b.entropy_reciprocals = entropy_reciprocals_.defined() ? entropy_reciprocals_.data_ptr<float>() : nullptr;
        b.d_packed = reinterpret_cast<px2::ProjectedGradRecord*>(d_packed_.data_ptr<float>());
        b.gradient_epoch = gradient_epoch_.defined() ? reinterpret_cast<uint32_t*>(gradient_epoch_.data_ptr<int>()) : nullptr;
        b.d_opacity = d_opacity_.data_ptr<float>();
        b.d_absgrad = d_absgrad_.data_ptr<float>();
        b.freq_max_t = freq_max_t_.data_ptr<float>();
        b.keys_a = reinterpret_cast<uint64_t*>(keys_a_.data_ptr<int64_t>());
        b.keys_b = reinterpret_cast<uint64_t*>(keys_b_.data_ptr<int64_t>());
        b.pair_ids = pair_ids_.data_ptr<int>();
        b.tile_ranges = reinterpret_cast<uint2*>(tile_ranges_.data_ptr<int>());
        b.offsets_scratch = nullptr;
        b.large_tasks = large_tasks_.data_ptr();
        b.d_pair_count = d_pair_count_.data_ptr<int>();
        b.d_large_count = d_large_count_.data_ptr<int>();
        b.d_overflow = reinterpret_cast<uint32_t*>(d_overflow_.data_ptr<int>());
        b.capacity_retry = capacity_retry_.defined() ? capacity_retry_.data_ptr<int>() : nullptr;
        b.pair_cap = pair_cap_;
        b.large_cap = large_cap_;
        b.mapped_counts = mapped_.dev_counts;
        b.mapped_flags = mapped_.dev_flags;
        b.workload = workload_.defined() ? workload_.data_ptr<int>() : nullptr;
        b.workload_slots = workload_.defined() ? static_cast<int>(workload_.size(0)) : 0;
        b.bucket_plan = reinterpret_cast<px2::BucketPlan*>(bucket_plan_.data_ptr<int>());
        b.parallel_plan_scratch = parallel_plan_scratch_.defined()
            ? reinterpret_cast<uint64_t*>(parallel_plan_scratch_.data_ptr<int64_t>()) : nullptr;
        b.tile_bucket_off = reinterpret_cast<uint32_t*>(tile_bucket_off_.data_ptr<int>());
        b.bucket_to_tile = reinterpret_cast<uint32_t*>(bucket_to_tile_.data_ptr<int>());
        b.bucket_order = reinterpret_cast<uint32_t*>(bucket_order_.data_ptr<int>());
        b.tile_order = lv.tile_order.defined() ? reinterpret_cast<uint32_t*>(lv.tile_order.data_ptr<int>()) : nullptr;
        b.split_tile_list = reinterpret_cast<uint32_t*>(split_tile_list_.data_ptr<int>());
        b.split_first = reinterpret_cast<uint32_t*>(split_first_.data_ptr<int>());
        b.split_ready = reinterpret_cast<uint32_t*>(split_ready_.data_ptr<int>());
        b.split_exit = reinterpret_cast<uint2*>(split_exit_.data_ptr<int>());
        b.split_last = reinterpret_cast<uint32_t*>(split_last_.data_ptr<int>());
        b.work_counter = reinterpret_cast<uint32_t*>(work_counter_.data_ptr<int>());
        b.n_contrib = reinterpret_cast<uint32_t*>(n_contrib_.data_ptr<int>());
        b.max_contrib = reinterpret_cast<uint32_t*>(max_contrib_.data_ptr<int>());
        b.checkpoints = reinterpret_cast<uint2*>(checkpoints_.data_ptr<int>());
        b.out_px2 = reinterpret_cast<__half2*>(out_px2_.data_ptr<at::Half>());
        b.dL_dpx2 = reinterpret_cast<__half2*>(dL_dpx2_.data_ptr<at::Half>());
        b.max_buckets = max_buckets_;
        b.max_splits = max_splits_;
        return b;
    }

#include "fast_graph_runner_impl.h"

    void configure_epoch_gradients(bool enabled) {
        TORCH_CHECK(graph_launches_ == 0, "Configure the gradient workspace before training");
        if (enabled) {
            gradient_epoch_ = at::zeros({int64_t(max_views_) * cap_}, means_.options().dtype(at::kInt));
            sync_torch_to_main();
        } else {
            gradient_epoch_ = Tensor();
        }
    }

    void configure_entropy_reciprocals(bool enabled) {
        TORCH_CHECK(graph_launches_ == 0, "Configure entropy reciprocals before training");
        entropy_reciprocals_ = enabled ? at::empty({kMaxViews}, means_.options()) : Tensor();
    }

    void configure_adam(bool specialize_sh, bool separate_clear, bool full_grid, bool active_grid, bool align_penalties,
                        bool cached_clear, bool clear_at_projection, bool early_clear, int replay_rounds, int replay_mode) {
        TORCH_CHECK(graph_launches_ == 0 && replay_rounds >= 0 && replay_mode >= 0 && replay_mode <= 10,
                    "Configure Adam before training");
        TORCH_CHECK(!specialize_sh || !separate_clear, "Select at most one specialized Adam kernel");
        specialize_sh_ = specialize_sh;
        TORCH_CHECK(!(cached_clear && clear_at_projection), "Choose one gradient clear location");
        separate_clear_ = separate_clear || clear_at_projection;
        cached_clear_ = cached_clear;
        early_clear_ = early_clear;
        clear_at_projection_ = clear_at_projection;
        adam_full_grid_ = full_grid;
        adam_active_grid_ = active_grid;
        align_penalties_ = align_penalties;
        adam_replay_rounds_ = replay_rounds;
        adam_replay_mode_ = replay_mode;
    }

    void configure_adam_single_block(bool enabled, bool position_first, bool stage_covariance,
                                     bool group_commit_loads, bool early_sh_moment, bool coalesced_geometry) {
        TORCH_CHECK(graph_launches_ == 0, "Configure Adam before training");
        if (enabled || (adam_replay_rounds_ > 0 && adam_replay_mode_ >= 3)) {
            TORCH_CHECK((adam_full_grid_ || adam_active_grid_) && !specialize_sh_,
                        "Single-block Adam requires a block for every active row group");
            TORCH_CHECK(!adam_active_grid_ || adam_replay_rounds_ == 0,
                        "Use the captured graph to compare active single-block Adam");
            TORCH_CHECK(!separate_clear_ || (stage_covariance && (adam_replay_rounds_ == 0 || adam_replay_mode_ == 7)),
                        "Single-block Adam with separate clearing requires staged covariance");
        }
        TORCH_CHECK(!position_first || !stage_covariance, "Choose one alternate Adam data path");
        TORCH_CHECK(!(group_commit_loads || (adam_replay_rounds_ > 0 && adam_replay_mode_ == 7)) ||
                        stage_covariance, "Grouping commit loads requires staged covariance");
        if (early_sh_moment || (adam_replay_rounds_ > 0 && adam_replay_mode_ == 9)) {
            TORCH_CHECK(stage_covariance && !group_commit_loads,
                        "Early SH moment reads require staged covariance");
        }
        if (coalesced_geometry || (adam_replay_rounds_ > 0 && adam_replay_mode_ == 10))
            TORCH_CHECK(early_sh_moment, "Coalesced geometry uses the early SH moment kernel");
        TORCH_CHECK(enabled || (!position_first && !stage_covariance &&
                               (adam_replay_rounds_ == 0 || adam_replay_mode_ < 4)),
                    "The alternate Adam data paths use single-block Adam");
        adam_single_block_ = enabled;
        adam_sh_position_first_ = position_first;
        adam_stage_covariance_ = stage_covariance;
        adam_group_commit_loads_ = group_commit_loads;
        adam_early_sh_moment_ = early_sh_moment;
        adam_coalesced_geometry_ = coalesced_geometry;
    }

    void configure_bucket_work(bool predict, bool prepare_slots, bool dynamic_tile_splits, bool reference_pixel_adjoint) {
        TORCH_CHECK(graph_launches_ == 0, "Configure bucket work before training");
        predict_bucket_work_ = predict;
        prepare_compact_slots_ = prepare_slots;
        reference_pixel_adjoint_ = reference_pixel_adjoint;
        if (dynamic_tile_splits) {
            int multiprocessors = 0;
            check_cu(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount,
                                            means_.get_device()), "multiprocessor_count");
            preferred_split_parts_ = 16 * multiprocessors;
        } else {
            preferred_split_parts_ = 0;
        }
    }

    void configure_parallel_tile_plan(bool enabled) {
        TORCH_CHECK(graph_launches_ == 0, "Configure tile planning before training");
        if (enabled) {
#ifdef LITE_PARITY_PUBLISH_RESETS_COUNTERS
            parallel_plan_scratch_ = at::zeros({1 + px2::parallel_plan_blocks(max_tiles_)},
#else
            parallel_plan_scratch_ = at::empty({1 + px2::parallel_plan_blocks(max_tiles_)},
#endif
                                               means_.options().dtype(at::kLong));
        } else {
            parallel_plan_scratch_ = Tensor();
        }
    }

    void configure_resident_tile_splits() {
        TORCH_CHECK(graph_launches_ == 0, "Configure split workers before training");
        const int device = means_.get_device();
        int sms = 0;
        check_cu(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "multiprocessor_count");
        check_cu(px2_forward_split_workers(device, compact_geometry_.defined(), &split_workers_),
                 "forward_split_workers");
        TORCH_CHECK(split_workers_ > 0, "The forward split kernel has no resident blocks");
        preferred_split_parts_ = 16 * sms;
        // A tile with depth > 2 * split_len occupies at most 1.5 * depth / split_len slots.
        // The extra factor covers the rounding in the dynamic split length rule.
        max_splits_ = (3 * preferred_split_parts_ * (px2::kTilePixels + 1)) / (2 * px2::kTilePixels) + 2;
        const auto options = means_.options().dtype(at::kInt);
        split_tile_list_ = at::empty({max_splits_}, options);
        split_ready_ = at::zeros({max_splits_}, options);
        split_exit_ = at::empty({max_splits_ * px2::kTilePixels, 2}, options);
        split_last_ = at::empty({max_splits_ * px2::kTilePixels}, options);
        split_work_counter_ = at::empty({1}, options);
        sync_torch_to_main();
    }

    void configure_clear_schedule(bool before_forward, bool beside_loss, int beside_forward_blocks_per_sm) {
        TORCH_CHECK(graph_launches_ == 0, "Configure gradient clearing before training");
        const bool beside_forward = beside_forward_blocks_per_sm >= 0;
        TORCH_CHECK(int(before_forward) + int(beside_loss) + int(beside_forward) <= 1,
                    "Choose one gradient clear schedule");
        if (before_forward || beside_loss || beside_forward) {
            TORCH_CHECK(separate_clear_ && !early_clear_ && !clear_at_projection_ &&
                            !gradient_epoch_.defined(),
                        "The gradient clear schedule requires a separate gradient clear");
            if (!clear_stream_) {
                int priority;
                check_cu(cudaStreamGetPriority(before_forward ? main_stream_ : side_stream_, &priority),
                         "get_clear_priority");
                check_cu(cudaStreamCreateWithPriority(&clear_stream_, cudaStreamNonBlocking, priority), "clear_stream");
                check_cu(cudaEventCreateWithFlags(&ev_clear_done_, cudaEventDisableTiming), "ev_clear");
                if (before_forward || beside_forward) {
                    int multiprocessors;
                    check_cu(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount,
                                                   means_.get_device()), "get_clear_multiprocessors");
                    check_cu(cudaEventCreateWithFlags(&ev_rank_done_, cudaEventDisableTiming), "ev_rank");
                    forward_clear_blocks_ = 2 * multiprocessors;
                    if (beside_forward)
                        beside_forward_clear_blocks_ = beside_forward_blocks_per_sm * multiprocessors;
                }
            }
        }
        clear_before_forward_ = before_forward;
        clear_beside_loss_ = beside_loss;
        clear_beside_forward_ = beside_forward;
    }

    void configure_rebind_swap(bool enabled, bool patch_graphs, bool swap_stats) {
        TORCH_CHECK(graph_launches_ == 0 && n_ == 0, "Configure rebind storage before loading the model");
        TORCH_CHECK(!patch_graphs || enabled, "Graph parameter updates require model buffer swapping");
        TORCH_CHECK(!adam_single_block_ || !adam_active_grid_ || patch_graphs,
                    "Active single-block Adam requires graph parameter updates");
        TORCH_CHECK(!swap_stats || patch_graphs, "Statistics buffer swapping requires graph parameter updates");
        swap_rebind_buffers_ = enabled;
        patch_rebind_graphs_ = patch_graphs;
        swap_rebind_stats_ = swap_stats;
        if (swap_stats) {
            // Both probe banks must remain allocated for the lifetime of captured graphs.
            probe_seen_tmp_ = at::empty_like(probe_seen_);
            probe_high_tmp_ = at::empty_like(probe_high_);
            probe_loss_tmp_ = at::empty_like(probe_loss_);
            probe_tmp_cap_ = cap_;
        }
    }

    void configure_compact_moment_stride(bool enabled) {
        TORCH_CHECK(graph_launches_ == 0 && n_ == 0, "Configure moment stride before loading the model");
        compact_moment_stride_ = enabled;
    }

    int moment_stride_for(int n) const {
        return compact_moment_stride_ ? ((n + 31) & ~31) : cap_;
    }

    void configure_compact_stride(bool enabled) {
        TORCH_CHECK(graph_launches_ == 0, "Configure the raster stride before training");
        compact_stride_ = enabled;
    }

    int raster_stride() const {
        return compact_stride_ ? ((n_ + 31) & ~31) : cap_;
    }

    void configure_camera_grid(bool enabled, bool packed_visibility) {
        TORCH_CHECK(graph_launches_ == 0, "Configure camera projection before training");
        separate_projection_cameras_ = enabled;
        if (enabled || packed_visibility)
            vis_words_ = at::empty({max_views_, exp_stride_}, means_.options().dtype(at::kInt));
        else
            vis_words_ = Tensor();
    }

    void configure_active_projection_grid(bool enabled) {
        TORCH_CHECK(graph_launches_ == 0, "Configure the projection grid before training");
        TORCH_CHECK(!enabled || (separate_projection_cameras_ && patch_rebind_graphs_),
                    "The active projection grid requires camera interleaving and graph parameter updates");
        active_projection_grid_ = enabled;
    }

    void configure_half_ema(bool enable) {
        TORCH_CHECK(graph_launches_ == 0 && n_ == 0, "Configure EMA before loading the model");
        const auto dtype = enable ? at::kHalf : at::kFloat;
        if (ema_scales_.scalar_type() == dtype) return;
        ema_scales_ = at::zeros({cap_, 3}, means_.options().dtype(dtype));
        ema_opacities_ = at::zeros({cap_}, means_.options().dtype(dtype));
        sync_torch_to_main();
    }

    void configure_compact_projection(bool enabled) {
        TORCH_CHECK(graph_launches_ == 0, "Configure projection format before training");
        if (enabled) {
            const auto options = means_.options().dtype(at::kInt);
            compact_geometry_ = at::empty({int64_t(max_views_) * cap_, 4}, options);
            compact_color_ = at::empty({int64_t(max_views_) * cap_, 2}, options);
            sync_torch_to_main();
        } else {
            compact_geometry_ = Tensor();
            compact_color_ = Tensor();
        }
    }

    void configure_tile_order(bool enabled) {
        TORCH_CHECK(levels_.empty(), "Configure tile order before adding camera levels");
        tile_order_enabled_ = enabled;
    }

    void invalidate_tile_order() {
        if (tile_order_enabled_) ++tile_order_epoch_;
    }

    const std::map<int, AdamReplay>& adam_replays() const { return adam_replays_; }

    void replay_adam(int step, const SessionBuffers& b, int sh_deg, int B,
                     bool collect_stats, bool do_ema, bool freq_step) {
        auto stream = c10::cuda::getStreamFromExternal(main_stream_, means_.get_device());
        c10::cuda::CUDAStreamGuard stream_guard(stream);
        const std::vector<std::pair<const char*, Tensor>> buffers = {
            {"means", means_}, {"scales", scales_}, {"rotations", rotations_}, {"opacity", opacities_},
            {"dc", sh_dc_}, {"sh_rest", sh_rest_},
            {"geom_mv", geom_mv_}, {"geom_exp", geom_exp_},
            {"sh_mv", sh_mv_}, {"sh_exp", sh_exp_}, {"ema_scales", ema_scales_},
            {"ema_opacity", ema_opacities_}, {"grad", d_packed_}, {"grad_opacity", d_opacity_},
            {"grad_abs", d_absgrad_},
            {"stat_signed", xyz_grad_accum_}, {"stat_abs", xyz_grad_accum_abs_},
            {"stat_count", denom_}, {"stat_visible", ever_visible_},
        };
        std::vector<Tensor> saved;
        for (const auto& item : buffers) saved.push_back(item.second.clone());
        const auto restore = [&] {
            for (size_t i = 0; i < buffers.size(); ++i) buffers[i].second.copy_(saved[i]);
        };
        const bool staged_clear_replay = adam_replay_mode_ == 6;
        const bool group_load_replay = adam_replay_mode_ == 7;
        const bool entropy_replay = adam_replay_mode_ == 8;
        const bool early_sh_replay = adam_replay_mode_ == 9;
        const bool coalesced_geometry_replay = adam_replay_mode_ == 10;
        TORCH_CHECK(!entropy_replay || b.entropy_reciprocals, "Enable entropy reciprocal publishing for this replay");
        std::array<CapturedGraphEntry, 2> graphs;
        for (size_t variant = 0; variant < graphs.size(); ++variant) {
            auto& graph = graphs[variant];
            SessionBuffers inputs = b;
            if (entropy_replay && variant == 0) inputs.entropy_reciprocals = nullptr;
            int blocks = adam_replay_mode_ >= 3 ? adam_grid_blocks() : 0;
            if (variant != 0 && adam_replay_mode_ == 2) blocks = (n_ + 127) / 128;
            check_cu(cudaStreamBeginCapture(main_stream_, cudaStreamCaptureModeThreadLocal), "adam_begin");
            check_cu(fast_cov2d_sh_adam_step(&inputs, d_ctrl_, sh_deg, B, collect_stats, do_ema,
                                             main_stream_, variant != 0 && adam_replay_mode_ == 0,
                                             group_load_replay ? separate_clear_
                                                               : variant != 0 && (adam_replay_mode_ == 1 || staged_clear_replay),
                                             blocks, adam_replay_mode_ >= 4 || (variant != 0 && adam_replay_mode_ == 3),
                                             variant != 0 && adam_replay_mode_ == 4,
                                             staged_clear_replay || group_load_replay || early_sh_replay ||
                                                 coalesced_geometry_replay ||
                                                 (entropy_replay && adam_stage_covariance_) ||
                                                 (variant != 0 && adam_replay_mode_ == 5),
                                             variant != 0 && group_load_replay,
                                             coalesced_geometry_replay || (variant != 0 && early_sh_replay),
                                             variant != 0 && coalesced_geometry_replay),
                     "adam_capture");
            check_cu(cudaStreamEndCapture(main_stream_, &graph.graph), "adam_end");
            check_cu(cudaGraphInstantiateWithFlags(&graph.exec, graph.graph,
                                                   cudaGraphInstantiateFlagUseNodePriority), "adam_instantiate");
            restore();
            check_cu(cudaGraphLaunch(graph.exec, main_stream_), "adam_warm");
        }
        std::array<std::vector<float>, 2> durations;
        std::vector<Tensor> baseline;
        std::vector<std::string> different;
        float max_mean_difference = 0.f;
        TimingEvent start, end;
        for (int round = 0; round < adam_replay_rounds_; ++round) {
            for (int variant : {0, 1, 1, 0}) {
                restore();
                check_cu(cudaEventRecord(start.event, main_stream_), "adam_replay_start");
                check_cu(cudaGraphLaunch(graphs[variant].exec, main_stream_), "adam_replay");
                check_cu(cudaEventRecord(end.event, main_stream_), "adam_replay_end");
                check_cu(cudaEventSynchronize(end.event), "adam_replay_sync");
                float elapsed = 0.f;
                check_cu(cudaEventElapsedTime(&elapsed, start.event, end.event), "adam_replay_elapsed");
                durations[variant].push_back(elapsed);
                if (round == 0 && (adam_replay_mode_ == 1 || staged_clear_replay)) {
                    // Compare after both paths have consumed and cleared the same gradients.
                    check_cu(fast_clear_visible_grads(&b, d_ctrl_, B, collect_stats, false, main_stream_),
                             "adam_compare_clear");
                }
                if (round == 0 && variant == 0 && baseline.empty()) {
                    for (const auto& item : buffers) baseline.push_back(item.second.clone());
                } else if (round == 0 && variant == 1 && durations[1].size() == 1) {
                    for (size_t i = 0; i < buffers.size(); ++i) {
                        // Full-capacity buffers can contain untouched NaN padding in both replays.
                        if (!at::equal(buffers[i].second.view(at::kByte), baseline[i].view(at::kByte)))
                            different.push_back(buffers[i].first);
                    }
                    max_mean_difference = (means_.narrow(0, 0, n_) - baseline.front().narrow(0, 0, n_))
                                              .abs().max().item<float>();
                }
            }
        }
        for (auto& graph : graphs) graph.destroy();
        restore();
        record_update(b, sh_deg, B, collect_stats, do_ema, freq_step, main_stream_);
        check_cu(cudaStreamSynchronize(main_stream_), "adam_restore");
        adam_replays_.emplace(step, AdamReplay{B, n_, std::move(durations[0]), std::move(durations[1]),
                                              std::move(different), max_mean_difference});
    }

    void configure_frequency(float gradient_threshold, bool after_adam) {
        TORCH_CHECK(graph_launches_ == 0, "Configure frequency before replaying a training graph");
        frequency_grad_squared_ = gradient_threshold * gradient_threshold;
        frequency_after_adam_ = after_adam;
    }

    void configure_capacity_retry(bool enabled) {
        TORCH_CHECK(graph_launches_ == 0, "Configure capacity recovery before training");
        TORCH_CHECK(!enabled || (!allow_pair_growth_ && adam_replay_rounds_ == 0),
                    "Capacity recovery requires ordinary scheduled updates");
        capacity_retry_ = enabled ? at::zeros({4}, means_.options().dtype(at::kInt)) : at::Tensor();
        if (enabled) sync_torch_to_main();
    }

    void configure_pair_growth(bool enabled) {
        TORCH_CHECK(!enabled || !capacity_retry_.defined(), "Select one capacity recovery method");
        TORCH_CHECK(graph_launches_ == 0, "Configure pair growth before training");
        allow_pair_growth_ = enabled;
    }

    void configure_large_capacity(int capacity) {
        TORCH_CHECK(graph_launches_ == 0 && capacity > 0 && capacity <= INT32_MAX / 12,
                    "Configure a representable large-task capacity before training");
        if (capacity == large_cap_) return;
        large_cap_ = capacity;
        large_tasks_ = at::empty({int64_t(large_cap_) * 12}, means_.options().dtype(at::kInt));
        sync_torch_to_main();
    }

    void record_workload(int steps) {
        TORCH_CHECK(graph_launches_ == 0 && steps > 0 && steps < INT32_MAX,
                    "Reserve a valid workload size before replay");
        workload_ = at::full({steps + 1, kWorkloadWords}, -1, means_.options().dtype(at::kInt));
        sync_torch_to_main();
    }

    Tensor workload() {
        TORCH_CHECK(workload_.defined(), "Call record_workload before training");
        synchronize();
        return workload_.cpu();
    }

    Tensor morton_sort(const Tensor& means_n3) {
        TORCH_CHECK(means_n3.device() == means_.device() && means_n3.dim() == 2 && means_n3.size(1) == 3,
                    "Morton sort expects an [N, 3] tensor on the session device");
        const int n = static_cast<int>(means_n3.size(0));
        if (n <= 0) return at::empty({0}, means_.options().dtype(at::kInt));
        TORCH_CHECK(n <= cap_ && n <= pair_cap_, "morton_sort n exceeds capacity");
        auto m = means_n3.contiguous();
        cudaStream_t st = c10::cuda::getCurrentCUDAStream();
        size_t tbytes = static_cast<size_t>(morton_temp_.numel());
        check_cu(fast_morton_sort_indices(
            m.data_ptr<float>(), n,
            morton_temp_.data_ptr(), &tbytes,
            reinterpret_cast<uint64_t*>(keys_a_.data_ptr<int64_t>()),
            reinterpret_cast<uint64_t*>(keys_b_.data_ptr<int64_t>()),
            morton_idx_a_.data_ptr<int32_t>(),
            morton_idx_b_.data_ptr<int32_t>(), st), "morton_sort");
        return morton_idx_b_.narrow(0, 0, n);
    }

    void clear_moments(int n) {
        TORCH_CHECK(n >= 0 && n <= moment_stride_, "Moment count outside session capacity");
        if (n == 0) return;
        cudaStream_t st = c10::cuda::getCurrentCUDAStream();
        const int n_blks = sh_block_count(n);
        const int byte_m126 = static_cast<int>(static_cast<uint8_t>(int8_t(-126)));
        check_cu(fast_transfer_geometry_moments(
            reinterpret_cast<uint16_t*>(geom_mv_.data_ptr<int16_t>()), nullptr, n, moment_stride_, st), "clr_gmv");
        check_cu(cudaMemsetAsync(geom_exp_.data_ptr(), byte_m126, size_t(n_blks) * kGeomExpStride * 2, st), "clr_gexp");
        auto* sh_moments = reinterpret_cast<ShMomentBlock*>(sh_mv_.data_ptr());
        const int full_blocks = n / kShBlockSize;
        const int tail = n % kShBlockSize;
        if (full_blocks > 0) {
            check_cu(cudaMemsetAsync(sh_moments, 0, size_t(full_blocks) * sizeof(ShMomentBlock), st), "clr_smv");
        }
        if (tail > 0) {
            const size_t pitch = kShBlockSize * sizeof(uint32_t);
            check_cu(cudaMemset2DAsync(sh_moments + full_blocks, pitch, 0, size_t(tail) * sizeof(uint32_t),
                                      kShPlanes, st), "clr_smv_tail");
        }
        check_cu(cudaMemsetAsync(sh_exp_.data_ptr(), byte_m126, size_t(n_blks) * kShExpStride * sh_exp_.element_size(), st), "clr_sexp");
    }

    void zero_moments_rows(const Tensor& rows_i64) {
        const int nr = static_cast<int>(rows_i64.numel());
        if (nr <= 0) return;
        auto r = rows_i64.to(at::kCUDA, at::kLong).contiguous();
        cudaStream_t st = c10::cuda::getCurrentCUDAStream();
        check_cu(fast_zero_moments_rows(
            reinterpret_cast<uint16_t*>(geom_mv_.data_ptr<int16_t>()),
            reinterpret_cast<ShMomentBlock*>(sh_mv_.data_ptr()),
            r.data_ptr<int64_t>(), nr, moment_stride_, st), "zero_rows");
    }

    Tensor decode_opacity_variance(int n) {
        TORCH_CHECK(n >= 0 && n <= moment_stride_, "Moment count outside session capacity");
        auto out = at::empty({n}, means_.options());
        cudaStream_t st = c10::cuda::getCurrentCUDAStream();
        check_cu(fast_decode_opacity_variance(
            reinterpret_cast<const uint16_t*>(geom_mv_.data_ptr<int16_t>()),
            reinterpret_cast<const uint16_t*>(geom_exp_.data_ptr<int16_t>()),
            out.data_ptr<float>(), n, moment_stride_, st), "dec_op_var");
        return out;
    }

#ifdef LITE_RASTER_IMAGE_PIPELINE
    void clear_opacity_moments(int n) {
        TORCH_CHECK(n >= 0 && n <= n_, "Invalid opacity moment row count");
        auto* opacity_moments = geom_mv_.data_ptr<int16_t>() + 10LL * moment_stride_;
        check_cu(cudaMemsetAsync(opacity_moments, 0, size_t(n) * sizeof(int16_t),
                                 c10::cuda::getCurrentCUDAStream()), "clear_opacity_moments");
    }

#endif
    void reset_probe_mapping(int n) {
        probe_slots_.narrow(0, 0, n).copy_(at::arange(n, probe_slots_.options()));
        probe_slots_used_ = n;
    }

    void clear_probe_rows(int first, int count, cudaStream_t stream) {
        if (count == 0) return;
        const std::array<const Tensor*, 3> probes{&probe_seen_, &probe_high_, &probe_loss_};
        for (const auto* buffer : probes) {
            const size_t row_bytes = 27 * buffer->element_size();
            auto* start = static_cast<char*>(buffer->data_ptr()) + size_t(first) * row_bytes;
            check_cu(cudaMemsetAsync(start, 0, size_t(count) * row_bytes, stream), "clear_probe_rows");
        }
    }

    void rebind_all(const Tensor& raw_src_i32,
                    const Tensor& ov_means_opt, const Tensor& ov_scales_opt, const Tensor& ov_ops_opt,
                    int n_keep, int new_n, bool do_morton, bool reset_moments,
                    bool do_grad, bool do_evis, bool do_freq, bool do_ms, int child_step,
                    bool keep_unique_probe_sources = false) {
        TORCH_CHECK(n_keep >= 0 && n_keep <= new_n, "Invalid row counts for rebind_all");
        if (new_n > cap_) ensure_gaussian_capacity(new_n);
        if (new_n == 0) {
            n_ = 0;
            probe_slots_used_ = 0;
            return;
        }
        TORCH_CHECK(raw_src_i32.numel() == new_n, "Expected one rebind source per output row");
        const int children = new_n - n_keep;
        TORCH_CHECK(!ov_means_opt.defined() || ov_means_opt.numel() == 0 || ov_means_opt.numel() == 3LL * children,
                    "Invalid rebind position overrides");
        TORCH_CHECK(!ov_scales_opt.defined() || ov_scales_opt.numel() == 0 || ov_scales_opt.numel() == 3LL * children,
                    "Invalid rebind scale overrides");
        TORCH_CHECK(!ov_ops_opt.defined() || ov_ops_opt.numel() == 0 || ov_ops_opt.numel() == children,
                    "Invalid rebind opacity overrides");
        auto rs = raw_src_i32.to(at::kCUDA, at::kInt).contiguous();
        Tensor om, os, oo;
        const float* om_p = nullptr;
        const float* os_p = nullptr;
        const float* oo_p = nullptr;
        if (ov_means_opt.defined() && ov_means_opt.numel() > 0) { om = ov_means_opt.to(at::kCUDA, at::kFloat).contiguous(); om_p = om.data_ptr<float>(); }
        if (ov_scales_opt.defined() && ov_scales_opt.numel() > 0) { os = ov_scales_opt.to(at::kCUDA, at::kFloat).contiguous(); os_p = os.data_ptr<float>(); }
        if (ov_ops_opt.defined() && ov_ops_opt.numel() > 0) { oo = ov_ops_opt.to(at::kCUDA, at::kFloat).contiguous(); oo_p = oo.data_ptr<float>(); }

        cudaStream_t st = c10::cuda::getCurrentCUDAStream();
        const int32_t* ord_p = nullptr;
        if (do_morton) {
            TORCH_CHECK(new_n <= pair_cap_, "rebind_all morton exceeds pair_cap");
            size_t tbytes = static_cast<size_t>(morton_temp_.numel());
            check_cu(fast_morton_sort_rebind(
                means_.data_ptr<float>(), om_p, rs.data_ptr<int32_t>(), n_keep, new_n,
                morton_temp_.data_ptr(), &tbytes,
                reinterpret_cast<uint64_t*>(keys_a_.data_ptr<int64_t>()),
                reinterpret_cast<uint64_t*>(keys_b_.data_ptr<int64_t>()),
                morton_idx_a_.data_ptr<int32_t>(),
                morton_idx_b_.data_ptr<int32_t>(), st), "morton_rebind");
            ord_p = morton_idx_b_.data_ptr<int32_t>();
        }

        // 1. Compact SH rest + Adam moments
        const int next_moment_stride = moment_stride_for(new_n);
        check_cu(fast_rebind_compact_sh_and_moments(
            reinterpret_cast<const ShRestBlock*>(sh_rest_.data_ptr()),
            reinterpret_cast<const uint16_t*>(geom_mv_.data_ptr<int16_t>()),
            reinterpret_cast<const uint16_t*>(geom_exp_.data_ptr<int16_t>()),
            reinterpret_cast<const ShMomentBlock*>(sh_mv_.data_ptr()),
            sh_exp_.data_ptr(),
            reinterpret_cast<ShRestBlock*>(sh_rest_tmp_.data_ptr()),
            reinterpret_cast<uint16_t*>(geom_mv_tmp_.data_ptr<int16_t>()),
            reinterpret_cast<uint16_t*>(geom_exp_tmp_.data_ptr<int16_t>()),
            reinterpret_cast<ShMomentBlock*>(sh_mv_tmp_.data_ptr()),
            sh_exp_tmp_.data_ptr(),
            ord_p, rs.data_ptr<int32_t>(), n_keep, new_n, moment_stride_, next_moment_stride, reset_moments, st), "rebind_compact");

        // 2. Core parameters
        check_cu(fast_rebind_core_params(
            means_.data_ptr<float>(), scales_.data_ptr<float>(), rotations_.data_ptr<float>(),
            opacities_.data_ptr<float>(), sh_dc_.data_ptr<float>(),
            om_p, os_p, oo_p,
            means_tmp_.data_ptr<float>(), scales_tmp_.data_ptr<float>(), rotations_tmp_.data_ptr<float>(),
            opacities_tmp_.data_ptr<float>(), sh_dc_tmp_.data_ptr<float>(),
            ord_p, rs.data_ptr<int32_t>(), n_keep, new_n, st), "rebind_core");

        // 3. Auxiliary densification & frequency stats (single fused kernel!)
        const bool keep_probe_slots = do_freq && keep_unique_probe_sources && probe_slots_.defined()
            && children <= cap_ - probe_slots_used_;
        const bool gather_probes = do_freq && !keep_probe_slots;
        if (do_grad || do_evis || do_freq || do_ms) {
            if (gather_probes && new_n > probe_tmp_cap_) {
                probe_tmp_cap_ = new_n;
                auto opts = means_.options();
                probe_seen_tmp_ = at::empty({probe_tmp_cap_, 27}, opts.dtype(at::kShort));
                probe_high_tmp_ = at::empty({probe_tmp_cap_, 27}, opts.dtype(at::kShort));
                probe_loss_tmp_ = at::empty({probe_tmp_cap_, 27}, opts);
            }
            check_cu(fast_rebind_aux_stats(
                xyz_grad_accum_.data_ptr<float>(), xyz_grad_accum_abs_.data_ptr<float>(), denom_.data_ptr<int32_t>(),
                ever_visible_.data_ptr<uint8_t>(), moment_start_.data_ptr<int32_t>(),
                accum_view_count_.data_ptr<float>(), max_eta_3ch_.data_ptr<float>(),
                eta_high_count_.data_ptr<float>(), eta_low_count_.data_ptr<float>(),
                reinterpret_cast<const uint16_t*>(probe_seen_.data_ptr<int16_t>()),
                reinterpret_cast<const uint16_t*>(probe_high_.data_ptr<int16_t>()),
                probe_loss_.data_ptr<float>(),
                xyz_grad_tmp_.data_ptr<float>(), xyz_abs_tmp_.data_ptr<float>(), denom_tmp_.data_ptr<int32_t>(),
                ever_vis_tmp_.data_ptr<uint8_t>(), moment_start_tmp_.data_ptr<int32_t>(),
                view_cnt_tmp_.data_ptr<float>(), max_eta_tmp_.data_ptr<float>(),
                eta_high_tmp_.data_ptr<float>(), eta_low_tmp_.data_ptr<float>(),
                gather_probes ? reinterpret_cast<uint16_t*>(probe_seen_tmp_.data_ptr<int16_t>()) : nullptr,
                reinterpret_cast<uint16_t*>(probe_high_tmp_.data_ptr<int16_t>()),
                probe_loss_tmp_.data_ptr<float>(),
                ord_p, rs.data_ptr<int32_t>(), n_keep, new_n, child_step,
                do_grad, do_evis, do_freq, do_ms, st,
                probe_slots_.defined() ? probe_slots_.data_ptr<int32_t>() : nullptr), "rebind_aux");
        }
        if (keep_probe_slots) {
            check_cu(fast_rebind_probe_slots(probe_slots_.data_ptr<int32_t>(), probe_slots_tmp_.data_ptr<int32_t>(),
                                            ord_p, rs.data_ptr<int32_t>(), n_keep, new_n, probe_slots_used_, st),
                     "rebind_probe_slots");
            check_cu(cudaMemcpyAsync(probe_slots_.data_ptr<int32_t>(), probe_slots_tmp_.data_ptr<int32_t>(),
                                     size_t(new_n) * sizeof(int32_t), cudaMemcpyDeviceToDevice, st), "copy_probe_slots");
            clear_probe_rows(probe_slots_used_, children, st);
            probe_slots_used_ += children;
        } else if (gather_probes && probe_slots_.defined()) {
            reset_probe_mapping(new_n);
        }

        // A graph captures the address of each model buffer. The bank is part of its key.
        moment_stride_ = next_moment_stride;
        if (swap_rebind_buffers_) {
            std::swap(means_, means_tmp_);
            std::swap(scales_, scales_tmp_);
            std::swap(rotations_, rotations_tmp_);
            std::swap(opacities_, opacities_tmp_);
            std::swap(sh_dc_, sh_dc_tmp_);
            std::swap(sh_rest_, sh_rest_tmp_);
            std::swap(geom_mv_, geom_mv_tmp_);
            std::swap(geom_exp_, geom_exp_tmp_);
            std::swap(sh_mv_, sh_mv_tmp_);
            std::swap(sh_exp_, sh_exp_tmp_);
            parameter_bank_ ^= 1;
            ++model_revision_;
            if (reset_moments) clear_moments(new_n);
        } else {
            const int n_blks = sh_block_count(new_n);
            check_cu(cudaMemcpyAsync(sh_rest_.data_ptr(), sh_rest_tmp_.data_ptr(),
                                     size_t(n_blks) * sizeof(ShRestBlock), cudaMemcpyDeviceToDevice, st), "cpy_sh_rest");
            if (reset_moments) {
                clear_moments(new_n);
            } else {
                check_cu(fast_transfer_geometry_moments(
                    reinterpret_cast<uint16_t*>(geom_mv_.data_ptr<int16_t>()),
                    reinterpret_cast<const uint16_t*>(geom_mv_tmp_.data_ptr<int16_t>()),
                    new_n, moment_stride_, st), "cpy_gmv");
                check_cu(cudaMemcpyAsync(geom_exp_.data_ptr(), geom_exp_tmp_.data_ptr(),
                                         size_t(n_blks) * kGeomExpStride * 2, cudaMemcpyDeviceToDevice, st), "cpy_gexp");
                check_cu(cudaMemcpyAsync(sh_mv_.data_ptr(), sh_mv_tmp_.data_ptr(),
                                         size_t(n_blks) * sizeof(ShMomentBlock), cudaMemcpyDeviceToDevice, st), "cpy_smv");
                check_cu(cudaMemcpyAsync(sh_exp_.data_ptr(), sh_exp_tmp_.data_ptr(),
                                         size_t(n_blks) * kShExpStride * sh_exp_.element_size(), cudaMemcpyDeviceToDevice, st), "cpy_sexp");
            }
            check_cu(cudaMemcpyAsync(means_.data_ptr(), means_tmp_.data_ptr(), size_t(new_n) * 12, cudaMemcpyDeviceToDevice, st), "cpy_m");
            check_cu(cudaMemcpyAsync(scales_.data_ptr(), scales_tmp_.data_ptr(), size_t(new_n) * 12, cudaMemcpyDeviceToDevice, st), "cpy_s");
            check_cu(cudaMemcpyAsync(rotations_.data_ptr(), rotations_tmp_.data_ptr(), size_t(new_n) * 16, cudaMemcpyDeviceToDevice, st), "cpy_r");
            check_cu(cudaMemcpyAsync(opacities_.data_ptr(), opacities_tmp_.data_ptr(), size_t(new_n) * 4, cudaMemcpyDeviceToDevice, st), "cpy_o");
            check_cu(cudaMemcpyAsync(sh_dc_.data_ptr(), sh_dc_tmp_.data_ptr(), size_t(new_n) * 12,
                                     cudaMemcpyDeviceToDevice, st), "cpy_dc");
        }
        if (swap_rebind_stats_) {
            if (do_grad) {
                std::swap(xyz_grad_accum_, xyz_grad_tmp_);
                std::swap(xyz_grad_accum_abs_, xyz_abs_tmp_);
                std::swap(denom_, denom_tmp_);
            }
            if (do_evis) std::swap(ever_visible_, ever_vis_tmp_);
            if (do_ms) std::swap(moment_start_, moment_start_tmp_);
            if (do_freq) {
                std::swap(accum_view_count_, view_cnt_tmp_);
                std::swap(max_eta_3ch_, max_eta_tmp_);
                std::swap(eta_high_count_, eta_high_tmp_);
                std::swap(eta_low_count_, eta_low_tmp_);
                if (gather_probes) {
                    std::swap(probe_seen_, probe_seen_tmp_);
                    std::swap(probe_high_, probe_high_tmp_);
                    std::swap(probe_loss_, probe_loss_tmp_);
                }
            }
        }
        if (do_grad && !swap_rebind_stats_) {
            check_cu(cudaMemcpyAsync(xyz_grad_accum_.data_ptr(), xyz_grad_tmp_.data_ptr(), size_t(new_n) * 4, cudaMemcpyDeviceToDevice, st), "cpy_xg");
            check_cu(cudaMemcpyAsync(xyz_grad_accum_abs_.data_ptr(), xyz_abs_tmp_.data_ptr(), size_t(new_n) * 4, cudaMemcpyDeviceToDevice, st), "cpy_xa");
            check_cu(cudaMemcpyAsync(denom_.data_ptr(), denom_tmp_.data_ptr(), size_t(new_n) * 4, cudaMemcpyDeviceToDevice, st), "cpy_dn");
        }
        if (do_evis && !swap_rebind_stats_) {
            check_cu(cudaMemcpyAsync(ever_visible_.data_ptr(), ever_vis_tmp_.data_ptr(), size_t(new_n), cudaMemcpyDeviceToDevice, st), "cpy_ev");
        }
        if (do_ms && !swap_rebind_stats_) {
            check_cu(cudaMemcpyAsync(moment_start_.data_ptr(), moment_start_tmp_.data_ptr(), size_t(new_n) * 4, cudaMemcpyDeviceToDevice, st), "cpy_ms");
        }
        if (do_freq && !swap_rebind_stats_) {
            check_cu(cudaMemcpyAsync(accum_view_count_.data_ptr(), view_cnt_tmp_.data_ptr(), size_t(new_n) * 4, cudaMemcpyDeviceToDevice, st), "cpy_vc");
            check_cu(cudaMemcpyAsync(max_eta_3ch_.data_ptr(), max_eta_tmp_.data_ptr(), size_t(new_n) * 12, cudaMemcpyDeviceToDevice, st), "cpy_me");
            check_cu(cudaMemcpyAsync(eta_high_count_.data_ptr(), eta_high_tmp_.data_ptr(), size_t(new_n) * 4, cudaMemcpyDeviceToDevice, st), "cpy_eh");
            check_cu(cudaMemcpyAsync(eta_low_count_.data_ptr(), eta_low_tmp_.data_ptr(), size_t(new_n) * 4, cudaMemcpyDeviceToDevice, st), "cpy_el");
            if (gather_probes) {
                check_cu(cudaMemcpyAsync(probe_seen_.data_ptr(), probe_seen_tmp_.data_ptr(), size_t(new_n) * 54, cudaMemcpyDeviceToDevice, st), "cpy_ps");
                check_cu(cudaMemcpyAsync(probe_high_.data_ptr(), probe_high_tmp_.data_ptr(), size_t(new_n) * 54, cudaMemcpyDeviceToDevice, st), "cpy_ph");
                check_cu(cudaMemcpyAsync(probe_loss_.data_ptr(), probe_loss_tmp_.data_ptr(), size_t(new_n) * 108, cudaMemcpyDeviceToDevice, st), "cpy_pl");
            }
        }
        n_ = new_n;
    }

    Tensor export_sh_rest(int n) {
        TORCH_CHECK(n >= 0 && n <= moment_stride_, "SH row count outside session capacity");
        auto out = at::empty({n, 15, 3}, means_.options());
        cudaStream_t st = c10::cuda::getCurrentCUDAStream();
        check_cu(fast_dequantize_sh_rest(
            reinterpret_cast<const ShRestBlock*>(sh_rest_.data_ptr()),
            out.data_ptr<float>(), n, st), "exp_sh_rest");
        return out;
    }

    cudaStream_t image_execution_stream() const {
#ifdef LITE_RASTER_IMAGE_PIPELINE
        if (image_deferred_) return image_torch_stream_;
#endif
        return main_stream_;
    }

#ifdef LITE_RASTER_IMAGE_PIPELINE
    void sync_main_to_torch() {
        const auto current = c10::cuda::getCurrentCUDAStream().stream();
        const auto owner = image_execution_stream();
        if (current == owner) return;
        if (!ev_bridge_ready_)
            check_cu(cudaEventCreateWithFlags(&ev_bridge_ready_, cudaEventDisableTiming), "main_to_torch_create");
        check_cu(cudaEventRecord(ev_bridge_ready_, owner), "main_to_torch_record");
        check_cu(cudaStreamWaitEvent(current, ev_bridge_ready_, 0), "main_to_torch_wait");
    }

    void sync_torch_to_main() {
        const auto current = c10::cuda::getCurrentCUDAStream().stream();
        const auto owner = image_execution_stream();
        if (current == owner) return;
        if (!ev_adjoint_ready_)
            check_cu(cudaEventCreateWithFlags(&ev_adjoint_ready_, cudaEventDisableTiming), "torch_to_main_create");
        check_cu(cudaEventRecord(ev_adjoint_ready_, current), "torch_to_main_record");
        check_cu(cudaStreamWaitEvent(owner, ev_adjoint_ready_, 0), "torch_to_main_wait");
    }

#else
    void sync_main_to_torch() {
        cudaEvent_t ev;
        check_cu(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "main_to_torch_create");
        check_cu(cudaEventRecord(ev, main_stream_), "main_to_torch_record");
        check_cu(cudaStreamWaitEvent(c10::cuda::getCurrentCUDAStream(), ev, 0), "main_to_torch_wait");
        check_cu(cudaEventDestroy(ev), "main_to_torch_destroy");
    }

    void sync_torch_to_main() {
        cudaEvent_t ev;
        check_cu(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "torch_to_main_create");
        check_cu(cudaEventRecord(ev, c10::cuda::getCurrentCUDAStream()), "torch_to_main_record");
        check_cu(cudaStreamWaitEvent(main_stream_, ev, 0), "torch_to_main_wait");
        check_cu(cudaEventDestroy(ev), "torch_to_main_destroy");
    }

#endif
    void synchronize() {
        check_cu(cudaStreamSynchronize(image_execution_stream()), "sync_main");
    }

    std::vector<double> profile_step(int step, int level_id, const std::vector<int>& cam_indices,
                                     int sh_deg, float extent, float compact_box_mult, float eps2d,
                                     float lambda_l1, float lambda_dssim, float lambda_l2, float grad_scale,
                                     bool collect_stats, bool do_ema, bool freq_step) {
        check_step(step, level_id, cam_indices, sh_deg);
        c10::cuda::CUDAGuard guard(means_.device());
        synchronize();
        const int B = static_cast<int>(cam_indices.size());
        const auto& lv = levels_[level_id];
        const int W = lv.W, H = lv.H;
        const int tw = (W + px2::kTileW - 1) / px2::kTileW;
        const int th = (H + px2::kTileH - 1) / px2::kTileH;
        const int plane = tw * th;
        const int tiles = plane * B;
        int tile_bits = 0;
        for (unsigned t = unsigned(std::max(tiles - 1, 1)); t; t >>= 1) ++tile_bits;
        const int depth_bits = 32 - std::max(tile_bits, 1);

        StepControl& hc = h_ctrl_ring_[0];
        std::memset(&hc, 0, sizeof(hc));
        hc.n = n_;
        hc.raster_stride = raster_stride();
        hc.moment_stride = moment_stride_;
        hc.step = step;
        hc.gradient_generation = gradient_epoch_.defined() ? ++gradient_generation_ : 0u;
        hc.W = W; hc.H = H; hc.tw = tw; hc.th = th; hc.depth_bits = depth_bits;
        for (int v = 0; v < B; ++v) {
            hc.cam_idx[v] = cam_indices[v];
            hc.targets[v] = lv.targets_u8[cam_indices[v]].data_ptr<uint8_t>();
        }
        hc.extent = extent; hc.compact_box_mult = compact_box_mult; hc.eps2d = eps2d;
        hc.lambda_l1 = lambda_l1; hc.lambda_dssim = lambda_dssim; hc.lambda_l2 = lambda_l2;
        hc.grad_scale = grad_scale; hc.inv_grad_scale = 1.0f / grad_scale;
        hc.beta1 = 0.6f; hc.beta2 = 0.9985f; hc.eps_raw = 1e-8f; hc.inv_root_b2 = 1.0f;
        hc.lr_mean = 1e-5f; hc.lr_scale = 0.01f; hc.lr_rot = 0.002f;
        hc.lr_op = 0.05f; hc.lr_dc = 0.0025f; hc.lr_rest = 0.00065f;
        hc.ema_inv_pow = -1.0f; hc.mapped_slot = 0;
        hc.clear_absolute_projection_gradients = collect_stats;
        check_cu(cudaMemcpyAsync(d_ctrl_, &hc, sizeof(StepControl), cudaMemcpyHostToDevice, main_stream_), "p_h2d");

        const SessionBuffers b = make_buffers(level_id);
        cudaEvent_t ev[9];
        for (int i = 0; i < 9; ++i) cudaEventCreate(&ev[i]);
        cudaStreamSynchronize(main_stream_);

        cudaEventRecord(ev[0], main_stream_);
        check_cu(fast_project_and_emit(&b, d_ctrl_, sh_deg, B, freq_step, main_stream_,
                                       active_projection_grid_ ? n_ : -1), "p_proj");
        cudaEventRecord(ev[1], main_stream_);
        check_cu(fast_clear_visible_grads(&b, d_ctrl_, B, collect_stats, freq_step, main_stream_), "p_clr");
        cudaEventRecord(ev[2], main_stream_);
        size_t sbytes = static_cast<size_t>(sort_temp_.numel());
        check_cu(quantized_sort_24bit(sort_temp_.data_ptr(), &sbytes, b.keys_a, b.keys_b,
                                      b.d_pair_count, b.pair_cap, main_stream_), "p_sort");
        cudaEventRecord(ev[3], main_stream_);
        check_cu(quantized_ranges_and_rank(b.keys_b, b.d_pair_count, b.pair_cap, tiles, 0,
                                           0, depth_bits, nullptr, b.pair_ids,
                                           b.tile_ranges, main_stream_), "p_rank");
        cudaEventRecord(ev[4], main_stream_);
        px2::Px2ForwardArgs fwd{};
        fwd.cameras = B; fwd.W = W; fwd.H = H; fwd.tw = tw; fwd.th = th;
        fwd.n_per_cam = b.cap; fwd.pixel_offset = 0.5f; fwd.alpha_cap = px2::kMaxAlpha;
        fwd.splats = b.splats; fwd.pair_ids = b.pair_ids; fwd.tile_ranges = b.tile_ranges;
        fwd.compact_geometry = b.compact_geometry; fwd.compact_color = b.compact_color;
        fwd.plan = b.bucket_plan; fwd.tile_bucket_off = b.tile_bucket_off;
        fwd.bucket_to_tile = b.bucket_to_tile; fwd.bucket_order = b.bucket_order;
        fwd.split_tile_list = b.split_tile_list; fwd.split_first = b.split_first;
        fwd.split_ready = b.split_ready; fwd.split_exit = b.split_exit; fwd.split_last = b.split_last;
        fwd.max_buckets = b.max_buckets; fwd.max_split_parts = b.max_splits;
        fwd.out_px2 = b.out_px2; fwd.n_contrib = b.n_contrib;
        fwd.max_contrib = b.max_contrib; fwd.checkpoints = b.checkpoints;
        check_cu(px2_plan_and_forward(&fwd, b.d_pair_count, b.pair_cap, true, main_stream_), "p_fwd");
        cudaEventRecord(ev[5], main_stream_);
        check_cu(fast_loss_px2_u8_ctrl(&b, d_ctrl_, B, H, W, main_stream_), "p_loss");
        cudaEventRecord(ev[6], main_stream_);
        px2::Px2BackwardArgs bwd{};
        bwd.cameras = B; bwd.W = W; bwd.H = H; bwd.tw = tw; bwd.th = th;
        bwd.n_per_cam = b.cap; bwd.pixel_offset = 0.5f; bwd.inv_grad_scale = 1.0f / grad_scale;
        bwd.max_t_threshold = 0.9f; bwd.splats = b.splats; bwd.pair_ids = b.pair_ids; bwd.tile_ranges = b.tile_ranges;
        bwd.plan = b.bucket_plan; bwd.tile_bucket_off = b.tile_bucket_off;
        bwd.bucket_to_tile = b.bucket_to_tile; bwd.bucket_order = b.bucket_order;
        bwd.work_counter = b.work_counter; bwd.n_contrib = b.n_contrib;
        bwd.max_contrib = b.max_contrib; bwd.checkpoints = b.checkpoints;
        bwd.out_px2 = b.out_px2; bwd.dL_dpx2 = b.dL_dpx2;
        bwd.d_packed = b.d_packed;
        bwd.gradient_epoch = b.gradient_epoch;
        bwd.gradient_generation = b.gradient_epoch ? &d_ctrl_->gradient_generation : nullptr;
        bwd.d_opacity = b.d_opacity; bwd.d_absgrad = collect_stats ? b.d_absgrad : nullptr;
        bwd.compact_geometry = b.compact_geometry; bwd.compact_color = b.compact_color;
        bwd.camera_row_stride = &d_ctrl_->raster_stride;
        bwd.prepare_compact_slots = prepare_compact_slots_;
        bwd.reference_pixel_adjoint = reference_pixel_adjoint_;
        bwd.opacity_shared_across_cams = true;
        check_cu(px2_backward(&bwd, collect_stats, false, false, false, num_warps_, main_stream_), "p_bwd");
        cudaEventRecord(ev[7], main_stream_);
        check_cu(fast_cov2d_sh_adam_step(&b, d_ctrl_, sh_deg, B, collect_stats, do_ema, main_stream_), "p_adam");
        cudaEventRecord(ev[8], main_stream_);
        cudaStreamSynchronize(main_stream_);

        std::vector<double> ms(9, 0.0);
        for (int i = 0; i < 8; ++i) {
            float dt = 0.f;
            cudaEventElapsedTime(&dt, ev[i], ev[i + 1]);
            ms[i] = dt;
        }
        int pc = 0;
        cudaMemcpy(&pc, b.d_pair_count, sizeof(int), cudaMemcpyDeviceToHost);
        ms[8] = double(pc);
#ifdef LITE_PARITY_PUBLISH_RESETS_COUNTERS
        if (b.entropy_reciprocals) {
            d_pair_count_.zero_();
            d_large_count_.zero_();
            d_overflow_.zero_();
            d_vis_counts_.zero_();
            if (parallel_plan_scratch_.defined()) parallel_plan_scratch_.zero_();
            sync_torch_to_main();
        }
#endif
        for (int i = 0; i < 9; ++i) cudaEventDestroy(ev[i]);
        return ms;
    }

    void opacity_decay(int n, float decay) {
        TORCH_CHECK(n >= 0 && n <= cap_, "Opacity row count outside session capacity");
        cudaStream_t st = c10::cuda::getCurrentCUDAStream();
        check_cu(fast_opacity_decay(opacities_.data_ptr<float>(), n, decay, st), "opacity_decay");
    }

    int axis_densify(int step, float grad_thresh, float shrink, float offset_mult,
                     float child_op_scale, float prune_min_op, float densify_prune_min_op,
                     bool op_gate, bool do_morton, bool do_evis, bool do_freq, bool do_ms) {
        if (n_ <= 0) return 0;
        cudaStream_t st = c10::cuda::getCurrentCUDAStream();
        const SessionBuffers b = make_buffers(0);
        check_cu(fast_axis_densify_step(
            &b, n_, step, grad_thresh, shrink, offset_mult, child_op_scale,
            prune_min_op, densify_prune_min_op, op_gate, do_freq,
            axis_raw_src_.data_ptr<int32_t>(),
            axis_ov_means_.data_ptr<float>(),
            axis_ov_scales_.data_ptr<float>(),
            axis_ov_ops_.data_ptr<float>(),
            axis_counts_.data_ptr<int>(), cap_, st), "axis_densify");
        check_cu(cudaMemcpyAsync(h_axis_counts_, axis_counts_.data_ptr<int>(), 2 * sizeof(int),
                                 cudaMemcpyDeviceToHost, st), "axis_cnt_d2h");
        check_cu(cudaStreamSynchronize(st), "axis_sync");
        const int n_keep = h_axis_counts_[0];
        const int n_child = h_axis_counts_[1];
        const int new_n = n_keep + n_child;
        if (n_keep != n_ || n_child > 0) {
            if (new_n > cap_) {
                const int old_cap = cap_;
                Tensor old_raw_src = axis_raw_src_;
                Tensor old_ov_means = axis_ov_means_;
                Tensor old_ov_scales = axis_ov_scales_;
                Tensor old_ov_ops = axis_ov_ops_;
                ensure_gaussian_capacity(new_n);
                st = c10::cuda::getCurrentCUDAStream();
                if (n_keep > 0) {
                    check_cu(cudaMemcpyAsync(
                        axis_raw_src_.data_ptr<int32_t>(),
                        old_raw_src.data_ptr<int32_t>(),
                        size_t(n_keep) * sizeof(int32_t), cudaMemcpyDeviceToDevice, st), "axis_copy_keep");
                }
                if (n_child > 0) {
                    check_cu(cudaMemcpyAsync(
                        axis_raw_src_.data_ptr<int32_t>() + n_keep,
                        old_raw_src.data_ptr<int32_t>() + old_cap,
                        size_t(n_child) * sizeof(int32_t), cudaMemcpyDeviceToDevice, st), "axis_copy_child");
                }
                auto raw_src_v = axis_raw_src_.narrow(0, 0, new_n);
                auto empty_f = at::empty({0}, means_.options());
                auto ov_m = (n_child > 0) ? old_ov_means.narrow(0, 0, n_child) : empty_f;
                auto ov_s = (n_child > 0) ? old_ov_scales.narrow(0, 0, n_child) : empty_f;
                auto ov_o = (n_child > 0) ? old_ov_ops.narrow(0, 0, n_child) : empty_f;
                rebind_all(raw_src_v, ov_m, ov_s, ov_o, n_keep, new_n, do_morton, false,
                           false, do_evis, do_freq, do_ms, step, true);
            } else {
                if (n_child > 0) {
                    check_cu(cudaMemcpyAsync(
                        axis_raw_src_.data_ptr<int32_t>() + n_keep,
                        axis_raw_src_.data_ptr<int32_t>() + cap_,
                        size_t(n_child) * sizeof(int32_t), cudaMemcpyDeviceToDevice, st), "axis_cat_src");
                }
                auto raw_src_v = axis_raw_src_.narrow(0, 0, new_n);
                auto empty_f = at::empty({0}, means_.options());
                auto ov_m = (n_child > 0) ? axis_ov_means_.narrow(0, 0, n_child) : empty_f;
                auto ov_s = (n_child > 0) ? axis_ov_scales_.narrow(0, 0, n_child) : empty_f;
                auto ov_o = (n_child > 0) ? axis_ov_ops_.narrow(0, 0, n_child) : empty_f;
                rebind_all(raw_src_v, ov_m, ov_s, ov_o, n_keep, new_n, do_morton, false,
                           false, do_evis, do_freq, do_ms, step, true);
            }
        }
        reset_stats(n_, false);
        return n_;
    }

    void reset_stats(int n, bool include_structure) {
        TORCH_CHECK(n >= 0 && n <= cap_, "Statistics row count outside session capacity");
        cudaStream_t st = c10::cuda::getCurrentCUDAStream();
        const bool mapped_partial = include_structure && probe_slots_.defined() && n < n_;
        if (mapped_partial) {
            const auto slots = probe_slots_.narrow(0, 0, n).to(at::kLong);
            probe_seen_.index_fill_(0, slots, 0);
            probe_high_.index_fill_(0, slots, 0);
            probe_loss_.index_fill_(0, slots, 0);
        } else if (include_structure && probe_slots_.defined()) {
            reset_probe_mapping(n);
        }
        const bool clear_packed_visibility = include_structure;
#ifdef LITE_PARITY_LINEAR_STRUCTURE_RESET
        if (include_structure && n > 0) {
            const std::array<const Tensor*, 8> structure_stats{
                &accum_view_count_, &max_eta_3ch_, &eta_high_count_, &eta_low_count_, &ever_visible_,
                &probe_seen_, &probe_high_, &probe_loss_,
            };
            for (const auto* buffer : structure_stats) {
                if (mapped_partial && (buffer == &probe_seen_ || buffer == &probe_high_ || buffer == &probe_loss_))
                    continue;
                const size_t row_bytes = size_t(buffer->numel() / buffer->size(0)) * buffer->element_size();
                check_cu(cudaMemsetAsync(buffer->data_ptr(), 0, size_t(n) * row_bytes, st), "reset_structure_stats");
            }
            include_structure = false;
        }
#endif
        check_cu(fast_reset_stats(
            xyz_grad_accum_.data_ptr<float>(), xyz_grad_accum_abs_.data_ptr<float>(), denom_.data_ptr<int32_t>(),
            accum_view_count_.data_ptr<float>(), max_eta_3ch_.data_ptr<float>(),
            eta_high_count_.data_ptr<float>(), eta_low_count_.data_ptr<float>(),
            ever_visible_.data_ptr<uint8_t>(),
            mapped_partial ? nullptr : reinterpret_cast<uint16_t*>(probe_seen_.data_ptr<int16_t>()),
            reinterpret_cast<uint16_t*>(probe_high_.data_ptr<int16_t>()),
            probe_loss_.data_ptr<float>(), n, include_structure, st, clear_packed_visibility), "reset_stats");
    }

    std::array<int, 4> stats() const {
        return {n_, graph_instantiations_, graph_launches_, pair_cap_};
    }

    void set_n(int new_n) {
        TORCH_CHECK(new_n >= 0 && new_n <= cap_, "new_n out of capacity");
        TORCH_CHECK(moment_stride_for(new_n) == moment_stride_, "Set row count through rebind with packed moments");
        if (probe_slots_.defined() && new_n > n_) {
            const int added = new_n - n_;
            if (added > cap_ - probe_slots_used_) {
                const auto slots = probe_slots_.narrow(0, 0, n_);
                const std::array<Tensor*, 3> probes{&probe_seen_, &probe_high_, &probe_loss_};
                for (auto* probe : probes)
                    probe->narrow(0, 0, n_).copy_(probe->index_select(0, slots));
                reset_probe_mapping(n_);
            }
            probe_slots_.narrow(0, n_, added).copy_(
                at::arange(probe_slots_used_, probe_slots_used_ + added, probe_slots_.options()));
            clear_probe_rows(probe_slots_used_, added, c10::cuda::getCurrentCUDAStream());
            probe_slots_used_ += added;
        }
        n_ = new_n;
    }

    Tensor export_probe_slots() const { return probe_slots_; }

    std::vector<Tensor> export_views() const {
        return {
            means_, scales_, rotations_, opacities_, sh_dc_.transpose(0, 1),
            ema_scales_, ema_opacities_,
            xyz_grad_accum_, xyz_grad_accum_abs_, denom_, ever_visible_, moment_start_,
            accum_view_count_, max_eta_3ch_, eta_high_count_, eta_low_count_,
            probe_seen_, probe_high_, probe_loss_
        };
    }
};

}  // namespace

#ifdef LITE_RASTER_IMAGE_PIPELINE
PYBIND11_MODULE(_lite_raster_fast_session_image, m) {
    pybind11::class_<FastRgbSessionImpl>(m, "FastRgbSession", pybind11::module_local())
#else
PYBIND11_MODULE(_lite_raster_fast_session, m) {
    pybind11::class_<FastRgbSessionImpl>(m, "FastRgbSession")
#endif
        .def(pybind11::init<int, int, int, int, int>(),
             pybind11::arg("capacity"), pybind11::arg("max_W"), pybind11::arg("max_H"), pybind11::arg("init_pair_cap") = 2097152,
             pybind11::arg("max_views") = 4)
        .def("warmup", &FastRgbSessionImpl::warmup)
        .def("configure_frequency", &FastRgbSessionImpl::configure_frequency)
        .def("export_probe_slots", &FastRgbSessionImpl::export_probe_slots)
        .def("configure_half_ema", &FastRgbSessionImpl::configure_half_ema)
        .def("configure_adam", &FastRgbSessionImpl::configure_adam)
        .def("configure_clear_schedule", &FastRgbSessionImpl::configure_clear_schedule,
             pybind11::arg("before_forward"), pybind11::arg("beside_loss"), pybind11::arg("beside_forward_blocks_per_sm") = -1)
        .def("configure_adam_single_block", &FastRgbSessionImpl::configure_adam_single_block,
             pybind11::arg("enabled"), pybind11::arg("position_first") = false,
             pybind11::arg("stage_covariance") = false, pybind11::arg("group_commit_loads") = false,
             pybind11::arg("early_sh_moment") = false, pybind11::arg("coalesced_geometry") = false)
        .def("configure_epoch_gradients", &FastRgbSessionImpl::configure_epoch_gradients)
        .def("configure_entropy_reciprocals", &FastRgbSessionImpl::configure_entropy_reciprocals)
        .def("configure_tile_order", &FastRgbSessionImpl::configure_tile_order)
        .def("configure_compact_projection", &FastRgbSessionImpl::configure_compact_projection)
        .def("configure_active_projection_grid", &FastRgbSessionImpl::configure_active_projection_grid)
        .def("configure_camera_grid", &FastRgbSessionImpl::configure_camera_grid,
             pybind11::arg("enabled"), pybind11::arg("packed_visibility") = false)
        .def("configure_compact_stride", &FastRgbSessionImpl::configure_compact_stride)
        .def("configure_compact_moment_stride", &FastRgbSessionImpl::configure_compact_moment_stride)
        .def("configure_rebind_swap", &FastRgbSessionImpl::configure_rebind_swap,
             pybind11::arg("enabled"), pybind11::arg("patch_graphs") = false, pybind11::arg("swap_stats") = false)
        .def_readonly("graph_rebind_updates", &FastRgbSessionImpl::graph_rebind_updates_)
        .def("configure_bucket_work", &FastRgbSessionImpl::configure_bucket_work)
        .def("configure_resident_tile_splits", &FastRgbSessionImpl::configure_resident_tile_splits)
        .def("configure_parallel_tile_plan", &FastRgbSessionImpl::configure_parallel_tile_plan)
        .def("invalidate_tile_order", &FastRgbSessionImpl::invalidate_tile_order)
        .def("adam_replays", &FastRgbSessionImpl::adam_replays)
        .def("record_workload", &FastRgbSessionImpl::record_workload)
        .def("configure_large_capacity", &FastRgbSessionImpl::configure_large_capacity)
        .def("configure_capacity_retry", &FastRgbSessionImpl::configure_capacity_retry)
        .def("capacity_retries", &FastRgbSessionImpl::capacity_retries)
        .def("configure_pair_growth", &FastRgbSessionImpl::configure_pair_growth)
        .def("workload", &FastRgbSessionImpl::workload)
        .def("capacity", &FastRgbSessionImpl::capacity)
        .def("ensure_capacity", &FastRgbSessionImpl::ensure_gaussian_capacity)
        .def("load_init", &FastRgbSessionImpl::load_init)
        .def("add_level", &FastRgbSessionImpl::add_level)
        .def("run_step", &FastRgbSessionImpl::run_step, pybind11::call_guard<pybind11::gil_scoped_release>())
#ifdef LITE_RASTER_IMAGE_PIPELINE
        .def("forward_step", &FastRgbSessionImpl::forward_step, pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("backward_step", &FastRgbSessionImpl::backward_step,
             pybind11::arg("index"), pybind11::arg("grad"), pybind11::arg("view_factor") = 1.f,
             pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("configure_image_pipeline", &FastRgbSessionImpl::configure_image_pipeline)
        .def("check_image_capacity", &FastRgbSessionImpl::check_image_capacity,
             pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("image_loss", &FastRgbSessionImpl::image_loss,
             pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("reference_image_grad", &FastRgbSessionImpl::reference_image_grad, pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("clear_opacity_moments", &FastRgbSessionImpl::clear_opacity_moments)
#endif
        .def("clear_schedule", &FastRgbSessionImpl::clear_schedule)
        .def("push_schedule_step", &FastRgbSessionImpl::push_schedule_step)
        .def("run_range", &FastRgbSessionImpl::run_range, pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("morton_sort", &FastRgbSessionImpl::morton_sort)
        .def("clear_moments", &FastRgbSessionImpl::clear_moments)
        .def("zero_moments_rows", &FastRgbSessionImpl::zero_moments_rows)
        .def("decode_opacity_variance", &FastRgbSessionImpl::decode_opacity_variance)
        .def("rebind_all", &FastRgbSessionImpl::rebind_all, pybind11::arg("raw_src"),
             pybind11::arg("override_means"), pybind11::arg("override_scales"), pybind11::arg("override_opacities"),
             pybind11::arg("n_keep"), pybind11::arg("new_n"), pybind11::arg("do_morton"),
             pybind11::arg("reset_moments"), pybind11::arg("do_grad"), pybind11::arg("do_evis"),
             pybind11::arg("do_freq"), pybind11::arg("do_ms"), pybind11::arg("child_step"),
             pybind11::arg("keep_unique_probe_sources") = false)
        .def("opacity_decay", &FastRgbSessionImpl::opacity_decay)
        .def("axis_densify", &FastRgbSessionImpl::axis_densify)
        .def("reset_stats", &FastRgbSessionImpl::reset_stats)
        .def("export_sh_rest", &FastRgbSessionImpl::export_sh_rest)
        .def("sync_main_to_torch", &FastRgbSessionImpl::sync_main_to_torch)
        .def("sync_torch_to_main", &FastRgbSessionImpl::sync_torch_to_main)
        .def("synchronize", &FastRgbSessionImpl::synchronize, pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("profile_step", &FastRgbSessionImpl::profile_step, pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("stats", &FastRgbSessionImpl::stats)
        .def("set_n", &FastRgbSessionImpl::set_n)
        .def("export_views", &FastRgbSessionImpl::export_views);
}
