    void record_step_body(const SessionBuffers& b, int sh_deg, int B, int W, int H,
                          int depth_bits, bool collect_stats, bool do_ema, bool freq_step,
                          bool cold_order, bool stale_order,
                          float inv_grad_scale, float freq_t_thresh, cudaStream_t stream,
                          bool render_only = false, const StepControl* launch_control = nullptr, bool image_forward = false) {
        const int tw = (W + px2::kTileW - 1) / px2::kTileW;
        const int th = (H + px2::kTileH - 1) / px2::kTileH;
        const int plane = tw * th;
        const int tiles = plane * B;

        bool publish_resets_counters = false;
#ifdef LITE_PARITY_PUBLISH_RESETS_COUNTERS
        publish_resets_counters = b.entropy_reciprocals && !render_only && adam_replay_rounds_ == 0;
#endif
        check_cu(fast_project_and_emit(&b, d_ctrl_, sh_deg, B, freq_step, stream,
                                       active_projection_grid_ ? n_ : -1, !publish_resets_counters,
                                       launch_control), "proj_emit");
        if (b.capacity_retry)
            check_cu(fast_latch_capacity_overflow(&b, d_ctrl_, stream), "latch intersection overflow");
        const bool clear_on_side = separate_clear_ && !clear_at_projection_ && !b.gradient_epoch;
        const auto clear_gradients = [&](cudaStream_t clear_stream, int blocks) {
            check_cu(fast_clear_visible_grads(&b, d_ctrl_, B, collect_stats, false, clear_stream, blocks),
                     "clear_grads");
        };
        const int cached_blocks = cached_clear_ ? cached_clear_grid_blocks() : 0;
        if (clear_on_side && early_clear_) {
            check_cu(cudaEventRecord(ev_projection_done_, stream), "px2_projection_ready");
            check_cu(cudaStreamWaitEvent(side_stream_, ev_projection_done_, 0), "side_wait_projection");
            clear_gradients(side_stream_, cached_blocks);
        }

        size_t sbytes = static_cast<size_t>(sort_temp_.numel());
        check_cu(quantized_sort_24bit_and_clear_ranges(
                     sort_temp_.data_ptr(), &sbytes, b.keys_a, b.keys_b,
                     b.d_pair_count, b.pair_cap, b.tile_ranges, tiles, stream), "qsort");
        // Fast path: d_ranges already cleared by clear_sort_prologue_kernel, tiles_per_cam=0 (gid in key!)
        check_cu(quantized_ranges_and_rank_noclear(b.keys_b, b.d_pair_count, b.pair_cap, tiles, 0,
                                                   0, depth_bits, nullptr, b.pair_ids,
                                                   b.tile_ranges, stream), "qrank");
        const bool clear_before_forward = clear_on_side && clear_before_forward_;
        if (clear_before_forward) {
            // Visibility is ready. The tile plan, forward and loss do not access the gradient buffers.
            check_cu(cudaEventRecord(ev_rank_done_, stream), "ev_rank_rec");
            check_cu(cudaStreamWaitEvent(clear_stream_, ev_rank_done_, 0), "clear_wait_rank");
            clear_gradients(clear_stream_, forward_clear_blocks_);
            check_cu(cudaEventRecord(ev_clear_done_, clear_stream_), "ev_clear_rec");
        }

        px2::Px2ForwardArgs fwd{};
        fwd.cameras = B; fwd.W = W; fwd.H = H; fwd.tw = tw; fwd.th = th;
        fwd.n_per_cam = b.cap; fwd.pixel_offset = 0.5f; fwd.alpha_cap = px2::kMaxAlpha;
        fwd.bg_color = nullptr; fwd.splats = b.splats;
        fwd.compact_geometry = b.compact_geometry; fwd.compact_color = b.compact_color;
        fwd.pair_ids = b.pair_ids; fwd.tile_ranges = b.tile_ranges;
        fwd.plan = b.bucket_plan; fwd.tile_bucket_off = b.tile_bucket_off;
        fwd.bucket_to_tile = b.bucket_to_tile; fwd.bucket_order = b.bucket_order;
        fwd.split_tile_list = b.split_tile_list; fwd.split_first = b.split_first;
        fwd.split_ready = b.split_ready; fwd.split_exit = b.split_exit; fwd.split_last = b.split_last;
        fwd.max_buckets = b.max_buckets; fwd.max_split_parts = b.max_splits;
        fwd.out_px2 = b.out_px2; fwd.n_contrib = b.n_contrib;
        fwd.max_contrib = b.max_contrib; fwd.checkpoints = b.checkpoints;
        fwd.tile_order = b.tile_order;
        fwd.predict_bucket_work = predict_bucket_work_;
        fwd.preferred_split_parts = preferred_split_parts_;
        if (split_work_counter_.defined()) {
            fwd.split_work_counter = reinterpret_cast<uint32_t*>(split_work_counter_.data_ptr<int>());
            fwd.split_workers = split_workers_;
        }
        fwd.tile_order_read = d_ctrl_->tile_order_read;
        fwd.tile_order_write = d_ctrl_->tile_order_write;

        if (b.parallel_plan_scratch) {
            check_cu(px2_plan_parallel(&fwd, b.d_pair_count, b.pair_cap, true, b.parallel_plan_scratch, stream,
                                       true), "px2_plan_parallel");
        } else {
            check_cu(px2_plan_only(&fwd, b.d_pair_count, b.pair_cap, true, stream), "px2_plan");
        }
        if (predict_bucket_work_) {
            check_cu(cudaEventRecord(ev_plan_done_, stream), "px2_plan_ready");
            check_cu(cudaStreamWaitEvent(side_stream_, ev_plan_done_, 0), "side_wait_plan");
        }
        if (cold_order) check_cu(px2_refresh_tile_order(&fwd, true, stream), "px2_cold_order");
        const bool clear_beside_forward = clear_on_side && clear_beside_forward_;
        if (clear_beside_forward)
            check_cu(cudaEventRecord(ev_rank_done_, stream), "clear_fwd_ready");
        check_cu(px2_forward_only(&fwd, true, stream), "px2_fwd");
        const bool clear_beside_loss = clear_on_side && clear_beside_loss_;
        const bool clear_after_forward = clear_on_side && !early_clear_ && !clear_before_forward_ &&
                                         !clear_beside_loss && !clear_beside_forward;
        if (!predict_bucket_work_ || clear_after_forward || clear_beside_loss)
            check_cu(cudaEventRecord(ev_fwd_done_, stream), "ev_fwd_rec");
        if (!predict_bucket_work_)
            check_cu(cudaStreamWaitEvent(side_stream_, ev_fwd_done_, 0), "side_wait_fwd");
        const int reset_scratch_words = publish_resets_counters
            ? (parallel_plan_scratch_.defined() ? static_cast<int>(parallel_plan_scratch_.numel()) : 0)
            : -1;
        check_cu(fast_publish_mapped(&b, d_ctrl_, B, side_stream_, reset_scratch_words), "pub_mapped");
        if (!predict_bucket_work_ && clear_after_forward) clear_gradients(side_stream_, cached_blocks);
        check_cu(px2_reorder_and_clear_work(&fwd, b.work_counter, side_stream_), "px2_reorder");
        if (stale_order) check_cu(px2_refresh_tile_order(&fwd, false, side_stream_), "px2_stale_order");
        if (predict_bucket_work_ && clear_after_forward) {
            check_cu(cudaStreamWaitEvent(side_stream_, ev_fwd_done_, 0), "side_clear_wait_fwd");
            clear_gradients(side_stream_, cached_blocks);
        }
        check_cu(cudaEventRecord(ev_reorder_done_, side_stream_), "ev_reorder_rec");

#ifdef LITE_RASTER_IMAGE_PIPELINE
        if (image_forward) {
            check_cu(instant_unpack_rgb(b.out_px2, image_rgb_.data_ptr<float>(), B, W, H, stream), "unpack_rgb");
        } else
#endif
        {
            check_cu(fast_loss_px2_u8_ctrl(&b, d_ctrl_, B, H, W, stream), "loss_px2");
        }

        if (clear_beside_loss || clear_beside_forward) {
            // Register the low-priority clear after the main branch. The pre-forward
            // event allows it to overlap rendering without delaying its admission.
            const auto ready = clear_beside_forward ? ev_rank_done_ : ev_fwd_done_;
            check_cu(cudaStreamWaitEvent(clear_stream_, ready, 0), "clear_wait_data");
            clear_gradients(clear_stream_, clear_beside_forward ? beside_forward_clear_blocks_ : cached_blocks);
            check_cu(cudaEventRecord(ev_clear_done_, clear_stream_), "ev_clear_rec");
        }
        check_cu(cudaStreamWaitEvent(stream, ev_reorder_done_, 0), "main_wait_reorder");
        if (clear_before_forward || clear_beside_loss || clear_beside_forward)
            check_cu(cudaStreamWaitEvent(stream, ev_clear_done_, 0), "main_wait_clear");

#ifdef LITE_RASTER_IMAGE_PIPELINE
        if (!image_forward)
            record_backward(b, sh_deg, B, W, H, collect_stats, do_ema, freq_step,
                            inv_grad_scale, freq_t_thresh, stream, render_only);
    }

    void record_backward(const SessionBuffers& b, int sh_deg, int B, int W, int H,
                         bool collect_stats, bool do_ema, bool freq_step,
                         float inv_grad_scale, float freq_t_thresh, cudaStream_t stream,
                         bool render_only) {
        const int tw = (W + px2::kTileW - 1) / px2::kTileW;
        const int th = (H + px2::kTileH - 1) / px2::kTileH;
#endif
        px2::Px2BackwardArgs bwd{};
        bwd.cameras = B; bwd.W = W; bwd.H = H; bwd.tw = tw; bwd.th = th;
        bwd.n_per_cam = b.cap; bwd.pixel_offset = 0.5f;
        bwd.inv_grad_scale = inv_grad_scale; bwd.max_t_threshold = freq_t_thresh;
        bwd.bg_color = nullptr; bwd.splats = b.splats;
        bwd.compact_geometry = b.compact_geometry; bwd.compact_color = b.compact_color;
        bwd.pair_ids = b.pair_ids; bwd.tile_ranges = b.tile_ranges;
        bwd.plan = b.bucket_plan; bwd.tile_bucket_off = b.tile_bucket_off;
        bwd.bucket_to_tile = b.bucket_to_tile; bwd.bucket_order = b.bucket_order;
        bwd.work_counter = b.work_counter; bwd.n_contrib = b.n_contrib;
        bwd.max_contrib = b.max_contrib; bwd.checkpoints = b.checkpoints;
        bwd.out_px2 = b.out_px2; bwd.dL_dpx2 = b.dL_dpx2;
        bwd.d_packed = b.d_packed;
        bwd.gradient_epoch = b.gradient_epoch;
        bwd.gradient_generation = b.gradient_epoch ? &d_ctrl_->gradient_generation : nullptr;
        bwd.d_opacity = b.d_opacity; bwd.d_absgrad = collect_stats ? b.d_absgrad : nullptr;
        bwd.d_moments = nullptr; bwd.freq_max_t = freq_step ? b.freq_max_t : nullptr;
        bwd.camera_row_stride = &d_ctrl_->raster_stride;
        bwd.prepare_compact_slots = prepare_compact_slots_;
        bwd.reference_pixel_adjoint = reference_pixel_adjoint_;
        bwd.opacity_shared_across_cams = true; bwd.xy_grad_ndc = false;
        check_cu(px2_backward_noclear(&bwd, collect_stats, false, freq_step, false, num_warps_, stream), "px2_bwd");

        if (freq_step && frequency_after_adam_)
            check_cu(fast_gate_frequency_gradient(&b, d_ctrl_, B, stream), "freq_grad_gate");
        if (freq_step && !frequency_after_adam_)
            check_cu(fast_observe_frequency(&b, d_ctrl_, B, false, stream), "freq_obs");

        if (!render_only)
            record_update(b, sh_deg, B, collect_stats, do_ema, freq_step, stream);
    }

    void record_update(const SessionBuffers& b, int sh_deg, int B, bool collect_stats,
                       bool do_ema, bool freq_step, cudaStream_t stream) {
        // Capture the existing single-block specialization with its full grid,
        // then reduce the grid on the executable to the active row count.
        const int blocks = adam_single_block_ && adam_active_grid_ ? (cap_ + 127) / 128 : adam_grid_blocks();
        check_cu(fast_cov2d_sh_adam_step(&b, d_ctrl_, sh_deg, B, collect_stats, do_ema,
                                         stream, specialize_sh_, separate_clear_,
                                         blocks, adam_single_block_, adam_sh_position_first_,
                                         adam_stage_covariance_, adam_group_commit_loads_,
                                         adam_early_sh_moment_, adam_coalesced_geometry_, align_penalties_), "joint_adam");
        if (freq_step && frequency_after_adam_)
            check_cu(fast_observe_frequency(&b, d_ctrl_, B, true, stream), "freq_obs");
    }

    int adam_grid_blocks() const {
        if (adam_active_grid_) return std::max(1, (n_ + 127) / 128);
        return adam_full_grid_ ? (cap_ + 127) / 128 : 0;
    }

    int cached_clear_grid_blocks() const {
        return std::max(1, (n_ + 31) / 32);
    }

    bool patch_cached_clear_grid() const {
        return patch_rebind_graphs_ && cached_clear_ && !clear_before_forward_ &&
               !clear_beside_forward_ && !clear_at_projection_ && !gradient_epoch_.defined();
    }

    void find_model_nodes(CapturedGraphEntry& entry, bool freq_step,
                          bool projection_expected = true, bool adam_expected = true) {
        size_t count = 0;
        check_cu(cudaGraphGetNodes(entry.graph, nullptr, &count), "rebind_graph_node_count");
        std::vector<cudaGraphNode_t> nodes(count);
        check_cu(cudaGraphGetNodes(entry.graph, nodes.data(), &count), "rebind_graph_nodes");
        for (auto node : nodes) {
            cudaGraphNodeType type;
            check_cu(cudaGraphNodeGetType(node, &type), "rebind_graph_node_type");
            if (type != cudaGraphNodeTypeKernel) continue;
            cudaKernelNodeParams params{};
            check_cu(cudaGraphKernelNodeGetParams(node, &params), "rebind_graph_node_params");
            const char* name = nullptr;
            check_cu(cudaFuncGetName(&name, params.func), "rebind_graph_kernel_name");
            const bool projection = std::strstr(name, "fast_project_and_emit_kernel") != nullptr;
            const bool adam = std::strstr(name, "cov2d_sh_adam_step_kernel") != nullptr;
            const bool cached_clear = patch_cached_clear_grid() &&
                                      std::strstr(name, "fast_clear_visible_grads_kernel") != nullptr;
            if (projection) {
                entry.projection_node = node;
#ifdef LITE_PARITY_PROJECT_STEP_CONTROL
                if (entry.project_step_control) entry.projection_params = params;
#endif
            }
            if (adam) {
                entry.adam_node = node;
                entry.adam_blocks = params.gridDim.x;
            }
            if (cached_clear) {
                entry.cached_clear_node = node;
                entry.cached_clear_blocks = params.gridDim.x;
            }
            if (projection || adam || cached_clear || std::strstr(name, "fast_observe_frequency_kernel")) {
                entry.model_nodes.push_back(node);
            }
        }
        const size_t expected_nodes = size_t(projection_expected) + size_t(adam_expected)
            + size_t(adam_expected && freq_step)
            + size_t(projection_expected && patch_cached_clear_grid());
        TORCH_CHECK(bool(entry.projection_node) == projection_expected && bool(entry.adam_node) == adam_expected
                    && entry.model_nodes.size() == expected_nodes,
                    "Unexpected model consumers in captured training graph");
        entry.model_revision = model_revision_;
    }

    void refresh_model_nodes(CapturedGraphEntry& entry, int level_id, int B) {
        // These kernels take exactly (SessionBuffers, const StepControl*).
        SessionBuffers buffers = make_buffers(level_id);
        void* args[] = {&buffers, &d_ctrl_};
        for (auto node : entry.model_nodes) {
#ifdef LITE_PARITY_PROJECT_STEP_CONTROL
            if (entry.project_step_control && node == entry.projection_node) {
                entry.projection_buffers = buffers;
                entry.projection_params.gridDim.x = interleaved_projection_blocks(n_, B);
                continue;
            }
#endif
            cudaKernelNodeParams params{};
            check_cu(cudaGraphKernelNodeGetParams(node, &params), "rebind_graph_node_params");
            params.kernelParams = args;
            params.extra = nullptr;
            if (active_projection_grid_ && node == entry.projection_node)
                params.gridDim.x = interleaved_projection_blocks(n_, B);
            if (adam_active_grid_ && node == entry.adam_node)
                params.gridDim.x = adam_grid_blocks();
            if (node == entry.cached_clear_node)
                params.gridDim.x = cached_clear_grid_blocks();
            check_cu(cudaGraphExecKernelNodeSetParams(entry.exec, node, &params), "rebind_graph_update");
        }
        entry.model_revision = model_revision_;
        entry.adam_blocks = adam_grid_blocks();
        if (entry.cached_clear_node)
            entry.cached_clear_blocks = cached_clear_grid_blocks();
        ++graph_rebind_updates_;
    }

    void check_step(int step, int level_id, const std::vector<int>& cam_indices, int sh_deg) const {
        TORCH_CHECK(step > 0 && (!workload_.defined() || step < workload_.size(0)),
                    "Step index outside the recorded workload");
        TORCH_CHECK(level_id >= 0 && level_id < levels_.size(), "Invalid RGB image level");
        const auto batch = cam_indices.size();
        TORCH_CHECK(batch == 1 || batch == 2 || batch == 4 || batch == kMaxViews, "Expected a batch of 1, 2, 4 or 8 views");
        TORCH_CHECK(batch <= max_views_, "Batch exceeds session view capacity");
        TORCH_CHECK(sh_deg >= 0 && sh_deg <= 3, "SH degree must be in [0, 3]");
        const auto count = levels_[level_id].targets_u8.size();
        for (int camera : cam_indices)
            TORCH_CHECK(camera >= 0 && camera < count, "Camera index out of range or missing RGB target");
    }

    void run_step(int step, int level_id, const std::vector<int>& cam_indices,
                  int sh_deg, float extent, float compact_box_mult, float eps2d,
                  float lambda_l1, float lambda_dssim, float lambda_l2, float grad_scale,
                  float lr_mean, float lr_scale, float lr_rot, float lr_op, float lr_dc, float lr_rest,
                  float beta1, float beta2, float eps_raw, float inv_root_b2,
                  float scale_reg, float raw_lr_scale, float raw_lr_op, float entropy_weight,
                  float ema_inv_pow, bool collect_stats, bool do_ema, bool freq_step,
                  float freq_op_thresh, float freq_t_thresh, float eta_high, float eta_low,
                  float probe_radius, uint32_t freq_seed) {
        TORCH_CHECK(!capacity_retry_.defined() || submitting_range_ || (image_deferred_ && image_forward_),
                    "Capacity retry is available through run_range or the guarded image boundary");
        const auto launch_stream = image_forward_ ? image_execution_stream() : main_stream_;
        check_step(step, level_id, cam_indices, sh_deg);
        c10::cuda::CUDAGuard guard(means_.device());
        const int B = static_cast<int>(cam_indices.size());
        auto& lv = levels_[level_id];
        const int W = lv.W, H = lv.H;
        const int tw = (W + px2::kTileW - 1) / px2::kTileW;
        const int th = (H + px2::kTileH - 1) / px2::kTileH;
        const int tiles = B * tw * th;
        int tile_bits = 0;
        for (unsigned t = unsigned(std::max(tiles - 1, 1)); t; t >>= 1) ++tile_bits;
        tile_bits = std::max(tile_bits, 1);
        const int depth_bits = 32 - tile_bits;

        int prev_pairs = 0;
        uint32_t prev_ov = 0;
        if (allow_pair_growth_ && mapped_.poll_deferred(step - 2, prev_pairs, prev_ov, false)) {
            if (prev_ov != 0u || prev_pairs > int(pair_cap_ * 0.80)) {
                check_cu(cudaStreamSynchronize(main_stream_), "sync before workspace growth");
                if (prev_ov & 2u) {
                    large_cap_ *= 2;
                    large_tasks_ = at::empty({large_cap_ * 12}, means_.options().dtype(at::kInt));
                    clear_graphs();
                }
                if ((prev_ov & 1u) || prev_pairs > int(pair_cap_ * 0.80)) {
                    ensure_pair_capacity(std::max(pair_cap_ * 2, int(prev_pairs * 1.4)));
                }
                sync_torch_to_main();
            }
        }

        // Reuse a pinned slot only after the GPU has consumed the previous ring.
        if (graph_launches_ > 0 && graph_launches_ % kCtrlRing == 0) synchronize();
        const int ring_slot = (graph_launches_ + 1) & (kCtrlRing - 1);
        StepControl& hc = h_ctrl_ring_[ring_slot];
        hc.n = n_;
        hc.raster_stride = raster_stride();
        hc.moment_stride = moment_stride_;
        hc.step = step;
        hc.gradient_generation = gradient_epoch_.defined() ? ++gradient_generation_ : 0u;
        hc.W = W; hc.H = H; hc.tw = tw; hc.th = th;
        hc.depth_bits = depth_bits;
        bool cold_order = false;
        bool stale_order = false;
        for (int v = 0; v < B; ++v) {
            int cid = cam_indices[v];
            hc.cam_idx[v] = cid;
            hc.targets[v] = lv.targets_u8[cid].data_ptr<uint8_t>();
            hc.freq_maps[v] = (freq_step && !lv.freq_maps.empty())
                ? reinterpret_cast<const __half*>(lv.freq_maps[cid].data_ptr<at::Half>())
                : nullptr;
            if (tile_order_enabled_) {
                hc.tile_order_write[v] = -1;
                auto first = std::find(cam_indices.begin(), cam_indices.begin() + v, cid);
                if (first != cam_indices.begin() + v) {
                    hc.tile_order_read[v] = hc.tile_order_read[first - cam_indices.begin()];
                    continue;
                }
                auto& cache = lv.tile_cache[cid];
                const int base = 2 * cid * tw * th;
                if (cache.slot < 0) {
                    hc.tile_order_read[v] = base;
                    hc.tile_order_write[v] = base;
                    cache = {tile_order_epoch_, 0};
                    cold_order = true;
                } else {
                    hc.tile_order_read[v] = base + cache.slot * tw * th;
                    if (cache.epoch != tile_order_epoch_) {
                        cache = {tile_order_epoch_, cache.slot ^ 1};
                        hc.tile_order_write[v] = base + cache.slot * tw * th;
                        stale_order = true;
                    }
                }
            }
        }
        hc.extent = extent;
        hc.compact_box_mult = compact_box_mult;
        hc.eps2d = eps2d;
        hc.lambda_l1 = lambda_l1;
        hc.lambda_dssim = lambda_dssim;
        hc.lambda_l2 = lambda_l2;
        hc.grad_scale = grad_scale;
        hc.inv_grad_scale = 1.0f / grad_scale;
        hc.lr_mean = lr_mean; hc.lr_scale = lr_scale; hc.lr_rot = lr_rot;
        hc.lr_op = lr_op; hc.lr_dc = lr_dc; hc.lr_rest = lr_rest;
        hc.beta1 = beta1; hc.beta2 = beta2; hc.eps_raw = eps_raw; hc.inv_root_b2 = inv_root_b2;
        hc.scale_reg = scale_reg; hc.raw_lr_scale = raw_lr_scale; hc.raw_lr_op = raw_lr_op;
        hc.align_penalties = align_penalties_;
        hc.clear_absolute_projection_gradients = collect_stats;
        hc.entropy_weight = entropy_weight; hc.ema_inv_pow = ema_inv_pow;
        hc.mapped_slot = mapped_.slot_for(step);
        hc.freq_op_thresh = freq_op_thresh;
        hc.freq_t_thresh = freq_t_thresh;
        hc.freq_grad_thresh2 = frequency_grad_squared_;
        hc.eta_high = eta_high; hc.eta_low = eta_low;
        hc.probe_radius = probe_radius; hc.freq_seed = freq_seed;

        const bool replay_at_step = adam_replay_mode_ == 8
            ? (entropy_weight > 0.f && (step == 451 || step == 651))
            : (step == 650 || step == 901);
        const bool replay = adam_replay_rounds_ > 0 && replay_at_step;
        bool project_step_control = false;
#if defined(LITE_PARITY_PROJECT_STEP_CONTROL) && defined(LITE_PARITY_PUBLISH_RESETS_COUNTERS) && !defined(LITE_PARITY_CAPTURE_STEP_CONTROL)
        project_step_control = (!image_forward_ || image_projection_control_) && !freq_step && adam_replay_rounds_ == 0 && n_ > 0
            && active_projection_grid_ && patch_rebind_graphs_ && separate_projection_cameras_
            && entropy_reciprocals_.defined() && compact_geometry_.defined() && vis_words_.defined()
            && !clear_at_projection_ && !gradient_epoch_.defined();
#endif
        const bool copy_control = !project_step_control;
        if (copy_control)
            check_cu(cudaMemcpyAsync(d_ctrl_, &hc, sizeof(StepControl), cudaMemcpyHostToDevice, launch_stream), "ctrl_h2d");
        if (replay) {
            // Use the same captured producer as the formal training graph, and freeze its optimizer inputs.
            CapturedGraphEntry prefix;
            const auto b = make_buffers(level_id);
            check_cu(cudaStreamBeginCapture(main_stream_, cudaStreamCaptureModeThreadLocal), "adam_prefix_begin");
            record_step_body(b, sh_deg, B, W, H, depth_bits, collect_stats, do_ema, freq_step,
                             cold_order, stale_order,
                             1.0f / grad_scale, freq_t_thresh, main_stream_, true);
            check_cu(cudaStreamEndCapture(main_stream_, &prefix.graph), "adam_prefix_end");
            check_cu(cudaGraphInstantiateWithFlags(&prefix.exec, prefix.graph,
                                                   cudaGraphInstantiateFlagUseNodePriority), "adam_prefix_init");
            check_cu(cudaGraphLaunch(prefix.exec, main_stream_), "adam_prefix_launch");
            replay_adam(step, b, sh_deg, B, collect_stats, do_ema, freq_step);
            prefix.destroy();
            ++graph_instantiations_;
            ++graph_launches_;
            if (allow_pair_growth_) mapped_.mark_submitted(step, main_stream_);
            return;
        }

        uint64_t key = (uint64_t(level_id) & 7ull)
                     | (uint64_t(B / 2) << 3)
                     | ((uint64_t(sh_deg) & 3ull) << 6)
                     | ((uint64_t(collect_stats ? 1 : 0)) << 8)
                     | ((uint64_t(do_ema ? 1 : 0)) << 9)
                     | ((uint64_t(freq_step ? 1 : 0)) << 10)
                     | ((uint64_t(pair_cap_ >> 20) & 255ull) << 11)
                     | (uint64_t(cold_order) << 19) | (uint64_t(stale_order) << 20)
                     | (uint64_t(adam_active_grid_ && !patch_rebind_graphs_ ? adam_grid_blocks() : 0) << 21)
                     | (uint64_t(cached_clear_ && !clear_before_forward_ && !patch_cached_clear_grid()
                                 ? cached_clear_grid_blocks() : 0) << 39)
                     | ((patch_rebind_graphs_ ? 0ull : parameter_bank_) << 56)
                     | (uint64_t(project_step_control) << 57) | (uint64_t(image_forward_) << 58);

        CapturedGraphEntry* hit = nullptr;
        for (auto& e : graph_cache_) {
            if (e.exec && e.key == key && e.grad_scale == grad_scale
                && (!freq_step || e.freq_t_thresh == freq_t_thresh)) {
                e.stamp = ++lru_stamp_;
                hit = &e;
                break;
            }
        }
        if (!hit) {
            CapturedGraphEntry* victim = &graph_cache_[0];
            for (auto& e : graph_cache_) {
                if (!e.exec) { victim = &e; break; }
                if (e.stamp < victim->stamp) victim = &e;
            }
            victim->destroy();
            const SessionBuffers b = make_buffers(level_id);
#ifdef LITE_PARITY_PROJECT_STEP_CONTROL
            victim->project_step_control = project_step_control;
            if (project_step_control) victim->projection_buffers = b;
#endif
            check_cu(cudaStreamBeginCapture(main_stream_, cudaStreamCaptureModeThreadLocal), "begin_capture");
            record_step_body(b, sh_deg, B, W, H, depth_bits, collect_stats, do_ema, freq_step,
                             cold_order, stale_order,
                             1.0f / grad_scale, freq_t_thresh, main_stream_, false,
                             project_step_control ? &hc : nullptr, image_forward_);
            check_cu(cudaStreamEndCapture(main_stream_, &victim->graph), "end_capture");
            if (patch_rebind_graphs_) find_model_nodes(*victim, freq_step, true, !image_forward_);
            check_cu(cudaGraphInstantiateWithFlags(&victim->exec, victim->graph,
                                                   cudaGraphInstantiateFlagUseNodePriority), "instantiate");
            victim->key = key;
            victim->grad_scale = grad_scale;
            victim->freq_t_thresh = freq_t_thresh;
            victim->stamp = ++lru_stamp_;
            ++graph_instantiations_;
            hit = victim;
        }
        if (patch_rebind_graphs_ && (hit->model_revision != model_revision_ ||
            (adam_active_grid_ && hit->adam_node && hit->adam_blocks != adam_grid_blocks()) ||
            (hit->cached_clear_node && hit->cached_clear_blocks != cached_clear_grid_blocks())))
            refresh_model_nodes(*hit, level_id, B);
#ifdef LITE_PARITY_PROJECT_STEP_CONTROL
        if (project_step_control) {
            void* args[] = {&hit->projection_buffers, &d_ctrl_, &hc};
            auto params = hit->projection_params;
            params.kernelParams = args;
            params.extra = nullptr;
            check_cu(cudaGraphExecKernelNodeSetParams(hit->exec, hit->projection_node, &params),
                     "update_projection_control");
        }
#endif
        check_cu(cudaGraphLaunch(hit->exec, launch_stream), "graph_launch");
        ++graph_launches_;
        if (allow_pair_growth_) mapped_.mark_submitted(step, main_stream_);
    }

    struct ScheduledStep {
        int step, level_id, sh_deg;
        std::vector<int> cam_indices;
        float extent, compact_box_mult, eps2d;
        float lambda_l1, lambda_dssim, lambda_l2, grad_scale;
        float lr_mean, lr_scale, lr_rot, lr_op, lr_dc, lr_rest;
        float beta1, beta2, eps_raw, inv_root_b2;
        float scale_reg, raw_lr_scale, raw_lr_op, entropy_weight, ema_inv_pow;
        bool collect_stats, do_ema, freq_step;
        float freq_op_thresh, freq_t_thresh, eta_high, eta_low, probe_radius;
        uint32_t freq_seed;
    };
    std::vector<ScheduledStep> sched_;

    void clear_schedule() { sched_.clear(); }

    void push_schedule_step(
        int step, int level_id, const std::vector<int>& cam_indices,
        int sh_deg, float extent, float compact_box_mult, float eps2d,
        float lambda_l1, float lambda_dssim, float lambda_l2, float grad_scale,
        float lr_mean, float lr_scale, float lr_rot, float lr_op, float lr_dc, float lr_rest,
        float beta1, float beta2, float eps_raw, float inv_root_b2,
        float scale_reg, float raw_lr_scale, float raw_lr_op, float entropy_weight,
        float ema_inv_pow, bool collect_stats, bool do_ema, bool freq_step,
        float freq_op_thresh, float freq_t_thresh, float eta_high, float eta_low,
        float probe_radius, uint32_t freq_seed) {
        sched_.push_back({
            step, level_id, sh_deg, cam_indices, extent, compact_box_mult, eps2d,
            lambda_l1, lambda_dssim, lambda_l2, grad_scale,
            lr_mean, lr_scale, lr_rot, lr_op, lr_dc, lr_rest,
            beta1, beta2, eps_raw, inv_root_b2,
            scale_reg, raw_lr_scale, raw_lr_op, entropy_weight, ema_inv_pow,
            collect_stats, do_ema, freq_step,
            freq_op_thresh, freq_t_thresh, eta_high, eta_low, probe_radius, freq_seed
        });
    }

    void submit_range(int start_idx, int lim) {
        for (int idx = start_idx; idx < lim; ++idx) {
            const auto& s = sched_[idx];
            run_step(s.step, s.level_id, s.cam_indices, s.sh_deg,
                     s.extent, s.compact_box_mult, s.eps2d,
                     s.lambda_l1, s.lambda_dssim, s.lambda_l2, s.grad_scale,
                     s.lr_mean, s.lr_scale, s.lr_rot, s.lr_op, s.lr_dc, s.lr_rest,
                     s.beta1, s.beta2, s.eps_raw, s.inv_root_b2,
                     s.scale_reg, s.raw_lr_scale, s.raw_lr_op, s.entropy_weight, s.ema_inv_pow,
                     s.collect_stats, s.do_ema, s.freq_step,
                     s.freq_op_thresh, s.freq_t_thresh, s.eta_high, s.eta_low,
                     s.probe_radius, s.freq_seed);
        }
    }

    int capacity_retries() const { return capacity_retries_; }

    void run_range(int start_idx, int end_idx) {
        TORCH_CHECK(start_idx >= 0 && end_idx >= start_idx, "Invalid training schedule range");
        const int lim = std::min(end_idx, static_cast<int>(sched_.size()));
        if (!capacity_retry_.defined()) {
            submit_range(start_idx, lim);
            return;
        }

        c10::cuda::CUDAGuard guard(means_.device());
        struct ResetOnExit {
            bool& value;
            ~ResetOnExit() { value = false; }
        } reset{submitting_range_};
        submitting_range_ = true;
        for (int first = start_idx; first < lim;) {
            submit_range(first, lim);
            std::array<int, 4> status{};
            check_cu(cudaMemcpyAsync(status.data(), capacity_retry_.data_ptr<int>(), sizeof(status),
                                     cudaMemcpyDeviceToHost, main_stream_), "read overflow latch");
            check_cu(cudaStreamSynchronize(main_stream_), "sync scheduled range");
            if (!status[0]) return;

            auto retry = std::find_if(sched_.begin() + first, sched_.begin() + lim,
                                      [&](const ScheduledStep& step) { return step.step == status[0]; });
            TORCH_CHECK(retry != sched_.begin() + lim && !(status[3] & ~3),
                        "Unrecoverable intersection overflow at step ", status[0], " with flags ", status[3]);
            ++capacity_retries_;
            if (status[3] & 1) {
                const int64_t minimum = std::max<int64_t>(int64_t(pair_cap_) + 1, status[1]);
                TORCH_CHECK(minimum <= INT32_MAX - 2097152, "Cannot grow the intersection workspace");
                ensure_pair_capacity(int(minimum));
            }
            if (status[3] & 2) {
                const int64_t minimum = std::max(int64_t(large_cap_) * 2, int64_t(status[2]));
                TORCH_CHECK(minimum <= INT32_MAX / 12, "Cannot grow the large-splat workspace");
                large_cap_ = int(minimum);
                large_tasks_ = at::empty({minimum * 12}, means_.options().dtype(at::kInt));
                clear_graphs();
            }
            for (auto& level : levels_)
                for (auto& tile : level.tile_cache) tile.slot = -1;
            sync_torch_to_main();
            check_cu(cudaMemsetAsync(capacity_retry_.data_ptr<int>(), 0, sizeof(status), main_stream_),
                     "reset overflow latch");
            first = int(retry - sched_.begin());
        }
    }

#ifdef LITE_RASTER_IMAGE_PIPELINE
    Tensor image_view(Tensor& buffer, const ScheduledStep& step) {
        const auto& level = levels_[step.level_id];
        const int64_t batch = step.cam_indices.size();
        return buffer.narrow(0, 0, batch * 3 * level.H * level.W).view({batch, 3, level.H, level.W});
    }

    void configure_image_pipeline(bool deferred, bool projection_control) {
        TORCH_CHECK(capacity_retry_.defined() && !image_rgb_.defined(),
                    "Configure capacity retry before initializing the image boundary");
        image_deferred_ = deferred;
        image_projection_control_ = projection_control;
        image_torch_stream_ = c10::cuda::getCurrentCUDAStream().stream();
        if (deferred && !h_image_status_)
            check_cu(cudaHostAlloc(reinterpret_cast<void**>(&h_image_status_), 4 * sizeof(int), cudaHostAllocDefault),
                     "allocate image capacity status");
    }

    void check_image_capacity() {
        if (!image_deferred_) return;
        TORCH_CHECK(pending_image_step_ < 0, "Check image capacity after backward");
        check_cu(cudaMemcpyAsync(h_image_status_, capacity_retry_.data_ptr<int>(), 4 * sizeof(int),
                                 cudaMemcpyDeviceToHost, image_torch_stream_), "read image capacity latch");
        synchronize();
        TORCH_CHECK(!h_image_status_[0], "Image workspace overflow at step ", h_image_status_[0],
                    " (pairs=", h_image_status_[1], ", large overlaps=", h_image_status_[2],
                    ", flags=", h_image_status_[3], "). This fit cannot be exported. "
                    "Rerun with a larger workspace or image_deferred_capacity=false for synchronous recovery.");
    }

    Tensor forward_step(int index) {
        TORCH_CHECK(index >= 0 && index < sched_.size() && pending_image_step_ < 0,
                    "Expected one image forward followed by its backward step");
        TORCH_CHECK(!allow_pair_growth_ && !adam_replay_rounds_,
                    "Image boundary requires latched capacity checking and the ordinary Adam update");
        c10::cuda::CUDAGuard guard(means_.device());
        if (!image_rgb_.defined()) {
            image_rgb_ = at::empty({out_px2_.numel()}, means_.options());
            sync_torch_to_main();
        }
        {
            struct ResetOnExit {
                bool& value;
                ~ResetOnExit() { value = false; }
            } reset{image_forward_};
            image_forward_ = true;
            if (image_deferred_) {
                TORCH_CHECK(c10::cuda::getCurrentCUDAStream().stream() == image_torch_stream_,
                            "The image boundary must run on its configured PyTorch stream");
                submit_range(index, index + 1);
            } else {
                run_range(index, index + 1);
            }
        }
        sync_main_to_torch();
        pending_image_step_ = index;
        return image_view(image_rgb_, sched_[index]);
    }

    Tensor reference_image_grad(int index) {
        TORCH_CHECK(index >= 0 && index == pending_image_step_, "Missing matching image forward");
        c10::cuda::CUDAGuard guard(means_.device());
        const auto& s = sched_[index];
        const auto& level = levels_[s.level_id];
        const auto buffers = make_buffers(s.level_id);
        const int B = s.cam_indices.size();
        if (!image_grad_.defined()) image_grad_ = at::empty_like(image_rgb_);
        const auto stream = image_execution_stream();
        sync_torch_to_main();
        check_cu(fast_loss_px2_u8_ctrl(&buffers, d_ctrl_, B, level.H, level.W, stream),
                 "reference_image_gradient");
        check_cu(instant_unpack_rgb(buffers.dL_dpx2, image_grad_.data_ptr<float>(), B, level.W, level.H,
                                    stream), "unpack_reference_gradient");
        sync_main_to_torch();
        return image_view(image_grad_, s);
    }

    std::pair<Tensor, Tensor> image_loss(int index, const Tensor& rgb,
                                         float l1, float l2, float dssim, bool measure) {
        TORCH_CHECK(index >= 0 && index == pending_image_step_, "Missing matching image forward");
        c10::cuda::CUDAGuard guard(means_.device());
        const auto& s = sched_[index];
        const auto& level = levels_[s.level_id];
        const int64_t B = s.cam_indices.size(), H = level.H, W = level.W;
        TORCH_CHECK(rgb.device() == means_.device() && rgb.scalar_type() == at::kFloat
                    && rgb.sizes() == at::IntArrayRef({B, 3, H, W}), "Expected a matching FP32 RGB image");
        if (!loss_gradient_.defined()) {
            loss_gradient_ = at::empty_like(image_rgb_);
            const auto blocks = ((max_width_ + 27) / 28) * ((max_height_ + 15) / 16) + 1;
            loss_partials_ = at::empty({kMaxViews * 3 * blocks * 2}, means_.options());
            loss_values_ = at::zeros({3}, means_.options());
        }
        std::array<const uint8_t*, kMaxViews> targets{};
        for (int i = 0; i < B; ++i) targets[i] = level.targets_u8[s.cam_indices[i]].data_ptr<uint8_t>();
        const auto stream = c10::cuda::getCurrentCUDAStream().stream();
        auto gradient = image_view(loss_gradient_, s);
        check_cu(instant_image_loss(rgb.data_ptr<float>(), targets.data(), rgb.strides().data(),
                                   gradient.data_ptr<float>(), loss_partials_.data_ptr<float>(),
                                   measure ? loss_values_.data_ptr<float>() : nullptr,
                                   B, H, W, l1, l2, dssim, stream), "rolling RGB loss");
        return {gradient, loss_values_};
    }

    void backward_step(int index, const Tensor& grad, float view_factor) {
        TORCH_CHECK(index >= 0 && index == pending_image_step_, "Missing matching image forward");
        c10::cuda::CUDAGuard guard(means_.device());
        const auto& s = sched_[index];
        const auto& level = levels_[s.level_id];
        const int64_t B = s.cam_indices.size(), H = level.H, W = level.W;
        TORCH_CHECK(grad.device() == means_.device() && grad.scalar_type() == at::kFloat
                    && grad.sizes() == at::IntArrayRef({B, 3, H, W}), "Expected a matching FP32 RGB gradient");
        const auto input = grad.contiguous();
        // Launch on the allocator's current stream and only pass persistent packed
        // storage to the captured graph. The FP32 source can be released on return.
        auto* packed = reinterpret_cast<__half2*>(dL_dpx2_.data_ptr<at::Half>());
        check_cu(instant_pack_grad(input.data_ptr<float>(), packed, B, W, H, s.grad_scale * view_factor,
                                  c10::cuda::getCurrentCUDAStream()), "pack_image_grad");
        sync_torch_to_main();
        const uint64_t key = uint64_t(s.level_id) | (uint64_t(B / 2) << 3) | (uint64_t(s.sh_deg) << 6)
            | (uint64_t(s.collect_stats) << 8) | (uint64_t(s.do_ema) << 9) | (uint64_t(s.freq_step) << 10)
            | (uint64_t(patch_rebind_graphs_ ? 0 : parameter_bank_) << 11)
            | (uint64_t(adam_active_grid_ && !patch_rebind_graphs_ ? adam_grid_blocks() : 0) << 12);
        CapturedGraphEntry* hit = nullptr;
        CapturedGraphEntry* victim = &image_backward_graphs_[0];
        for (auto& graph : image_backward_graphs_) {
            if (graph.exec && graph.key == key && graph.grad_scale == s.grad_scale
                && (!s.freq_step || graph.freq_t_thresh == s.freq_t_thresh)) {
                hit = &graph;
                break;
            }
            if (!graph.exec || (victim->exec && graph.stamp < victim->stamp)) victim = &graph;
        }
        if (!hit) {
            const auto buffers = make_buffers(s.level_id);
            victim->destroy();
            check_cu(cudaStreamBeginCapture(main_stream_, cudaStreamCaptureModeThreadLocal), "image_backward_capture");
            record_backward(buffers, s.sh_deg, B, W, H, s.collect_stats, s.do_ema, s.freq_step,
                            1.f / s.grad_scale, s.freq_t_thresh, main_stream_, false);
            check_cu(cudaStreamEndCapture(main_stream_, &victim->graph), "image_backward_end_capture");
            if (patch_rebind_graphs_) find_model_nodes(*victim, s.freq_step, false, true);
            check_cu(cudaGraphInstantiateWithFlags(&victim->exec, victim->graph,
                                                   cudaGraphInstantiateFlagUseNodePriority), "image_backward_instantiate");
            victim->key = key;
            victim->grad_scale = s.grad_scale;
            victim->freq_t_thresh = s.freq_t_thresh;
            ++graph_instantiations_;
            hit = victim;
        }
        hit->stamp = ++lru_stamp_;
        if (patch_rebind_graphs_ && (hit->model_revision != model_revision_
            || (adam_active_grid_ && hit->adam_blocks != adam_grid_blocks())))
            refresh_model_nodes(*hit, s.level_id, B);
        check_cu(cudaGraphLaunch(hit->exec, image_execution_stream()), "image_backward_graph_launch");
        ++graph_launches_;
        pending_image_step_ = -1;
    }
#endif
