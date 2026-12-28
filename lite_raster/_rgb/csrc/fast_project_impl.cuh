// ============================================================================
// 1. Clear counters + vis_counts
// ============================================================================
__global__ void clear_fast_counters_kernel(int* d_pair_count, int* d_large_count,
                                           uint32_t* d_overflow, int* d_vis_counts, int B,
                                           uint64_t* plan_scratch, const StepControl* ctrl) {
    if (threadIdx.x == 0) {
        *d_pair_count = 0;
        *d_large_count = 0;
        *d_overflow = 0u;
    }
    if (threadIdx.x < B) d_vis_counts[threadIdx.x] = 0;
    if (plan_scratch) {
        const int blocks = px2::parallel_plan_blocks(B * ctrl->tw * ctrl->th);
        if (blocks >= px2::kMinParallelPlanBlocks) {
            for (int word = threadIdx.x; word <= blocks; word += blockDim.x)
                plan_scratch[word] = 0;
        }
    }
}

// ============================================================================
// 2. Cross-camera inline-emit projection + smem camera cache + 2x3 T0/T1 Cov2D
// ============================================================================
template <int B, bool Packed = false>
__device__ __forceinline__ uint8_t visibility_mask(const SessionBuffers& buffers, int row) {
    if constexpr (!Packed)
        if (buffers.vis_words == nullptr) return buffers.vis_bits[row];
    uint32_t visible = 0u;
    #pragma unroll
    for (int cam = 0; cam < B; ++cam) {
        const uint32_t word = buffers.vis_words[cam * buffers.exp_stride + (row >> 5)];
        visible |= ((word >> (row & 31)) & 1u) << cam;
    }
    return static_cast<uint8_t>(visible);
}

__device__ __forceinline__ int probe_slot(const SessionBuffers& buffers, int row) {
    return buffers.probe_slots ? buffers.probe_slots[row] : row;
}

__device__ __forceinline__ void store_inline_pair(uint64_t* keys, int slot, uint64_t key) {
    __stcs(keys + slot, key);
}

#ifndef LITE_PARITY_PROJECT_RESIDENT_BLOCKS
#define LITE_PARITY_PROJECT_RESIDENT_BLOCKS 12
#endif

template <int ShDeg, int B, bool WriteZ, bool SeparateCameras = false, bool InterleavedViews = false,
          bool SingleRowBlock = false, bool PackedFootprint = false>
__global__ __launch_bounds__((InterleavedViews ? 64 : 128),
                             (InterleavedViews ? LITE_PARITY_PROJECT_RESIDENT_BLOCKS : 6))
void fast_project_and_emit_kernel(SessionBuffers buf, const StepControl* __restrict__ ctrl) {
    static_assert(!InterleavedViews || SeparateCameras);
    static_assert(!SingleRowBlock || InterleavedViews);
    static_assert(!PackedFootprint || InterleavedViews);
    constexpr int threads = InterleavedViews ? 64 : 128;
    constexpr int warps = threads / 32;
    constexpr bool SkipInsideProjectionBound = false;
    constexpr bool StageSpans = false;
    const int n = ctrl->n;
    const int row_block = InterleavedViews ? int(blockIdx.x) / B : int(blockIdx.x);
    const int row_blocks = InterleavedViews ? int(gridDim.x) / B : int(gridDim.x);
    if constexpr (InterleavedViews)
        if (row_block * threads >= n) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ int warp_totals[warps];
    __shared__ int s_pair_base;
    // Only medium and large footprints need to retain ellipse data during SH evaluation.
    __shared__ volatile float s_spans[StageSpans ? 9 : 1][StageSpans ? threads : 1];
    __shared__ planar_adam::ShRestExponent s_rexp[warps][planar_adam::kShRestExpStride];
    constexpr int stage_cameras = SeparateCameras ? 1 : B;
    __shared__ CamCache s_cams[stage_cameras];
    const int camera_base = InterleavedViews ? int(blockIdx.x) % B : (SeparateCameras ? int(blockIdx.y) : 0);

    const int W = ctrl->W, H = ctrl->H;
    if (tid < stage_cameras) {
        load_cam_cache(s_cams[tid], buf, ctrl->cam_idx[camera_base + tid], W, H);
    }
    __syncthreads();

    const float compact = ctrl->compact_box_mult;
    const float min_op = (compact < 1.0f) ? (1.f / 256.f) : (1.f / 255.f);
    const int tw = ctrl->tw, th = ctrl->th;
    const int depth_bits = ctrl->depth_bits;
    const int tile_shift = 32 + depth_bits;
    const float extent = ctrl->extent;
    const float eps2d = ctrl->eps2d;
    const uint32_t max_bin = (1u << depth_bits) - 1u;

    for (int i_base = row_block * threads; i_base < n;
         i_base = SingleRowBlock ? n : i_base + row_blocks * threads) {
        const int i = i_base + tid;
        const bool in_range = (i < n);
        const int blk = i >> 5;
        if constexpr (ShDeg > 0) {
            if (lane < 15 && blk < buf.exp_stride) {
                const auto* exponents = reinterpret_cast<const planar_adam::ShRestExponent*>(buf.sh_rest_exp);
                s_rexp[warp][lane] = exponents[int64_t(blk) * planar_adam::kShRestExpStride + lane];
            }
            __syncwarp();
        }

        V3 mean(0.f);
        float base_alpha = 0.f;
        float ext_max = 0.f;

        if (in_range) {
            mean = load_model_triplet(buf.means + 3 * i);
            base_alpha = sigmoidf_fast(buf.opacities[i]);
            if constexpr (!SkipInsideProjectionBound) {
                if (base_alpha >= min_op)
                    ext_max = fminf(3.33f, sqrtf(fmaxf(0.f, compact * 2.f * __logf(base_alpha / min_op))));
            }
        }

        const bool alpha_ok = in_range && (base_alpha >= min_op);
        bool have_scale = false;
        V3 s_exp(0.f);
        float smax2 = 0.f;
        bool have_M = false;
        V3 m0(0.f), m1(0.f), m2(0.f);
        float dc_r = 0.f, dc_g = 0.f, dc_b = 0.f;
        bool have_dc = false;

        uint8_t my_vis = 0u;

        #pragma unroll 1
        for (int slot_camera = 0; slot_camera < stage_cameras; ++slot_camera) {
            const int cam = camera_base + slot_camera;
            const CamCache& cc = s_cams[slot_camera];
            bool visible = false;
            InlineTilePlan tm{};
            int packed_count = 0;
            bool packed_large = false;
            float2 xy_out{};
            float3 conic_out{};
            uint32_t q_depth = 0u;

            if (alpha_ok) {
                const float mz = glm::dot(cc.w2, mean) + cc.t.z;
                if (mz >= 0.01f && mz <= 1e10f) {
                    const float mx = glm::dot(cc.w0, mean) + cc.t.x;
                    const float my = glm::dot(cc.w1, mean) + cc.t.y;
                    if (!have_scale) {
                        const V3 raw_s = load_model_triplet(buf.scales + 3 * i);
                        s_exp = V3(__expf(raw_s.x), __expf(raw_s.y), __expf(raw_s.z));
                        if constexpr (!SkipInsideProjectionBound) {
                            const float sm = fmaxf(s_exp.x, fmaxf(s_exp.y, s_exp.z));
                            smax2 = sm * sm;
                        }
                        have_scale = true;
                    }
                    const float rz = __fdividef(1.f, mz);
                    const float rx_r = mx * rz, ry_r = my * rz;
                    const float px = cc.fx * rx_r + cc.cx;
                    const float py = cc.fy * ry_r + cc.cy;
                    const float tx_c = fminf(cc.lx_p, fmaxf(-cc.lx_n, rx_r));
                    const float ty_c = fminf(cc.ly_p, fmaxf(-cc.ly_n, ry_r));
                    bool inside_bound = false;
                    if constexpr (SkipInsideProjectionBound)
                        inside_bound = px >= 0.f && px < float(W) && py >= 0.f && py < float(H);
                    if (!inside_bound) {
                        if constexpr (SkipInsideProjectionBound) {
                            const float sm = fmaxf(s_exp.x, fmaxf(s_exp.y, s_exp.z));
                            smax2 = sm * sm;
                            ext_max = fminf(3.33f, sqrtf(fmaxf(0.f, compact * 2.f * __logf(base_alpha / min_op))));
                        }
                        const float rx_ub = ext_max * sqrtf(fmaf(smax2 * (cc.fx * rz) * (cc.fx * rz), fmaf(tx_c, tx_c, 1.f), eps2d)) + 1.f;
                        const float ry_ub = ext_max * sqrtf(fmaf(smax2 * (cc.fy * rz) * (cc.fy * rz), fmaf(ty_c, ty_c, 1.f), eps2d)) + 1.f;
                        inside_bound = px + rx_ub > 0.f && px - rx_ub < float(W) &&
                                       py + ry_ub > 0.f && py - ry_ub < float(H);
                    }
                    if (inside_bound) {
                        if (!have_M) {
                            const V4 quat = load_model_rotation(buf.rotations + 4 * i);
                            const M3 axes = quat_to_rotmat(quat);
                            m0 = axes[0] * s_exp.x;
                            m1 = axes[1] * s_exp.y;
                            m2 = axes[2] * s_exp.z;
                            have_M = true;
                        }
                        // Compact 2x3 T0/T1 Cov2D projection (ZERO 3x3 R*cov*R^T!)
                        const V3 T0 = (cc.fx * rz) * (cc.w0 - tx_c * cc.w2);
                        const V3 T1 = (cc.fy * rz) * (cc.w1 - ty_c * cc.w2);
                        const V3 u0(glm::dot(m0, T0), glm::dot(m1, T0), glm::dot(m2, T0));
                        const V3 u1(glm::dot(m0, T1), glm::dot(m1, T1), glm::dot(m2, T1));
                        const float a0 = glm::dot(u0, u0);
                        const float b0 = glm::dot(u0, u1);
                        const float c0 = glm::dot(u1, u1);
                        const float a = a0 + eps2d, c = c0 + eps2d;
                        const float det_orig = a0 * c0 - b0 * b0;
                        const float det = a * c - b0 * b0;
                        if (det > 0.f) {
                            const float inv_det = __fdividef(1.f, det);
                            const float comp = sqrtf(fmaxf(0.f, det_orig * inv_det));
                            const float eff_op = base_alpha * comp;
                            if (eff_op >= min_op) {
                                const float inv00 = c * inv_det;
                                const float inv01 = -b0 * inv_det;
                                const float inv11 = a * inv_det;
                                const float capped_op = fminf(eff_op, px2::kMaxAlpha);
                                float t_full = 0.f;
                                bool pixel_box_touched = true;
                                if constexpr (!PackedFootprint) {
                                    t_full = 2.f * __logf(eff_op / min_op);
                                    const float ext_f = sqrtf(fmaxf(0.f, t_full)) + 0.05f;
                                    const float fx_r = ext_f * sqrtf(fmaxf(a, 0.f));
                                    const float fy_r = ext_f * sqrtf(fmaxf(c, 0.f));
                                    const int pmin_x = max(0, __float2int_ru(px - 0.5f - fx_r));
                                    const int pmax_x = min(W - 1, __float2int_rd(px - 0.5f + fx_r));
                                    const int pmin_y = max(0, __float2int_ru(py - 0.5f - fy_r));
                                    const int pmax_y = min(H - 1, __float2int_rd(py - 0.5f + fy_r));
                                    pixel_box_touched = pmin_x <= pmax_x && pmin_y <= pmax_y;
                                }
                                if (pixel_box_touched) {
                                    const int64_t gid = int64_t(cam) * ctrl->raster_stride + i;
                                    if constexpr (PackedFootprint) {
                                        constexpr float scale = -px2::kHalfLog2e;
                                        const px2::Px2CompactGeometry compact_record{
                                            make_float2(px, py), __floats2half2_rn(scale * inv00, scale * inv01),
                                            __floats2half2_rn(scale * inv11, capped_op)};
                                        const PackedBinningEllipse ellipse = unpack_binning_ellipse(compact_record);
                                        const auto plan = plan_packed_tiles(ellipse, min_op, tw, th, compact);
                                        packed_count = plan.count;
                                        packed_large = plan.mode == 4u;
                                        tm.mode = plan.mode;
                                        if (tm.mode != 0u) buf.compact_geometry[gid] = compact_record;
                                    } else {
                                        tm = plan_inline_analytical_tiles(
                                            make_float2(px, py), inv00, inv01, inv11, a, c, inv_det,
                                            t_full, tw, th, compact);
                                    }
                                    if (tm.mode != 0u) {
                                        visible = true;
                                        my_vis |= uint8_t(1u << cam);
                                        if constexpr (StageSpans) {
                                            if (tm.mode >= 3u) {
                                                s_spans[0][tid] = px;
                                                s_spans[1][tid] = py;
                                                s_spans[2][tid] = inv00;
                                                s_spans[3][tid] = inv01;
                                                s_spans[4][tid] = inv11;
                                                s_spans[5][tid] = tm.t;
                                                s_spans[6][tid] = tm.ext_x;
                                                s_spans[7][tid] = tm.ext_y;
                                                s_spans[8][tid] = tm.disc;
                                            }
                                            tm.t = tm.ext_x = tm.ext_y = tm.disc = 0.f;
                                        } else if constexpr (!PackedFootprint) {
                                            xy_out = make_float2(px, py);
                                            conic_out = make_float3(inv00, inv01, inv11);
                                        }

                                        const uint32_t q = static_cast<uint32_t>(
                                            __fdividef(mz, mz + extent) * float(1u << depth_bits));
                                        q_depth = (q < max_bin) ? q : max_bin;

                                        if (!have_dc) {
                                            const int64_t ss = buf.cap;
                                            dc_r = kShC0 * buf.sh_dc[0 * ss + i] + 0.5f;
                                            dc_g = kShC0 * buf.sh_dc[1 * ss + i] + 0.5f;
                                            dc_b = kShC0 * buf.sh_dc[2 * ss + i] + 0.5f;
                                            have_dc = true;
                                        }
                                        float r = dc_r, g = dc_g, b_col = dc_b;
                                        if constexpr (ShDeg > 0) {
                                            const float dx = mean.x - cc.center.x;
                                            const float dy = mean.y - cc.center.y;
                                            const float dz = mean.z - cc.center.z;
                                            const float inv_len = rsqrtf(dx * dx + dy * dy + dz * dz + 1e-12f);
                                            eval_sh_and_accum<ShDeg>(
                                                dx * inv_len, dy * inv_len, dz * inv_len,
                                                buf.sh_rest_rg, buf.sh_rest_b, ctrl->moment_stride, i, s_rexp[warp],
                                                r, g, b_col);
                                        }
                                        const uint8_t cbits = (r < 0.f ? 1u : 0u) | (g < 0.f ? 2u : 0u) | (b_col < 0.f ? 4u : 0u);
                                        r = fmaxf(r, 0.f); g = fmaxf(g, 0.f); b_col = fmaxf(b_col, 0.f);

                                        px2::Px2Splat sp;
                                        sp.xy = make_float2(px, py);
                                        sp.c0 = inv00; sp.c1 = inv01; sp.c2 = inv11;
                                        sp.gid = static_cast<int32_t>(gid);
                                        sp.rg = __floats2half2_rn(r, g);
                                        sp.bo = __floats2half2_rn(b_col, __log2f(capped_op));
                                        if constexpr (PackedFootprint) {
                                            buf.compact_color[gid] = {sp.rg, sp.bo};
                                            if constexpr (WriteZ) buf.splats[gid] = sp;
                                        } else {
                                            if (buf.compact_geometry) {
                                                const float scale = -px2::kHalfLog2e;
                                                buf.compact_geometry[gid] = {
                                                    sp.xy, __floats2half2_rn(scale * sp.c0, scale * sp.c1),
                                                    __floats2half2_rn(scale * sp.c2, capped_op)};
                                                buf.compact_color[gid] = {sp.rg, sp.bo};
                                            }
                                            if (WriteZ || !buf.compact_geometry) buf.splats[gid] = sp;
                                        }
                                        __stcs(buf.clamp_bits + gid, cbits);
                                        if constexpr (WriteZ) __stcs(buf.z_view + gid, mz);
                                        if (buf.clear_gradients_at_projection && !buf.gradient_epoch) {
                                            const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
                                            auto* gradients = reinterpret_cast<float4*>(buf.d_packed + gid);
                                            gradients[0] = zero;
                                            gradients[1] = zero;
                                            if (ctrl->clear_absolute_projection_gradients)
                                                reinterpret_cast<float2*>(buf.d_absgrad)[gid] = make_float2(0.f, 0.f);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            const uint32_t vmask = __ballot_sync(0xffffffffu, visible);
            if (buf.vis_words && lane == 0 && blk < buf.exp_stride)
                buf.vis_words[cam * buf.exp_stride + blk] = vmask;
            if (lane == 0 && vmask != 0u
            ) {
                atomicAdd(buf.d_vis_counts + cam, __popc(vmask));
            }

            const uint32_t cam_tile_base = uint32_t(cam * tw * th);
            const uint32_t gid_u32 = static_cast<uint32_t>(cam * ctrl->raster_stride + i);
            const int emit_cnt = PackedFootprint ? packed_count : ((visible && tm.mode < 4u) ? tm.count : 0);
            int packed_slot = -1;
            int prefix = emit_cnt;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int up = __shfl_up_sync(0xffffffffu, prefix, d);
                if (lane >= d) prefix += up;
            }
            if (lane == 31) warp_totals[warp] = prefix;
            __syncthreads();

            int block_total = 0, warp_off = 0;
            #pragma unroll
            for (int w = 0; w < warps; ++w) {
                if (w == warp) warp_off = block_total;
                block_total += warp_totals[w];
            }
            if (block_total > 0) {
                if (tid == 0) s_pair_base = atomicAdd(buf.d_pair_count, block_total);
                __syncthreads();
                if (emit_cnt > 0) {
                    int slot = s_pair_base + warp_off + prefix - emit_cnt;
                    if (slot + emit_cnt <= buf.pair_cap) {
                        const uint64_t row_depth = (uint64_t(q_depth) << 32) | uint64_t(gid_u32);
                        if constexpr (PackedFootprint) {
                            if (packed_large) {
                                packed_slot = slot;
                            } else {
                                const auto ellipse = unpack_binning_ellipse(buf.compact_geometry[gid_u32]);
                                auto bounds = plan_packed_tiles<true>(ellipse, min_op, tw, th, compact);
                                if (bounds.mode == 1u) {
                                    const uint32_t tile = cam_tile_base + uint32_t(bounds.ry0 * tw + bounds.rx0);
                                    store_inline_pair(buf.keys_a, slot, (uint64_t(tile) << tile_shift) | row_depth);
                                } else {
                                    bounds.count = packed_count;
                                    emit_inline_analytical_tiles(
                                        bounds, ellipse.centre, ellipse.conic.x, ellipse.conic.y, ellipse.conic.z,
                                        cam_tile_base, tw, tile_shift, row_depth, buf.keys_a, slot, buf.d_overflow);
                                }
                            }
                        } else if (tm.mode == 1u) {
                            const uint32_t tid_key = cam_tile_base + uint32_t(tm.ry0 * tw + tm.rx0);
                            store_inline_pair(buf.keys_a, slot, (uint64_t(tid_key) << tile_shift) | row_depth);
                        } else if (tm.mode == 2u) {
                            uint32_t m = tm.mask;
                            while (m) {
                                const int bit = __ffs(m) - 1;
                                m &= m - 1;
                                const int tx = tm.rx0 + (bit & 3);
                                const int ty = tm.ry0 + (bit >> 2);
                                const uint32_t tid_key = cam_tile_base + uint32_t(ty * tw + tx);
                                store_inline_pair(buf.keys_a, slot++, (uint64_t(tid_key) << tile_shift) | row_depth);
                            }
                        } else {
                            if constexpr (StageSpans) {
                                xy_out = make_float2(s_spans[0][tid], s_spans[1][tid]);
                                conic_out = make_float3(s_spans[2][tid], s_spans[3][tid], s_spans[4][tid]);
                                tm.t = s_spans[5][tid];
                                tm.ext_x = s_spans[6][tid];
                                tm.ext_y = s_spans[7][tid];
                                tm.disc = s_spans[8][tid];
                            }
                            emit_inline_analytical_tiles(
                                tm, xy_out, conic_out.x, conic_out.y, conic_out.z,
                                cam_tile_base, tw, tile_shift, row_depth, buf.keys_a, slot, buf.d_overflow);
                        }
                    } else {
                        atomicOr(buf.d_overflow, 1u);
                    }
                }
            }
            __syncthreads();

            const bool is_large = PackedFootprint ? packed_large && (packed_count == 0 || packed_slot >= 0)
                : (visible && tm.mode == 4u);
            const uint32_t lmask = __ballot_sync(0xffffffffu, is_large);
            if (lmask) {
                int lbase = 0;
                if (lane == 0) lbase = atomicAdd(buf.d_large_count, __popc(lmask));
                lbase = __shfl_sync(0xffffffffu, lbase, 0);
                if (is_large) {
                    const int lslot = lbase + __popc(lmask & ((1u << lane) - 1u));
                    if (lslot < buf.large_cap) {
                        if constexpr (PackedFootprint) {
                            auto* tasks = static_cast<PackedWalkRequest*>(buf.large_tasks);
                            tasks[lslot] = {gid_u32, q_depth, packed_slot, packed_count};
                        } else {
                            auto* tasks = static_cast<LargeSplatTask*>(buf.large_tasks);
                            if constexpr (StageSpans) {
                                xy_out = make_float2(s_spans[0][tid], s_spans[1][tid]);
                                conic_out = make_float3(s_spans[2][tid], s_spans[3][tid], s_spans[4][tid]);
                                tm.t = s_spans[5][tid];
                            }
                            tasks[lslot] = {
                                xy_out, conic_out.x, conic_out.y, conic_out.z, tm.t,
                                cam_tile_base, gid_u32, q_depth,
                                uint16_t(tm.rx0), uint16_t(tm.rx1), uint16_t(tm.ry0), uint16_t(tm.ry1)
                            };
                        }
                    } else {
                        atomicOr(buf.d_overflow, 2u);
                    }
                }
            }
        }

        if (in_range) {
            if constexpr (!SeparateCameras) {
                if (!buf.vis_words) buf.vis_bits[i] = my_vis;
            }
            if ((buf.clear_gradients_at_projection || buf.gradient_epoch)
                && (SeparateCameras ? camera_base == 0 : my_vis != 0u))
                buf.d_opacity[i] = 0.f;
        }
    }
}

#if defined(LITE_PARITY_SINGLE_VIEW_PACKED_PROJECT) && defined(LITE_PARITY_INTERLEAVED_PROJECTION)
template <int ShDeg, int Views>
__device__ __forceinline__
void project_one_view(const SessionBuffers& buf, const StepControl* __restrict__ ctrl) {
    constexpr int threads = 64;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int view = blockIdx.x % Views;
    const int row = (blockIdx.x / Views) * threads + tid;
    if (row - tid >= ctrl->n) return;
    const int block = row >> 5;
    const int width = ctrl->W, height = ctrl->H;
    const int tw = ctrl->tw, th = ctrl->th;
    const float compact = ctrl->compact_box_mult;
    const float min_opacity = compact < 1.0f ? 1.f / 256.f : 1.f / 255.f;
    const uint32_t gid = uint32_t(view * ctrl->raster_stride + row);
    const uint32_t tile_base = uint32_t(view * tw * th);
    const int tile_shift = 32 + ctrl->depth_bits;

    __shared__ CamCache camera;
    __shared__ int warp_counts[2];
    __shared__ int block_offset;
    __shared__ planar_adam::ShRestExponent sh_exp[2][planar_adam::kShRestExpStride];
    if (tid == 0)
        load_cam_cache(camera, buf, ctrl->cam_idx[view], width, height);
    if constexpr (ShDeg > 0) {
        if (lane < 15 && block < buf.exp_stride) {
            const auto* records = reinterpret_cast<const planar_adam::ShRestExponent*>(buf.sh_rest_exp);
            sh_exp[warp][lane] = records[int64_t(block) * planar_adam::kShRestExpStride + lane];
        }
    }
    __syncthreads();

    int count = 0;
    uint32_t depth = 0;
    bool visible = false, large = false;
    if (row < ctrl->n) {
        const V3 mean = load_model_triplet(buf.means + 3 * row);
        const float z = glm::dot(camera.w2, mean) + camera.t.z;
        if (z >= 0.01f && z <= 1e10f) {
            const float inverse_z = __fdividef(1.f, z);
            const float xz = (glm::dot(camera.w0, mean) + camera.t.x) * inverse_z;
            const float yz = (glm::dot(camera.w1, mean) + camera.t.y) * inverse_z;
            const float2 centre = make_float2(camera.fx * xz + camera.cx, camera.fy * yz + camera.cy);
            const float opacity = sigmoidf_fast(buf.opacities[row]);
            if (opacity >= min_opacity) {
                const V3 raw_scale = load_model_triplet(buf.scales + 3 * row);
                const V3 scale(__expf(raw_scale.x), __expf(raw_scale.y), __expf(raw_scale.z));
                const float clipped_x = fminf(camera.lx_p, fmaxf(-camera.lx_n, xz));
                const float clipped_y = fminf(camera.ly_p, fmaxf(-camera.ly_n, yz));
                const float fxz = camera.fx * inverse_z, fyz = camera.fy * inverse_z;
                const float blur = ctrl->eps2d;
                bool in_bounds = centre.x >= 0.f && centre.x < float(width)
                              && centre.y >= 0.f && centre.y < float(height);
                if (!in_bounds) {
                    const float s = fmaxf(scale.x, fmaxf(scale.y, scale.z));
                    const float support = fminf(3.33f, sqrtf(fmaxf(
                        0.f, 2.f * compact * __logf(opacity / min_opacity))));
                    const float ex = support * sqrtf(fmaf((s * fxz) * (s * fxz),
                                                  fmaf(clipped_x, clipped_x, 1.f), blur)) + 1.f;
                    const float ey = support * sqrtf(fmaf((s * fyz) * (s * fyz),
                                                  fmaf(clipped_y, clipped_y, 1.f), blur)) + 1.f;
                    in_bounds = centre.x + ex > 0.f && centre.x - ex < float(width)
                             && centre.y + ey > 0.f && centre.y - ey < float(height);
                }
                if (in_bounds) {
                    const M3 rotation = quat_to_rotmat(load_model_rotation(buf.rotations + 4 * row));
                    const V3 u = fxz * (camera.w0 - clipped_x * camera.w2);
                    const V3 v = fyz * (camera.w1 - clipped_y * camera.w2);
                    const V3 x(
                        glm::dot(rotation[0] * scale.x, u), glm::dot(rotation[1] * scale.y, u),
                        glm::dot(rotation[2] * scale.z, u));
                    const V3 y(
                        glm::dot(rotation[0] * scale.x, v), glm::dot(rotation[1] * scale.y, v),
                        glm::dot(rotation[2] * scale.z, v));
                    const float a = glm::dot(x, x);
                    const float b = glm::dot(x, y);
                    const float c = glm::dot(y, y);
                    const float determinant = (a + blur) * (c + blur) - b * b;
                    if (determinant > 0.f) {
                        const float inverse_det = __fdividef(1.f, determinant);
                        const float filtered = opacity * sqrtf(fmaxf(0.f, (a * c - b * b) * inverse_det));
                        if (filtered >= min_opacity) {
                            constexpr float log_scale = -px2::kHalfLog2e;
                            const float clipped_opacity = fminf(filtered, px2::kMaxAlpha);
                            const px2::Px2CompactGeometry geometry{
                                centre, __floats2half2_rn(log_scale * ((c + blur) * inverse_det),
                                                         log_scale * (-b * inverse_det)),
                                __floats2half2_rn(log_scale * ((a + blur) * inverse_det), clipped_opacity)
                            };
                            const auto footprint = plan_packed_tiles(
                                unpack_binning_ellipse(geometry), min_opacity, tw, th, compact);
                            visible = footprint.mode != 0u;
                            large = footprint.mode == 4u;
                            count = footprint.count;
                            if (visible) {
                                buf.compact_geometry[gid] = geometry;
                                const uint32_t bins = 1u << ctrl->depth_bits;
                                depth = min(bins - 1, uint32_t(__fdividef(z, z + ctrl->extent) * float(bins)));
                                const int64_t plane = buf.cap;
                                float red = fmaf(kShC0, buf.sh_dc[row], 0.5f);
                                float green = fmaf(kShC0, buf.sh_dc[plane + row], 0.5f);
                                float blue = fmaf(kShC0, buf.sh_dc[2 * plane + row], 0.5f);
                                if constexpr (ShDeg > 0) {
                                    const V3 ray = mean - camera.center;
                                    const float inv_length = rsqrtf(glm::dot(ray, ray) + 1e-12f);
                                    eval_sh_and_accum<ShDeg>(
                                        ray.x * inv_length, ray.y * inv_length, ray.z * inv_length,
                                        buf.sh_rest_rg, buf.sh_rest_b, ctrl->moment_stride, row,
                                        sh_exp[warp], red, green, blue);
                                }
                                const uint8_t clamp = (red < 0.f ? 1u : 0u) | (green < 0.f ? 2u : 0u)
                                                    | (blue < 0.f ? 4u : 0u);
                                __stcs(buf.clamp_bits + gid, clamp);
                                buf.compact_color[gid] = {__floats2half2_rn(fmaxf(red, 0.f), fmaxf(green, 0.f)),
                                    __floats2half2_rn(fmaxf(blue, 0.f), __log2f(clipped_opacity))};
                            }
                        }
                    }
                }
            }
        }
    }
    const uint32_t flags = __ballot_sync(0xffffffffu, visible);
    if (lane == 0 && block < buf.exp_stride) {
        buf.vis_words[view * buf.exp_stride + block] = flags;
        if (flags) atomicAdd(buf.d_vis_counts + view, __popc(flags));
    }

    int inclusive = count;
    if (__any_sync(0xffffffffu, count != 0)) {
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int other = __shfl_up_sync(0xffffffffu, inclusive, offset);
            if (lane >= offset) inclusive += other;
        }
    }
    if (lane == 31) warp_counts[warp] = inclusive;
    __syncthreads();
    const int total = warp_counts[0] + warp_counts[1];
    if (tid == 0) block_offset = total ? atomicAdd(buf.d_pair_count, total) : 0;
    __syncthreads();
    const int first = block_offset + (warp ? warp_counts[0] : 0) + inclusive - count;
    const bool fits = count == 0 || (first >= 0 && first <= buf.pair_cap - count);
    if (!fits) atomicOr(buf.d_overflow, 1u);
    if (count > 0 && fits && !large) {
        const auto ellipse = unpack_binning_ellipse(buf.compact_geometry[gid]);
        auto footprint = plan_packed_tiles<true>(ellipse, min_opacity, tw, th, compact);
        const uint64_t payload = (uint64_t(depth) << 32) | gid;
        if (footprint.mode == 1u) {
            const uint32_t tile = tile_base + uint32_t(footprint.ry0 * tw + footprint.rx0);
            store_inline_pair(buf.keys_a, first, (uint64_t(tile) << tile_shift) | payload);
        } else {
            footprint.count = count;
            emit_inline_analytical_tiles(footprint, ellipse.centre, ellipse.conic.x, ellipse.conic.y, ellipse.conic.z,
                                         tile_base, tw, tile_shift, payload, buf.keys_a, first, buf.d_overflow);
        }
    }
    const bool queue = large && fits;
    const uint32_t queued = __ballot_sync(0xffffffffu, queue);
    if (queued) {
        int base = lane == 0 ? atomicAdd(buf.d_large_count, __popc(queued)) : 0;
        base = __shfl_sync(0xffffffffu, base, 0);
        if (queue) {
            const int slot = base + __popc(queued & ((1u << lane) - 1u));
            if (slot < buf.large_cap)
                static_cast<PackedWalkRequest*>(buf.large_tasks)[slot] = {gid, depth, first, count};
            else
                atomicOr(buf.d_overflow, 2u);
        }
    }
}

template <int ShDeg, int Views>
__global__ __launch_bounds__(64)
void single_view_fast_project_and_emit_kernel(const __grid_constant__ SessionBuffers buf,
                                               const StepControl* __restrict__ ctrl) {
    project_one_view<ShDeg, Views>(buf, ctrl);
}

#ifdef LITE_PARITY_PROJECT_STEP_CONTROL
template <int ShDeg, int Views>
__global__ __launch_bounds__(64)
void single_view_control_fast_project_and_emit_kernel(const __grid_constant__ SessionBuffers buf,
                                                       StepControl* __restrict__ next_ctrl,
                                                       const __grid_constant__ StepControl control) {
    // Every CTA uses the immutable launch parameters. Later graph nodes use
    // the ordinary device control record, after the projection node finishes.
    if (blockIdx.x == 0 && threadIdx.x == 0) *next_ctrl = control;
    project_one_view<ShDeg, Views>(buf, &control);
}
#endif
#endif

// Analytical slice-walk for >32-tile / >12-slice splats: 1 sqrtf per grid line!
template <bool PackedFootprint = false>
__global__ __launch_bounds__(128)
void fast_walk_large_kernel(SessionBuffers buf, const StepControl* __restrict__ ctrl) {
    const int raw_large = *buf.d_large_count;
    if (raw_large <= 0) return;
    if (raw_large > buf.large_cap) {
        if (blockIdx.x == 0 && threadIdx.x == 0) atomicOr(buf.d_overflow, 2u);
        return;
    }
    const int tw = ctrl->tw;
    const int depth_bits = ctrl->depth_bits;
    const int tile_shift = 32 + depth_bits;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float2 s_lines[129];
    __shared__ int s_v0[128];
    __shared__ int s_cnt[128];
    __shared__ int s_off[128];
    __shared__ int warp_totals[4];
    __shared__ int s_base;

    const auto* tasks = static_cast<const LargeSplatTask*>(buf.large_tasks);
    for (int task_id = blockIdx.x; task_id < raw_large; task_id += gridDim.x) {
        LargeSplatTask task;
        PackedWalkRequest request{};
        InlineTilePlan bounds{};
        if constexpr (PackedFootprint) {
            request = static_cast<const PackedWalkRequest*>(buf.large_tasks)[task_id];
            const auto ellipse = unpack_binning_ellipse(buf.compact_geometry[request.row]);
            const float compact = ctrl->compact_box_mult;
            const float min_op = (compact < 1.0f) ? (1.f / 256.f) : (1.f / 255.f);
            const int th = ctrl->th;
            bounds = plan_packed_tiles<true>(ellipse, min_op, tw, th, compact);
            const uint32_t cam_tile_base = request.row / ctrl->raster_stride * tw * th;
            task = {
                ellipse.centre, ellipse.conic.x, ellipse.conic.y, ellipse.conic.z, bounds.t,
                cam_tile_base, request.row, request.depth, uint16_t(bounds.rx0), uint16_t(bounds.rx1),
                uint16_t(bounds.ry0), uint16_t(bounds.ry1)
            };
        } else {
            task = tasks[task_id];
        }
        const int x_span = int(task.rx1) - int(task.rx0);
        const int y_span = int(task.ry1) - int(task.ry0);
        const bool along_y = (y_span <= x_span);

        const int u_start = along_y ? int(task.ry0) : int(task.rx0);
        const int slices = along_y ? y_span : x_span;
        const int v_min_t = along_y ? int(task.rx0) : int(task.ry0);
        const int v_max_t = along_y ? int(task.rx1) : int(task.ry1);

        const float au = along_y ? task.C : task.A;
        const float av = along_y ? task.A : task.C;
        const float inv_av = __fdividef(1.f, av);
        const float disc = PackedFootprint ? bounds.disc : task.B * task.B - task.A * task.C;
        const float inv_neg_disc = __fdividef(1.f, fmaxf(1e-20f, -disc));
        const float pu = along_y ? task.mean2d.y : task.mean2d.x;
        const float pv = along_y ? task.mean2d.x : task.mean2d.y;
        const float ext_u = PackedFootprint ? (along_y ? bounds.ext_y : bounds.ext_x)
            : sqrtf(fmaxf(0.f, task.t * av * inv_neg_disc));
        const float ext_v = PackedFootprint ? (along_y ? bounds.ext_x : bounds.ext_y)
            : sqrtf(fmaxf(0.f, task.t * au * inv_neg_disc));
        const float u_lo = pu - ext_u, u_hi = pu + ext_u;
        const float v_lo = pv - ext_v, v_hi = pv + ext_v;
        const float shift_u = task.B * ext_v * __fdividef(1.f, au);
        const float u_at_vlo = pu + shift_u;
        const float u_at_vhi = pu - shift_u;

        const float tile_u = along_y ? float(px2::kTileH) : float(px2::kTileW);
        const float inv_tile_v = along_y ? (1.f / float(px2::kTileW)) : (1.f / float(px2::kTileH));
        const uint64_t row_depth = (uint64_t(task.q_depth) << 32) | uint64_t(task.local_row);

        int written = 0;
        for (int chunk = 0; chunk < slices; chunk += 128) {
            const int rem = min(128, slices - chunk);
            // Compute grid-line intersections [0..rem] in parallel
            if (tid < rem) {
                const float u_line = float(u_start + chunk + tid) * tile_u;
                s_lines[tid] = (u_line >= u_lo && u_line <= u_hi)
                    ? ellipse_line_span(task.B, av, inv_av, disc, task.t, pu, pv, u_line)
                    : make_float2(1e30f, -1e30f);
            }
            if (tid == 0) {
                const float u_line = float(u_start + chunk + rem) * tile_u;
                s_lines[rem] = (u_line >= u_lo && u_line <= u_hi)
                    ? ellipse_line_span(task.B, av, inv_av, disc, task.t, pu, pv, u_line)
                    : make_float2(1e30f, -1e30f);
            }
            __syncthreads();

            int cnt = 0, tv0 = v_min_t;
            if (tid < rem) {
                const float u0 = float(u_start + chunk + tid) * tile_u;
                const float u1 = u0 + tile_u;
                if (u1 >= u_lo && u0 <= u_hi) {
                    const float2 sp0 = s_lines[tid];
                    const float2 sp1 = s_lines[tid + 1];
                    const float sv_lo = (u0 <= u_at_vlo && u_at_vlo <= u1) ? v_lo : fminf(sp0.x, sp1.x);
                    const float sv_hi = (u0 <= u_at_vhi && u_at_vhi <= u1) ? v_hi : fmaxf(sp0.y, sp1.y);
                    if (sv_lo <= sv_hi) {
                        tv0 = max(v_min_t, min(v_max_t, __float2int_rd(sv_lo * inv_tile_v)));
                        const int tv1 = min(v_max_t, max(v_min_t, __float2int_rd(sv_hi * inv_tile_v) + 1));
                        cnt = max(0, tv1 - tv0);
                    }
                }
            }

            // Prefix sum slice tile counts across 128 threads
            int p = cnt;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int up = __shfl_up_sync(0xffffffffu, p, d);
                if (lane >= d) p += up;
            }
            if (lane == 31) warp_totals[warp] = p;
            __syncthreads();

            int btot = 0, woff = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (w == warp) woff = btot;
                btot += warp_totals[w];
            }
            s_v0[tid] = tv0;
            s_cnt[tid] = cnt;
            s_off[tid] = woff + p - cnt;
            if (btot == 0) { __syncthreads(); continue; }
            if (tid == 0) {
                s_base = (PackedFootprint && request.count != 0)
                    ? request.slot + written : atomicAdd(buf.d_pair_count, btot);
            }
            __syncthreads();

            const int base_dst = s_base;
            const bool counted_fits = !(PackedFootprint && request.count != 0)
                || written + btot <= request.count;
            if (counted_fits && base_dst + btot <= buf.pair_cap) {
                // 4 warps cooperatively emit contiguous tile spans for all `rem` slices!
                for (int s = warp; s < rem; s += 4) {
                    const int c = s_cnt[s];
                    if (c <= 0) continue;
                    const int v0 = s_v0[s];
                    const int dst0 = base_dst + s_off[s];
                    const int u_idx = u_start + chunk + s;
                    for (int j = lane; j < c; j += 32) {
                        const int v_idx = v0 + j;
                        const uint32_t tid_key = task.cam_tile_base
                            + static_cast<uint32_t>(along_y ? (u_idx * tw + v_idx) : (v_idx * tw + u_idx));
                        buf.keys_a[dst0 + j] = (uint64_t(tid_key) << tile_shift) | row_depth;
                    }
                }
            } else if (tid == 0) {
                atomicOr(buf.d_overflow, counted_fits ? 1u : 4u);
            }
            written += btot;
            __syncthreads();
        }
        if constexpr (PackedFootprint) {
            if (tid == 0 && request.count != 0 && request.count != written)
                atomicOr(buf.d_overflow, 4u);
        }
    }
}
