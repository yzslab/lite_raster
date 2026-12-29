// ============================================================================
// 5. Stage 4E ZERO-SPILL (STACK:0!) SINGLE-SH-READ Joint Cov2D + SH + Quantized Adam
//    - Early zero-grad check BEFORE loading scales/rotations/quat_to_rotmat
//    - Phase A: Cov2D VJP + scales/rots/opacities/DC commits (geom_exp lanes 3..10 written!)
//    - Phase B: SINGLE read of each SH coefficient -> updates BOTH g_k AND g_mean (d(color)/d(mean))
//      + SH rest Adam + quantized writeback; all B views staged in smem ShViewStage7 (0 reg_sh!)
//    - Phase C (ShDeg > 0): reloads means + geom_exp[0..2] from L1 and commits means!
// ============================================================================
// Conflict-free SoA 20B/view smem stage (stride 128 threads -> 0 smem bank conflicts!)
__device__ __forceinline__ bool gradients_are_ready(const SessionBuffers& buffers, int64_t row,
                                                       const StepControl* ctrl) {
    return buffers.gradient_epoch == nullptr || buffers.gradient_epoch[row] == (ctrl->gradient_generation << 1);
}

template <bool Published = false>
__device__ __forceinline__ float inverse_visibility_count(const SessionBuffers& buf, int camera) {
    if (Published || buf.entropy_reciprocals) return buf.entropy_reciprocals[camera];
    const int count = buf.d_vis_counts[camera];
    return count > 0 ? __fdividef(1.f, float(count)) : 0.f;
}

__device__ __forceinline__ float3 projected_color_gradient(const SessionBuffers& buf, int camera,
                                                           int64_t row, int block, int lane, float4 gradient) {
    const uint8_t mask = buf.clamp_bits[row];
    return make_float3((mask & 1u) ? 0.f : gradient.y,
                       (mask & 2u) ? 0.f : gradient.z,
                       (mask & 4u) ? 0.f : gradient.w);
}

struct ShViewGradient {
    float3 color;
    __half2 direction_xy;
    __half2 direction_z_and_inverse_length;
};

__device__ __forceinline__ ShViewGradient make_sh_view_gradient(V3 mean, V3 camera_center, float3 color) {
    const float x = mean.x - camera_center.x;
    const float y = mean.y - camera_center.y;
    const float z = mean.z - camera_center.z;
    const float inverse_length = rsqrtf(x * x + y * y + z * z + 1e-12f);
    return {color, __floats2half2_rn(x * inverse_length, y * inverse_length),
            __floats2half2_rn(z * inverse_length, inverse_length)};
}

template <class T>
__device__ __forceinline__ T load_consumed_gradient(const T* gradient) {
    return __ldcs(gradient);
}

template <class T>
__device__ __forceinline__ void clear_consumed_gradient(T* gradient, T zero) {
    __stcs(gradient, zero);
}

template <bool KnownHalf = false>
__device__ __forceinline__ void accumulate_ema(void* buffer, int index, bool use_half,
                                               float weight, float delta) {
    if (KnownHalf || use_half) {
        auto& residual = static_cast<__half*>(buffer)[index];
        residual = __float2half_rn(fmaf(weight, delta, __half2float(residual)));
    } else {
        static_cast<float*>(buffer)[index] += weight * delta;
    }
}

#ifndef LITE_PARITY_ADAM_RESIDENT_BLOCKS
#define LITE_PARITY_ADAM_RESIDENT_BLOCKS 4
#endif

template <int Views>
constexpr int adam_min_resident_blocks() {
#ifdef LITE_PARITY_ADAM_B2_RESIDENT_BLOCKS
    if constexpr (Views == 2) return LITE_PARITY_ADAM_B2_RESIDENT_BLOCKS;
#endif
    return LITE_PARITY_ADAM_RESIDENT_BLOCKS;
}

template <int Degree>
__device__ __forceinline__ V3 sh_position_gradient(const ShRestBlock& block, int lane,
                                                  const planar_adam::ShRestExponent* exponents,
                                                  V3 direction, V3 color_gradient,
                                                  float inv_length) {
    V3 direction_gradient(0.f);
    constexpr int n_basis = (Degree + 1) * (Degree + 1);
    #pragma unroll
    for (int k = 1; k < n_basis; ++k) {
        const float3 coeff = read_sh_coefficient(block.coefficients[k - 1], lane, exponents[k - 1]);
        float basis, dx, dy, dz;
        sh_basis_val_and_grad(k, direction.x, direction.y, direction.z, basis, dx, dy, dz);
        const float weight = color_gradient.x * coeff.x + color_gradient.y * coeff.y
                           + color_gradient.z * coeff.z;
        direction_gradient += weight * V3(dx, dy, dz);
    }
    return inv_length * (direction_gradient - glm::dot(direction, direction_gradient) * direction);
}

template <bool Coalesced = false>
__device__ __forceinline__ void commit_adam_mean(const SessionBuffers& buf, const StepControl* ctrl,
                                                int row, int n, int blk, int lane, bool update, V3 gradient,
                                                float* scratch = nullptr) {
    const int64_t offset = int64_t(blk) * planar_adam::kGeomExpStride + lane;
    const uint16_t old_exponents = lane < 3 ? buf.geom_exp[offset] : 0u;
    uint16_t next_exponents = old_exponents;
    #pragma unroll
    for (int d = 0; d < 3; ++d) {
        const auto old_ep = uint16_t(__shfl_sync(0xffffffffu, unsigned(old_exponents), d));
        uint16_t new_ep = old_ep;
        const float delta = planar_adam::geom_adam_step_warp_reg(
            buf.geom_mv + int64_t(d) * ctrl->moment_stride, old_ep, new_ep, row, n, update, gradient[d],
            ctrl->lr_mean, ctrl->beta1, ctrl->beta2, ctrl->inv_root_b2, ctrl->eps_raw,
            planar_adam::rounding_step_key(uint32_t(ctrl->step)), uint32_t(d));
        if (lane == d) next_exponents = new_ep;
        if constexpr (Coalesced) scratch[3 * lane + d] = delta;
        else if (update && delta != 0.f) buf.means[3 * row + d] += delta;
    }
    if (lane < 3 && next_exponents != old_exponents) buf.geom_exp[offset] = next_exponents;
    if constexpr (Coalesced) {
        __syncwarp();
        float* means = buf.means + 3 * (row - lane);
        #pragma unroll
        for (int round = 0; round < 3; ++round) {
            const int component = lane + round * 32;
            const float delta = scratch[component];
            if (delta != 0.f) means[component] += delta;
        }
    }
}

template <bool DoEma, bool KnownHalfEma = false>
__device__ __forceinline__ void store_adam_scale(const SessionBuffers& buf, const StepControl* ctrl,
                                                bool align_penalties, int component, float old_scale,
                                                float delta, float root) {
    float next = old_scale + delta;
    if (ctrl->scale_reg > 0.f) {
        const float scale = __expf(align_penalties ? old_scale : next);
        const float penalty = align_penalties ? ctrl->scale_reg * scale : ctrl->scale_reg * 2.f * scale * scale;
        const float normalized = penalty * planar_adam::adam_reciprocal(fmaf(root, ctrl->inv_root_b2, ctrl->eps_raw));
        next -= ctrl->raw_lr_scale * fminf(10.f, fmaxf(-10.f, normalized));
    }
    if (next != old_scale) {
        buf.scales[component] = next;
        if constexpr (DoEma)
            accumulate_ema<KnownHalfEma>(buf.ema_scales, component, buf.half_ema, ctrl->ema_inv_pow, next - old_scale);
    }
}

template <int First, int Components, bool DoEma>
__device__ __forceinline__ void commit_interleaved_geometry(
    const SessionBuffers& buf, const StepControl* ctrl, float* params, const float* gradients,
    int first_row, int n, int lane, uint32_t active, uint16_t old_exponent, uint16_t& next_exponent) {
    const float rate = First == 0 ? ctrl->lr_mean : (First == 3 ? ctrl->lr_scale : ctrl->lr_rot);
    const planar_adam::GeometryStep step{
        rate, ctrl->beta1, ctrl->beta2, ctrl->inv_root_b2, ctrl->eps_raw,
        planar_adam::rounding_step_key(uint32_t(ctrl->step)), First,
    };
    const uint16_t input_exponent = __shfl_sync(0xffffffffu, uint32_t(old_exponent), First + min(lane, Components - 1));
    const uint16_t output = planar_adam::update_geometry_group<Components>(
        buf.geom_mv + int64_t(First) * ctrl->moment_stride + int64_t(first_row) * Components,
        gradients, first_row, n, lane, active, input_exponent, step, [&](int linear, float delta, float root) {
            const int target = first_row * Components + linear;
            if constexpr (First == 3) {
                store_adam_scale<DoEma>(buf, ctrl, ctrl->align_penalties, target, params[target], delta, root);
            } else if (delta != 0.f) {
                params[target] = __fadd_rn(params[target], delta);
            }
        });
    const uint32_t owner_value = __shfl_sync(0xffffffffu, uint32_t(output), min(Components - 1, max(0, lane - First)));
    if (lane >= First && lane < First + Components) next_exponent = uint16_t(owner_value);
}

__device__ __forceinline__ void commit_interleaved_mean(const SessionBuffers& buf, const StepControl* ctrl,
                                                       int row, int n, int blk, int lane, bool update,
                                                       V3 gradient, float* scratch) {
    // The warp reuses the earlier scale gradient workspace.
    __syncwarp();
    #pragma unroll
    for (int d = 0; d < 3; ++d) scratch[lane * 3 + d] = gradient[d];
    __syncwarp();
    const uint32_t active = __ballot_sync(0xffffffffu, update);
    const int64_t offset = int64_t(blk) * planar_adam::kGeomExpStride + lane;
    const uint16_t exponents = lane < 3 ? buf.geom_exp[offset] : 0u;
    uint16_t next = exponents;
    commit_interleaved_geometry<0, 3, false>(buf, ctrl, buf.means, scratch, row - lane, n, lane,
                                             active, exponents, next);
    if (lane < 3 && next != exponents) buf.geom_exp[offset] = next;
}

template <int ShDeg, int B, bool CollectStats, bool DoEma,
          bool SpecializeSh = false, bool SeparateClear = false, bool SingleBlock = false,
          bool ShPositionFirst = false, bool StageCovariance = false, bool GroupCommitLoads = false,
          bool EarlyShMoment = false, bool CoalescedGeometry = false, bool AlignedWorkspace = false>
#ifdef LITE_RASTER_RGB_PORTABLE_GPU
__global__ __launch_bounds__(128)
#else
__global__ __launch_bounds__(128, adam_min_resident_blocks<B>())
#endif
void cov2d_sh_adam_step_kernel(
    SessionBuffers buf,
    const StepControl* __restrict__ ctrl) {
    if (buf.capacity_retry && buf.capacity_retry[0]) return;
    static_assert(!AlignedWorkspace || (SeparateClear && StageCovariance && !kInterleavedGeometryMoments));
    constexpr bool PositionBeforeShUpdate = ShPositionFirst;
    constexpr bool FuseShDirectionVjp = false;
#ifdef LITE_PARITY_CACHE_COVARIANCE_ACTIVATIONS
    constexpr bool CacheActivations = StageCovariance;
#else
    constexpr bool CacheActivations = false;
#endif
    const int n = ctrl->n;
    const int n_aligned = (n + 31) & ~31;
    const int n_blocks = (n_aligned + 127) >> 7;
    if (blockIdx.x >= unsigned(n_blocks)) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int64_t stride = ctrl->moment_stride;
    auto* sh_exp = static_cast<planar_adam::ShMomentExponent*>(buf.sh_exp);

    constexpr int RegisterViews = 0;
    constexpr bool RetainRegisterViews = false;
    constexpr int kShStageLen = ShDeg > 0 && B > RegisterViews ? (B - RegisterViews) * 128 : 1;
    __shared__ float s_sh_dr[kShStageLen];
    __shared__ float s_sh_dg[kShStageLen];
    __shared__ float s_sh_db[kShStageLen];
    __shared__ __half2 s_sh_uxy[kShStageLen];
    __shared__ __half2 s_sh_uzil[kShStageLen];
    __shared__ CamCache s_cams[B];
    constexpr bool UseCovarianceScratch = CacheActivations || (StageCovariance && !kInterleavedGeometryMoments);
    __shared__ volatile float s_covariance[CacheActivations ? 8 : 7][UseCovarianceScratch ? 128 : 1];
    __shared__ float s_parameter_delta[CoalescedGeometry && !kInterleavedGeometryMoments ? 384 : 1];
    __shared__ float s_scale_root[CoalescedGeometry && !kInterleavedGeometryMoments ? 384 : 1];
    __shared__ __align__(16) float s_group_geometry[kInterleavedGeometryMoments ? 7 * 128 : 1];

    const int W = ctrl->W, H = ctrl->H;
    if (tid < B) {
        load_cam_cache(s_cams[tid], buf, ctrl->cam_idx[tid], W, H);
    }
    __syncthreads();

    const float eps2d = ctrl->eps2d;
    const float b1 = ctrl->beta1, b2 = ctrl->beta2;
    const float eps_raw = ctrl->eps_raw, inv_r2 = ctrl->inv_root_b2;
    const uint32_t step_key = planar_adam::rounding_step_key(static_cast<uint32_t>(ctrl->step));

    const bool align_penalties = AlignedWorkspace || ctrl->align_penalties;
    // Descending block order hits the 72 MB L2 left warm by px2_backward!
    for (int bi = n_blocks - 1 - int(blockIdx.x); bi >= 0;
         bi = SingleBlock ? -1 : bi - int(gridDim.x)) {
        const int base = bi * 128;
        const int i = base + tid;
        const bool valid = (i < n);
        const uint8_t vis = valid ? visibility_mask<B, AlignedWorkspace>(buf, i) : 0u;
        if (!__any_sync(0xffffffffu, vis != 0u)) continue;

        const int blk = i >> 5;
        const int wbase = base + (tid & ~31);
        auto& moment_block = buf.sh_mv[blk];


        V3 g_mean(0.f);
        uint8_t sh_cam_mask = 0u;
        ShViewGradient first_view{}, second_view{};
        const auto stage_register_view = [&](int camera, ShViewGradient view) {
            if (camera == 0) first_view = view;
            else second_view = view;
        };
        const auto view_gradient = [&](int camera) {
            if constexpr (RegisterViews > 0) {
                if (camera < RegisterViews) return camera == 0 ? first_view : second_view;
            }
            const int slot = (camera - RegisterViews) * 128 + tid;
            return ShViewGradient{make_float3(s_sh_dr[slot], s_sh_dg[slot], s_sh_db[slot]),
                                  s_sh_uxy[slot], s_sh_uzil[slot]};
        };
        bool any_nz = false;
        bool warp_any_nz = false;
        bool covariance_activated = false;

        // ---------------- Phase A: Single-Pass d_packed + Shared d_opacity Read + Cov2D VJP + Commits ----------------
        {
            V3 mean(0.f);
            float raw_op = 0.f, base_op = 0.f;
            V3 m0(0.f), m1(0.f), m2(0.f), gm0(0.f), gm1(0.f), gm2(0.f);
            float g_op_raw = 0.f;
            float3 g_dc = make_float3(0.f, 0.f, 0.f);
            float stat_g = 0.f, stat_abs = 0.f;
            int stat_cnt = 0;
            float entropy_norm = 0.f;

            if (vis != 0u) {
                bool dop_nz = false;
                if constexpr (!StageCovariance) {
                    raw_op = buf.opacities[i];
                    const float dop_shared = buf.d_opacity[i];
                    base_op = sigmoidf_fast(raw_op);
                    g_op_raw = dop_shared * base_op * (1.f - base_op);
                    dop_nz = ((__float_as_uint(dop_shared) & 0x7fffffffu) != 0u);
                    if constexpr (!SeparateClear)
                        if (dop_nz) clear_consumed_gradient(buf.d_opacity + i, 0.f);
                }

                const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
                const float2 z2 = make_float2(0.f, 0.f);
                #pragma unroll 1
                for (int cam = 0; cam < B; ++cam) {
                    if ((vis & (1u << cam)) == 0u) continue;
                    const int64_t gid = int64_t(cam) * ctrl->raster_stride + i;
                    float4* p4 = reinterpret_cast<float4*>(buf.d_packed + gid);
                    const bool current = AlignedWorkspace || gradients_are_ready(buf, gid, ctrl);
                    const float4 g0 = current ? load_consumed_gradient(p4 + 0) : z4;
                    const float4 g1 = current ? load_consumed_gradient(p4 + 1) : z4;

                    if constexpr (CollectStats) {
                        const float gx_ndc = g0.x * (0.5f * float(W));
                        const float gy_ndc = g0.y * (0.5f * float(H));
                        float2* ab_ptr = reinterpret_cast<float2*>(buf.d_absgrad) + gid;
                        const float2 ab = current ? load_consumed_gradient(ab_ptr) : z2;
                        if constexpr (!SeparateClear)
                            if (ab.x != 0.f || ab.y != 0.f) clear_consumed_gradient(ab_ptr, z2);
                        const float ax_ndc = ab.x * (0.5f * float(W));
                        const float ay_ndc = ab.y * (0.5f * float(H));
                        stat_g += sqrtf(gx_ndc * gx_ndc + gy_ndc * gy_ndc);
                        stat_abs += sqrtf(ax_ndc * ax_ndc + ay_ndc * ay_ndc);
                        stat_cnt += 1;
                    }
                    if constexpr (!StageCovariance) {
                        if (ctrl->entropy_weight > 0.f) {
                            entropy_norm += inverse_visibility_count<AlignedWorkspace>(buf, cam);
                        }
                    }

                    const uint32_t gbits = __float_as_uint(g0.x) | __float_as_uint(g0.y) | __float_as_uint(g0.z) | __float_as_uint(g0.w)
                                         | __float_as_uint(g1.x) | __float_as_uint(g1.y) | __float_as_uint(g1.z) | __float_as_uint(g1.w);
                    if ((gbits & 0x7fffffffu) == 0u) continue;
                    if constexpr (!SeparateClear) {
                        clear_consumed_gradient(p4 + 0, z4);
                        clear_consumed_gradient(p4 + 1, z4);
                    }

                    if (!any_nz) {
                        any_nz = true;
                        mean = load_model_triplet(buf.means + 3 * i);
                        const V3 rs = load_model_triplet(buf.scales + 3 * i);
                        const V4 q = load_model_rotation(buf.rotations + 4 * i);
                        const V3 activated_scales(__expf(rs.x), __expf(rs.y), __expf(rs.z));
                        M3 axes;
                        if constexpr (CacheActivations) {
                            float inverse_norm;
                            const V4 normalized = normalize_quat(q, inverse_norm);
                            axes = normalized_quat_to_rotmat(normalized);
                            #pragma unroll
                            for (int d = 0; d < 4; ++d) s_covariance[d][tid] = normalized[d];
                            #pragma unroll
                            for (int d = 0; d < 3; ++d) s_covariance[4 + d][tid] = activated_scales[d];
                            s_covariance[7][tid] = inverse_norm;
                            covariance_activated = true;
                        } else {
                            axes = quat_to_rotmat(q);
                        }
                        m0 = axes[0] * activated_scales.x;
                        m1 = axes[1] * activated_scales.y;
                        m2 = axes[2] * activated_scales.z;
                    }

                    const float3 color = projected_color_gradient(buf, cam, gid, blk, lane, g1);
                    const float dr = color.x, dg = color.y, db = color.z;

                    const CamCache& cc = s_cams[cam];
                    const float mx = glm::dot(cc.w0, mean) + cc.t.x;
                    const float my = glm::dot(cc.w1, mean) + cc.t.y;
                    const float mz = glm::dot(cc.w2, mean) + cc.t.z;
                    const float rz = __fdividef(1.f, mz);
                    const float rx = mx * rz, ry = my * rz;
                    const float tx = fminf(cc.lx_p, fmaxf(-cc.lx_n, rx));
                    const float ty = fminf(cc.ly_p, fmaxf(-cc.ly_n, ry));
                    const float gx_mul = (rx >= -cc.lx_n && rx <= cc.lx_p) ? 1.f : 0.f;
                    const float gy_mul = (ry >= -cc.ly_n && ry <= cc.ly_p) ? 1.f : 0.f;

                    const V3 T0 = (cc.fx * rz) * (cc.w0 - tx * cc.w2);
                    const V3 T1 = (cc.fy * rz) * (cc.w1 - ty * cc.w2);
                    const V3 u0(glm::dot(m0, T0), glm::dot(m1, T0), glm::dot(m2, T0));
                    const V3 u1(glm::dot(m0, T1), glm::dot(m1, T1), glm::dot(m2, T1));

                    const float a0 = glm::dot(u0, u0);
                    const float b0 = glm::dot(u0, u1);
                    const float c0 = glm::dot(u1, u1);
                    const float a = a0 + eps2d, c = c0 + eps2d;
                    const float det_blur = a * c - b0 * b0;
                    const float inv_det = __fdividef(1.f, fmaxf(det_blur, 1e-12f));

                    const M2 inv(c * inv_det, -b0 * inv_det, -b0 * inv_det, a * inv_det);
                    const M2 v_inv(g0.z, 0.5f * g0.w, 0.5f * g0.w, g1.x);
                    const M2 v_c2 = -(inv * v_inv * inv);

                    const float da = v_c2[0][0];
                    const float db_c = v_c2[0][1] + v_c2[1][0];
                    const float dc = v_c2[1][1];
                    const V3 d_u0 = (2.f * da) * u0 + db_c * u1;
                    const V3 d_u1 = (2.f * dc) * u1 + db_c * u0;

                    gm0 += d_u0.x * T0 + d_u1.x * T1;
                    gm1 += d_u0.y * T0 + d_u1.y * T1;
                    gm2 += d_u0.z * T0 + d_u1.z * T1;

                    const V3 depth_axis(glm::dot(m0, cc.w2), glm::dot(m1, cc.w2), glm::dot(m2, cc.w2));
                    const float dL_dJ02 = glm::dot(depth_axis, d_u0);
                    const float dL_dJ12 = glm::dot(depth_axis, d_u1);
                    const float rz2 = rz * rz;
                    const float v_mx = gx_mul * (-cc.fx * rz2) * dL_dJ02 + g0.x * cc.fx * rz;
                    const float v_my = gy_mul * (-cc.fy * rz2) * dL_dJ12 + g0.y * cc.fy * rz;
                    const float v_mz = -2.f * rz * (a0 * da + b0 * db_c + c0 * dc) - (rx * v_mx + ry * v_my);
                    g_mean += v_mx * cc.w0 + v_my * cc.w1 + v_mz * cc.w2;

                    if constexpr (!StageCovariance || ShDeg == 0) {
                        g_dc.x += kShC0 * dr;
                        g_dc.y += kShC0 * dg;
                        g_dc.z += kShC0 * db;
                    }

                    if constexpr (ShDeg > 0) {
                        if (dr != 0.f || dg != 0.f || db != 0.f) {
                            if (cam >= RegisterViews) {
                                const auto view = make_sh_view_gradient(mean, cc.center, color);
                                const int slot = (cam - RegisterViews) * 128 + tid;
                                s_sh_dr[slot] = dr;
                                s_sh_dg[slot] = dg;
                                s_sh_db[slot] = db;
                                s_sh_uxy[slot] = view.direction_xy;
                                s_sh_uzil[slot] = view.direction_z_and_inverse_length;
                            } else if constexpr (RetainRegisterViews) {
                                stage_register_view(cam, make_sh_view_gradient(mean, cc.center, color));
                            }
                            sh_cam_mask |= uint8_t(1u << cam);
                        }
                    }
                }
                if constexpr (StageCovariance) {
                    g_op_raw = buf.d_opacity[i];
                    dop_nz = ((__float_as_uint(g_op_raw) & 0x7fffffffu) != 0u);
                    if constexpr (!SeparateClear)
                        if (dop_nz) clear_consumed_gradient(buf.d_opacity + i, 0.f);
                    if (ctrl->entropy_weight > 0.f) {
                        #pragma unroll 1
                        for (int cam = 0; cam < B; ++cam) {
                            if ((vis & (1u << cam)) == 0u) continue;
                            entropy_norm += inverse_visibility_count<AlignedWorkspace>(buf, cam);
                        }
                    }
                }
                if (dop_nz && !any_nz) {
                    any_nz = true;
                    mean = load_model_triplet(buf.means + 3 * i);
                }
                if constexpr (CollectStats) {
                    if (stat_cnt > 0) {
                        if constexpr (GroupCommitLoads) {
                            float old_signed, old_abs;
                            int old_count;
                            // Read all the old values before issuing the dependent updates.
                            asm volatile(
                                "ld.global.ca.f32 %0, [%3];\n\t"
                                "ld.global.ca.f32 %1, [%4];\n\t"
                                "ld.global.ca.s32 %2, [%5];"
                                : "=f"(old_signed), "=f"(old_abs), "=r"(old_count)
                                : "l"(buf.xyz_grad_accum + i), "l"(buf.xyz_grad_accum_abs + i),
                                  "l"(buf.denom + i) : "memory");
                            buf.xyz_grad_accum[i] = old_signed + stat_g;
                            buf.xyz_grad_accum_abs[i] = old_abs + stat_abs;
                            buf.denom[i] = old_count + stat_cnt;
                        } else {
                            buf.xyz_grad_accum[i] += stat_g;
                            buf.xyz_grad_accum_abs[i] += stat_abs;
                            buf.denom[i] += stat_cnt;
                        }
                        buf.ever_visible[i] = 1u;
                    }
                }
            }

            warp_any_nz = __any_sync(0xffffffffu, any_nz);
            const bool warp_any_ent = (ctrl->entropy_weight > 0.f) && __any_sync(0xffffffffu, entropy_norm > 0.f);
            if (!warp_any_nz && !warp_any_ent) continue;

            // Prefetch moment/SH cache lines ONLY for warps that actually update!
            if (warp_any_nz) {
                if constexpr (kInterleavedGeometryMoments) {
                    if (lane < 2) planar_adam::prefetch_l2(buf.geom_mv + 3 * wbase + 64 * lane);
                    else if (lane < 4) planar_adam::prefetch_l2(buf.geom_mv + 3 * stride + 3 * wbase + 64 * (lane - 2));
                    else if (lane < 6) planar_adam::prefetch_l2(buf.geom_mv + 6 * stride + 4 * wbase + 64 * (lane - 4));
                    else if (lane == 6) planar_adam::prefetch_l2(buf.geom_mv + 10 * stride + wbase);
                } else if (lane < kGeomChannels) {
                    planar_adam::prefetch_l2(buf.geom_mv + int64_t(lane) * stride + wbase);
                }
                if (lane == 11) planar_adam::prefetch_l2(buf.geom_exp + int64_t(blk) * planar_adam::kGeomExpStride);
                if (lane == 12) planar_adam::prefetch_l2(sh_exp + int64_t(blk) * planar_adam::kShExpStride);
                if constexpr (GroupCommitLoads) {
                    // The plane-zero moment prefetch does not read the DC parameters.
                    if (lane >= 14 && lane < 17)
                        planar_adam::prefetch_l2(buf.sh_dc + 3 * int64_t(wbase) + (lane - 14) * 32);
                }
                if constexpr (ShDeg > 0) {
                    constexpr int n_rest_p = (ShDeg + 1) * (ShDeg + 1) - 1;
                    const auto& rest_block = buf.sh_rest[blk];
                    constexpr int kCacheLineBytes = 128;
                    constexpr int coefficient_lines =
                        (n_rest_p * sizeof(ShRestCoefficient) + kCacheLineBytes - 1) / kCacheLineBytes;
                    const auto* bytes = reinterpret_cast<const uint8_t*>(&rest_block);
                    if (lane < coefficient_lines)
                        planar_adam::prefetch_l2(bytes + lane * kCacheLineBytes);
                    if constexpr (ShDeg < 3)
                        if (lane == coefficient_lines) planar_adam::prefetch_l2(sh_rest_exponents(rest_block));
                    if (lane <= n_rest_p) planar_adam::prefetch_l2(moment_block.coefficients[lane]);
                } else if (lane == 0) {
                    planar_adam::prefetch_l2(moment_block.coefficients[0]);
                }
            }

            const uint16_t geom_exp_old = (lane < kGeomChannels)
                ? buf.geom_exp[int64_t(blk) * planar_adam::kGeomExpStride + lane] : 0u;
            uint16_t geom_exp_new = geom_exp_old;

            if (warp_any_nz) {
                V3 raw_s(0.f);
                V4 quat(0.f);
                V4 g_quat(0.f);
                V3 g_scale_raw(0.f);
                if (any_nz) {
                    g_scale_raw = V3(glm::dot(m0, gm0), glm::dot(m1, gm1), glm::dot(m2, gm2));
                    if (CacheActivations && covariance_activated) {
                        const V4 normalized(s_covariance[0][tid], s_covariance[1][tid],
                                            s_covariance[2][tid], s_covariance[3][tid]);
                        const M3 v_R(gm0 * s_covariance[4][tid], gm1 * s_covariance[5][tid],
                                     gm2 * s_covariance[6][tid]);
                        const float inverse_norm = s_covariance[7][tid];
                        normalized_quat_to_rotmat_vjp(normalized, inverse_norm, v_R, g_quat);
                    } else {
                        raw_s = load_model_triplet(buf.scales + 3 * i);
                        quat = load_model_rotation(buf.rotations + 4 * i);
                        const M3 v_R(gm0 * __expf(raw_s.x), gm1 * __expf(raw_s.y), gm2 * __expf(raw_s.z));
                        quat_to_rotmat_vjp(quat, v_R, g_quat);
                    }
                }
                if constexpr (kInterleavedGeometryMoments) {
                    #pragma unroll
                    for (int d = 0; d < 3; ++d) s_group_geometry[3 * tid + d] = g_scale_raw[d];
                    reinterpret_cast<float4*>(s_group_geometry + 3 * 128)[tid] =
                        make_float4(g_quat.x, g_quat.y, g_quat.z, g_quat.w);
                    __syncwarp();
                    const uint32_t active = __ballot_sync(0xffffffffu, any_nz);
                    const int warp_start = tid - lane;
                    commit_interleaved_geometry<3, 3, DoEma>(
                        buf, ctrl, buf.scales, s_group_geometry + 3 * warp_start, wbase, n, lane,
                        active, geom_exp_old, geom_exp_new);
                    commit_interleaved_geometry<6, 4, false>(
                        buf, ctrl, buf.rotations, s_group_geometry + 3 * 128 + 4 * warp_start, wbase, n, lane,
                        active, geom_exp_old, geom_exp_new);
                    if constexpr (ShDeg == 0)
                        commit_interleaved_mean(buf, ctrl, i, n, blk, lane, any_nz, g_mean,
                                                s_group_geometry + 3 * warp_start);
                } else {
                    if constexpr (StageCovariance) {
                        #pragma unroll
                        for (int d = 0; d < 3; ++d) s_covariance[d][tid] = g_scale_raw[d];
                        #pragma unroll
                        for (int d = 0; d < 4; ++d) s_covariance[3 + d][tid] = g_quat[d];
                    }

                    // For ShDeg == 0, commit means right here! (For ShDeg > 0, Phase C commits means after SH dir grad.)
                    if constexpr (ShDeg == 0) {
                        #pragma unroll
                        for (int d = 0; d < 3; ++d) {
                            const uint16_t old_ep = static_cast<uint16_t>(__shfl_sync(0xffffffffu, static_cast<uint32_t>(geom_exp_old), d));
                            uint16_t new_ep = old_ep;
                            const float dm = planar_adam::geom_adam_step_warp_reg(
                                buf.geom_mv + int64_t(d) * stride, old_ep, new_ep,
                                i, n, any_nz, g_mean[d],
                                ctrl->lr_mean, b1, b2, inv_r2, eps_raw, step_key, uint32_t(d));
                            if (lane == d) geom_exp_new = new_ep;
                            if (any_nz && dm != 0.f) buf.means[3 * i + d] = mean[d] + dm;
                        }
                    }
                    // Commit scales (3..5)
                    const V3 old_s = raw_s;
                    #pragma unroll
                    for (int d = 0; d < 3; ++d) {
                        const int ch = 3 + d;
                        const uint16_t old_ep = static_cast<uint16_t>(__shfl_sync(0xffffffffu, static_cast<uint32_t>(geom_exp_old), ch));
                        uint16_t new_ep = old_ep;
                        float vr_s = 0.f;
                        const float grad = StageCovariance ? s_covariance[d][tid] : g_scale_raw[d];
                        const float ds = planar_adam::geom_adam_step_warp_reg(
                            buf.geom_mv + ch * stride, old_ep, new_ep,
                            i, n, any_nz, grad,
                            ctrl->lr_scale, b1, b2, inv_r2, eps_raw, step_key, uint32_t(ch), &vr_s);
                        if (lane == ch) geom_exp_new = new_ep;
                        if constexpr (CoalescedGeometry) {
                            s_parameter_delta[3 * tid + d] = ds;
                            s_scale_root[3 * tid + d] = vr_s;
                        } else if (any_nz) {
                            const float old_scale = StageCovariance ? buf.scales[3 * i + d] : old_s[d];
                            store_adam_scale<DoEma, AlignedWorkspace>(
                                buf, ctrl, align_penalties, 3 * i + d, old_scale, ds, vr_s);
                        }
                    }
                    if constexpr (CoalescedGeometry) {
                        const uint32_t active = __ballot_sync(0xffffffffu, any_nz);
                        __syncwarp();
                        const int stage = 3 * (tid & ~31);
                        #pragma unroll
                        for (int round = 0; round < 3; ++round) {
                            const int component = lane + round * 32;
                            if (((active >> (component / 3)) & 1u) == 0u) continue;
                            const int target = 3 * wbase + component;
                            store_adam_scale<DoEma, AlignedWorkspace>(buf, ctrl, align_penalties, target, buf.scales[target],
                                                   s_parameter_delta[stage + component], s_scale_root[stage + component]);
                        }
                        __syncwarp();
                    }
                    // Commit rotations (6..9) with ONE coalesced 16B float4 store (4x less write traffic!)
                    {
                        if constexpr (StageCovariance)
                            quat = any_nz ? load_model_rotation(buf.rotations + 4 * i) : V4(0.f);
                        V4 new_q = quat;
                        bool q_changed = false;
                        #pragma unroll
                        for (int d = 0; d < 4; ++d) {
                            const int ch = 6 + d;
                            const uint16_t old_ep = static_cast<uint16_t>(__shfl_sync(0xffffffffu, static_cast<uint32_t>(geom_exp_old), ch));
                            uint16_t new_ep = old_ep;
                            const float grad = StageCovariance ? s_covariance[3 + d][tid] : g_quat[d];
                            const float dq = planar_adam::geom_adam_step_warp_reg(
                                buf.geom_mv + ch * stride, old_ep, new_ep,
                                i, n, any_nz, grad,
                                ctrl->lr_rot, b1, b2, inv_r2, eps_raw, step_key, uint32_t(ch));
                            if (lane == ch) geom_exp_new = new_ep;
                            if (any_nz && dq != 0.f) {
                                new_q[d] = quat[d] + dq;
                                q_changed = true;
                            }
                        }
                        if (q_changed) {
                            reinterpret_cast<float4*>(buf.rotations)[i] = make_float4(new_q.x, new_q.y, new_q.z, new_q.w);
                        }
                    }
                }
                // Commit SH DC (plane 0) - load ONLY plane 0 exp in Phase A (saves registers!)
                {
                    if constexpr (RegisterViews > 0) {
                        #pragma unroll
                        for (int cam = 0; cam < RegisterViews; ++cam) {
                            if ((sh_cam_mask & (1u << cam)) == 0u) continue;
                            if constexpr (!RetainRegisterViews) {
                                const int64_t gid = int64_t(cam) * ctrl->raster_stride + i;
                                const float4 gradient = reinterpret_cast<const float4*>(buf.d_packed + gid)[1];
                                const float3 color = projected_color_gradient(buf, cam, gid, blk, lane, gradient);
                                stage_register_view(cam, make_sh_view_gradient(mean, s_cams[cam].center, color));
                            }
                            const float3 color = view_gradient(cam).color;
                            g_dc.x += kShC0 * color.x;
                            g_dc.y += kShC0 * color.y;
                            g_dc.z += kShC0 * color.z;
                        }
                    }
                    if constexpr (StageCovariance && ShDeg > 0) {
                        #pragma unroll 1
                        for (int cam = RegisterViews; cam < B; ++cam) {
                            if ((sh_cam_mask & (1u << cam)) == 0u) continue;
                            const float3 g = view_gradient(cam).color;
                            g_dc.x += kShC0 * g.x;
                            g_dc.y += kShC0 * g.y;
                            g_dc.z += kShC0 * g.z;
                        }
                    }
                    const auto dc_ep_old = sh_exp[int64_t(blk) * planar_adam::kShExpStride + 0];
                    auto dc_ep_new = dc_ep_old;
                    const float3 d_dc = planar_adam::sh_rgb_adam_step_warp_reg(
                        moment_block.coefficients[0] + lane, dc_ep_old, dc_ep_new,
                        i, n, any_nz, g_dc,
                        ctrl->lr_dc, b1, b2, inv_r2, eps_raw, step_key, 16u);
                    if (lane == 0 && dc_ep_new != dc_ep_old) {
                        sh_exp[int64_t(blk) * planar_adam::kShExpStride + 0] = dc_ep_new;
                    }
                    if (any_nz) {
                        float* dc = buf.sh_dc + 3 * int64_t(i);
                        if (d_dc.x != 0.f) dc[0] += d_dc.x;
                        if (d_dc.y != 0.f) dc[1] += d_dc.y;
                        if (d_dc.z != 0.f) dc[2] += d_dc.z;
                    }
                }
            }

            // Commit opacity (channel 10) + opacity entropy + EMA
            {
                if constexpr (StageCovariance) {
                    if (vis != 0u) {
                        raw_op = buf.opacities[i];
                        base_op = sigmoidf_fast(raw_op);
                        g_op_raw = g_op_raw * base_op * (1.f - base_op);
                    }
                }
                const float old_op = raw_op;
                const bool entropy_active = vis != 0u && ctrl->entropy_weight > 0.f && entropy_norm > 0.f;
                const bool opacity_step = any_nz || (align_penalties && entropy_active
                    && base_op > 1e-6f && base_op < 1.f - 1e-6f);
                const uint16_t old_ep = static_cast<uint16_t>(__shfl_sync(0xffffffffu, static_cast<uint32_t>(geom_exp_old), 10));
                uint16_t new_ep = old_ep;
                float vr_op = 0.f;
                const float dop_step = planar_adam::geom_adam_step_warp_reg(
                    buf.geom_mv + 10 * stride, old_ep, new_ep,
                    i, n, opacity_step, g_op_raw,
                    ctrl->lr_op, b1, b2, inv_r2, eps_raw, step_key, 10u, &vr_op);
                if (lane == 10) geom_exp_new = new_ep;
                bool op_written = false;
                if (opacity_step) {
                    raw_op += dop_step;
                    op_written = true;
                }
                if (entropy_active) {
                    const float op_now = align_penalties ? base_op : sigmoidf_fast(raw_op);
                    if (op_now > 1e-6f && op_now < 1.f - 1e-6f) {
                        const float op_raw = align_penalties ? old_op : raw_op;
                        const float eg = -op_raw * op_now * (1.f - op_now) * ctrl->entropy_weight * entropy_norm;
                        const float norm_g = eg * planar_adam::adam_reciprocal(fmaf(vr_op, inv_r2, eps_raw));
                        raw_op -= ctrl->raw_lr_op * fminf(10.f, fmaxf(-10.f, norm_g));
                        op_written = true;
                    }
                }
                if (op_written) {
                    buf.opacities[i] = raw_op;
                    if constexpr (DoEma)
                        accumulate_ema<AlignedWorkspace>(
                            buf.ema_opacities, i, buf.half_ema, ctrl->ema_inv_pow, raw_op - old_op);
                }
            }

            // Write back geom_exp for committed channels (all 0..10 if ShDeg==0; 3..10 if ShDeg>0)
            const int min_ch = (ShDeg == 0) ? 0 : 3;
            if (lane >= min_ch && lane < kGeomChannels && geom_exp_new != geom_exp_old) {
                buf.geom_exp[int64_t(blk) * planar_adam::kGeomExpStride + lane] = geom_exp_new;
            }
            if (!warp_any_nz) continue;
        }

        // Use the staged old directions to finish the mean update before SH writes.
        if constexpr (ShDeg > 0) {
            auto& rest_block = buf.sh_rest[blk];
            auto* exponents = sh_rest_exponents(rest_block);
            if constexpr (PositionBeforeShUpdate) {
                #pragma unroll 1
                for (int cam = 0; cam < B; ++cam) {
                    if ((sh_cam_mask & (1u << cam)) == 0u) continue;
                    const auto view = view_gradient(cam);
                    const float2 xy = __half22float2(view.direction_xy);
                    const float2 z_length = __half22float2(view.direction_z_and_inverse_length);
                    g_mean += sh_position_gradient<ShDeg>(
                        rest_block, lane, exponents, V3(xy.x, xy.y, z_length.x),
                        V3(view.color.x, view.color.y, view.color.z), z_length.y);
                }
                if constexpr (kInterleavedGeometryMoments)
                    commit_interleaved_mean(buf, ctrl, i, n, blk, lane, any_nz, g_mean,
                                            s_group_geometry + 3 * (tid - lane));
                else
                    commit_adam_mean(buf, ctrl, i, n, blk, lane, any_nz, g_mean);
                __syncwarp();
            }
            if (__any_sync(0xffffffffu, sh_cam_mask != 0u)) {
                constexpr int n_basis = (ShDeg + 1) * (ShDeg + 1);
                const planar_adam::ShMomentExponent sh_exp_old = (lane >= 1 && lane < kShPlanes)
                    ? sh_exp[int64_t(blk) * planar_adam::kShExpStride + lane] : 0u;
                auto sh_exp_new = sh_exp_old;
                const auto rexp_old = lane < 15 ? exponents[lane] : planar_adam::kEmptyShRestExponent;
                auto rexp_new = rexp_old;
                const bool sh_act = (sh_cam_mask != 0u);
                float3 direction_gradients[B]{};


                const auto load_sh_rest = [&](int coefficient, uint16_t& rg, uint16_t& blue) {
                    const auto& row = rest_block.coefficients[coefficient];
                    asm volatile("ld.global.ca.u16 %0, [%1];" : "=h"(rg) : "l"(row.rg + lane) : "memory");
                    asm volatile("ld.global.ca.u8 %0, [%1];" : "=h"(blue) : "l"(row.blue + lane) : "memory");
                };
                uint16_t next_rg = 0u, next_blue = 0u;
                if (valid) load_sh_rest(0, next_rg, next_blue);
                const auto update_coefficient = [&](int k) {
                    const int rk = k - 1;
#ifndef LITE_PARITY_ADAM_WARP_SH_PREFETCH_ONLY
                    // The legacy path repeats part of the warp prefetch inside the coefficient loop.
                    if (k + 1 < n_basis) {
                        if (lane == 0) planar_adam::prefetch_l2(&rest_block.coefficients[k]);
                        else if (lane == 1) planar_adam::prefetch_l2(moment_block.coefficients[k + 1]);
                    }
#endif
                    const auto old_re = static_cast<planar_adam::ShRestExponent>(
                        __shfl_sync(0xffffffffu, static_cast<uint32_t>(rexp_old), rk));
                    const uint16_t org = next_rg;
                    const int8_t ob = static_cast<int8_t>(next_blue);
                    if (valid && k + 1 < n_basis)
                        load_sh_rest(k, next_rg, next_blue);
                    uint32_t* const moment = moment_block.coefficients[k] + lane;
                    uint32_t old_moment = 0u;
                    if constexpr (EarlyShMoment) {
                        if (valid)
                            asm volatile("ld.global.ca.u32 %0, [%1];"
                                         : "=r"(old_moment) : "l"(moment) : "memory");
                    }
                    float3 val = planar_adam::decode_sh_rest_coeff(org, ob, old_re);

                    float3 g_k = make_float3(0.f, 0.f, 0.f);
                    if (sh_act) {
                        #pragma unroll
                        for (int cam = 0; cam < B; ++cam) {
                            if ((sh_cam_mask & (1u << cam)) == 0u) continue;
                            const auto view = view_gradient(cam);
                            const float s_dr = view.color.x, s_dg = view.color.y, s_db = view.color.z;
                            const float2 uxy = __half22float2(view.direction_xy);
                            const float2 uz_il = __half22float2(view.direction_z_and_inverse_length);
                            float bk, dux, duy, duz;
                            sh_basis_val_and_grad(k, uxy.x, uxy.y, uz_il.x, bk, dux, duy, duz);
                            g_k.x = fmaf(bk, s_dr, g_k.x);
                            g_k.y = fmaf(bk, s_dg, g_k.y);
                            g_k.z = fmaf(bk, s_db, g_k.z);
                            if constexpr (FuseShDirectionVjp) {
                                const float weight = s_dr * val.x + s_dg * val.y + s_db * val.z;
                                auto& gradient = direction_gradients[cam];
                                gradient.x = fmaf(weight, dux, gradient.x);
                                gradient.y = fmaf(weight, duy, gradient.y);
                                gradient.z = fmaf(weight, duz, gradient.z);
                            } else if constexpr (!PositionBeforeShUpdate) {
                                const float w = (s_dr * val.x + s_dg * val.y + s_db * val.z) * uz_il.y;
                                const float dot_u = dux * uxy.x + duy * uxy.y + duz * uz_il.x;
                                g_mean.x = fmaf(w, fmaf(-dot_u, uxy.x, dux), g_mean.x);
                                g_mean.y = fmaf(w, fmaf(-dot_u, uxy.y, duy), g_mean.y);
                                g_mean.z = fmaf(w, fmaf(-dot_u, uz_il.x, duz), g_mean.z);
                            }
                        }
                    }

                    const auto old_ep = static_cast<planar_adam::ShMomentExponent>(
                        __shfl_sync(0xffffffffu, static_cast<uint32_t>(sh_exp_old), k));
                    auto new_ep = old_ep;
                    const float3 dk = planar_adam::sh_rgb_adam_step_warp_reg<EarlyShMoment>(
                        moment, old_ep, new_ep,
                        i, n, sh_act, g_k,
                        ctrl->lr_rest, b1, b2, inv_r2, eps_raw, step_key, uint32_t(16 + k), old_moment);
                    if (lane == k) sh_exp_new = new_ep;

                    if (sh_act) {
                        val.x += dk.x;
                        val.y += dk.y;
                        val.z += dk.z;
                    }
                    auto& coefficient = rest_block.coefficients[rk];
                    const auto new_re = planar_adam::store_sh_rest_coeff_warp_reg(
                        coefficient.rg + lane, coefficient.blue + lane, rk, i, n, sh_act,
                        val, org, ob, old_re, step_key);
                    if (lane == rk) rexp_new = new_re;
                };
                if constexpr (SpecializeSh) {
                    #pragma unroll
                    for (int k = 1; k < n_basis; ++k) update_coefficient(k);
                } else {
                    #pragma unroll 1
                    for (int k = 1; k < n_basis; ++k) update_coefficient(k);
                }

                if constexpr (FuseShDirectionVjp) {
                    // Apply the view-direction normalization after reducing all coefficients.
                    #pragma unroll
                    for (int cam = 0; cam < B; ++cam) {
                        if ((sh_cam_mask & (1u << cam)) == 0u) continue;
                        const auto view = view_gradient(cam);
                        const float2 xy = __half22float2(view.direction_xy);
                        const float2 z_length = __half22float2(view.direction_z_and_inverse_length);
                        const auto gradient = direction_gradients[cam];
                        const float dot_u = gradient.x * xy.x + gradient.y * xy.y + gradient.z * z_length.x;
                        g_mean.x = fmaf(z_length.y, fmaf(-dot_u, xy.x, gradient.x), g_mean.x);
                        g_mean.y = fmaf(z_length.y, fmaf(-dot_u, xy.y, gradient.y), g_mean.y);
                        g_mean.z = fmaf(z_length.y, fmaf(-dot_u, z_length.x, gradient.z), g_mean.z);
                    }
                }

                if (lane < 15 && rexp_new != rexp_old) {
                    exponents[lane] = rexp_new;
                }
                if (lane >= 1 && lane < kShPlanes && sh_exp_new != sh_exp_old) {
                    sh_exp[int64_t(blk) * planar_adam::kShExpStride + lane] = sh_exp_new;
                }
            }

            if constexpr (!PositionBeforeShUpdate) {
                if constexpr (kInterleavedGeometryMoments)
                    commit_interleaved_mean(buf, ctrl, i, n, blk, lane, any_nz, g_mean,
                                            s_group_geometry + 3 * (tid - lane));
                else
                    commit_adam_mean<CoalescedGeometry>(buf, ctrl, i, n, blk, lane, any_nz, g_mean,
                                                        s_parameter_delta + (CoalescedGeometry ? 3 * (tid - lane) : 0));
            }
        }
    }
}
