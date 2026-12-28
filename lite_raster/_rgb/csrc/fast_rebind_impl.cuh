// ============================================================================
// 8. Stage 4D Encode/Decode, Zero-Rows, CUB Morton, Compact & Core-Param Rebind
// ============================================================================
__global__ __launch_bounds__(128)
void quantize_sh_rest_init_kernel(const float* __restrict__ src_n45,
                                  uint16_t* __restrict__ dst_rg, int8_t* __restrict__ dst_b,
                                  int8_t* __restrict__ dst_exp, int n, int cap) {
    const int i = blockIdx.x * 128 + threadIdx.x;
    const int n_aligned = (n + 31) & ~31;
    if (i >= n_aligned) return;
    const bool valid = (i < n);
    const int lane = i & 31;
    const int blk = i >> 5;
    auto exp_lane = planar_adam::kEmptyShRestExponent;

    for (int k = 0; k < 15; ++k) {
        float vr = 0.f, vg = 0.f, vb = 0.f;
        if (valid) {
            const float* row = src_n45 + int64_t(i) * 45 + k * 3;
            vr = row[0]; vg = row[1]; vb = row[2];
        }
        const float3 value = make_float3(vr, vg, vb);
        const auto exp = planar_adam::sh_rest_group_exponent(value, valid);
        if (lane == k) exp_lane = exp;
        if (valid) {
            const int64_t off = int64_t(k) * cap + i;
            const char3 encoded = planar_adam::quantize_sh_rest_components(value, exp, make_float3(0.f, 0.f, 0.f));
            dst_rg[off] = planar_adam::pack_rg(encoded.x, encoded.y);
            dst_b[off] = encoded.z;
        }
    }
    auto* words = reinterpret_cast<planar_adam::ShRestExponent*>(dst_exp);
    if (lane < 15) words[int64_t(blk) * planar_adam::kShRestExpStride + lane] = exp_lane;
}

__global__ __launch_bounds__(128)
void dequantize_sh_rest_kernel(const uint16_t* __restrict__ src_rg, const int8_t* __restrict__ src_b,
                               const int8_t* __restrict__ src_exp, float* __restrict__ dst_n45,
                               int n, int cap) {
    const int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= n) return;
    const int blk = i >> 5;
    float* row = dst_n45 + int64_t(i) * 45;
    const auto* words = reinterpret_cast<const planar_adam::ShRestExponent*>(src_exp);
    for (int k = 0; k < 15; ++k) {
        const auto exp = words[int64_t(blk) * planar_adam::kShRestExpStride + k];
        const float3 c = planar_adam::load_sh_rest_coeff_exp(src_rg, src_b, cap, k, i, exp);
        row[k * 3 + 0] = c.x;
        row[k * 3 + 1] = c.y;
        row[k * 3 + 2] = c.z;
    }
}

__global__ __launch_bounds__(128)
void decode_opacity_variance_kernel(const uint16_t* __restrict__ geom_mv,
                                    const uint16_t* __restrict__ geom_exp,
                                    float* __restrict__ dst_var, int n, int cap) {
    const int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= n) return;
    const uint16_t w = geom_mv[int64_t(10) * cap + i];
    const uint16_t ep = geom_exp[int64_t(i >> 5) * planar_adam::kGeomExpStride + 10];
    const int8_t ev = static_cast<int8_t>((ep >> 8) & 0xffu);
    const float vr = float((w >> 8) & 0xffu) * planar_adam::pow2_fast(int(ev) - 8);
    dst_var[i] = vr * vr;
}

__global__ __launch_bounds__(128)
void zero_moments_rows_kernel(uint16_t* __restrict__ geom_mv, uint32_t* __restrict__ sh_mv,
                              const int64_t* __restrict__ rows, int n_rows, int cap) {
    const int idx = blockIdx.x * 128 + threadIdx.x;
    if (idx >= n_rows) return;
    const int64_t r = rows[idx];
    if (r < 0 || r >= cap) return;
    #pragma unroll
    for (int ch = 0; ch < kGeomChannels; ++ch) geom_mv[geometry_moment_offset(ch, r, cap)] = 0u;
    #pragma unroll
    for (int p = 0; p < kShPlanes; ++p) sh_mv[int64_t(p) * cap + r] = 0u;
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t u) {
    const uint32_t f = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
    return __uint_as_float(f);
}

__global__ void init_bbox_kernel(uint32_t* bbox) {
    if (threadIdx.x < 3) bbox[threadIdx.x] = 0xffffffffu;
    else if (threadIdx.x < 6) bbox[threadIdx.x] = 0u;
}

__global__ __launch_bounds__(256)
void reduce_bbox_kernel(const float* __restrict__ means, int n, uint32_t* __restrict__ bbox) {
    uint32_t lo[3] = {0xffffffffu, 0xffffffffu, 0xffffffffu};
    uint32_t hi[3] = {0u, 0u, 0u};
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        const float* p = means + int64_t(i) * 3;
        #pragma unroll
        for (int d = 0; d < 3; ++d) {
            const uint32_t u = float_to_ordered_u32(p[d]);
            lo[d] = min(lo[d], u);
            hi[d] = max(hi[d], u);
        }
    }
    #pragma unroll
    for (int d = 0; d < 3; ++d) {
        lo[d] = __reduce_min_sync(0xffffffffu, lo[d]);
        hi[d] = __reduce_max_sync(0xffffffffu, hi[d]);
    }
    if ((threadIdx.x & 31) == 0) {
        #pragma unroll
        for (int d = 0; d < 3; ++d) {
            atomicMin(bbox + d, lo[d]);
            atomicMax(bbox + 3 + d, hi[d]);
        }
    }
}

__device__ __forceinline__ uint64_t expand_bits_21(uint64_t v) {
    v &= 0x1fffffull;
    v = (v | (v << 32)) & 0x001F00000000FFFFull;
    v = (v | (v << 16)) & 0x001F0000FF0000FFull;
    v = (v | (v << 8))  & 0x100F00F00F00F00Full;
    v = (v | (v << 4))  & 0x10C30C30C30C30C3ull;
    v = (v | (v << 2))  & 0x1249249249249249ull;
    return v;
}

__global__ __launch_bounds__(256)
void encode_morton63_kernel(const float* __restrict__ means, int n, const uint32_t* __restrict__ bbox,
                            uint64_t* __restrict__ keys, int32_t* __restrict__ indices) {
    const float lx = ordered_u32_to_float(bbox[0]);
    const float ly = ordered_u32_to_float(bbox[1]);
    const float lz = ordered_u32_to_float(bbox[2]);
    const float sx = 2097151.f / fmaxf(1e-12f, ordered_u32_to_float(bbox[3]) - lx);
    const float sy = 2097151.f / fmaxf(1e-12f, ordered_u32_to_float(bbox[4]) - ly);
    const float sz = 2097151.f / fmaxf(1e-12f, ordered_u32_to_float(bbox[5]) - lz);
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        const float* p = means + int64_t(i) * 3;
        const uint64_t qx = static_cast<uint64_t>(min(2097151, max(0, __float2int_rd((p[0] - lx) * sx))));
        const uint64_t qy = static_cast<uint64_t>(min(2097151, max(0, __float2int_rd((p[1] - ly) * sy))));
        const uint64_t qz = static_cast<uint64_t>(min(2097151, max(0, __float2int_rd((p[2] - lz) * sz))));
        keys[i] = expand_bits_21(qx) | (expand_bits_21(qy) << 1) | (expand_bits_21(qz) << 2);
        indices[i] = i;
    }
}

__global__ __launch_bounds__(256)
void reduce_bbox_rebind_kernel(const float* __restrict__ src_means, const float* __restrict__ ov_means,
                               const int32_t* __restrict__ raw_src, int n_keep, int new_n,
                               uint32_t* __restrict__ bbox) {
    uint32_t lo[3] = {0xffffffffu, 0xffffffffu, 0xffffffffu};
    uint32_t hi[3] = {0u, 0u, 0u};
    for (int i = blockIdx.x * 256 + threadIdx.x; i < new_n; i += gridDim.x * 256) {
        const bool is_child = (i >= n_keep);
        const float* p = (is_child && ov_means)
            ? (ov_means + int64_t(i - n_keep) * 3)
            : (src_means + int64_t(raw_src[i]) * 3);
        #pragma unroll
        for (int d = 0; d < 3; ++d) {
            const uint32_t u = float_to_ordered_u32(p[d]);
            lo[d] = min(lo[d], u);
            hi[d] = max(hi[d], u);
        }
    }
    #pragma unroll
    for (int d = 0; d < 3; ++d) {
        lo[d] = __reduce_min_sync(0xffffffffu, lo[d]);
        hi[d] = __reduce_max_sync(0xffffffffu, hi[d]);
    }
    if ((threadIdx.x & 31) == 0) {
        #pragma unroll
        for (int d = 0; d < 3; ++d) {
            atomicMin(bbox + d, lo[d]);
            atomicMax(bbox + 3 + d, hi[d]);
        }
    }
}

__global__ __launch_bounds__(256)
void encode_morton63_rebind_kernel(const float* __restrict__ src_means, const float* __restrict__ ov_means,
                                   const int32_t* __restrict__ raw_src, int n_keep, int new_n,
                                   const uint32_t* __restrict__ bbox,
                                   uint64_t* __restrict__ keys, int32_t* __restrict__ indices) {
    const float lx = ordered_u32_to_float(bbox[0]);
    const float ly = ordered_u32_to_float(bbox[1]);
    const float lz = ordered_u32_to_float(bbox[2]);
    const float sx = 2097151.f / fmaxf(1e-12f, ordered_u32_to_float(bbox[3]) - lx);
    const float sy = 2097151.f / fmaxf(1e-12f, ordered_u32_to_float(bbox[4]) - ly);
    const float sz = 2097151.f / fmaxf(1e-12f, ordered_u32_to_float(bbox[5]) - lz);
    for (int i = blockIdx.x * 256 + threadIdx.x; i < new_n; i += gridDim.x * 256) {
        const bool is_child = (i >= n_keep);
        const float* p = (is_child && ov_means)
            ? (ov_means + int64_t(i - n_keep) * 3)
            : (src_means + int64_t(raw_src[i]) * 3);
        const uint64_t qx = static_cast<uint64_t>(min(2097151, max(0, __float2int_rd((p[0] - lx) * sx))));
        const uint64_t qy = static_cast<uint64_t>(min(2097151, max(0, __float2int_rd((p[1] - ly) * sy))));
        const uint64_t qz = static_cast<uint64_t>(min(2097151, max(0, __float2int_rd((p[2] - lz) * sz))));
        keys[i] = expand_bits_21(qx) | (expand_bits_21(qy) << 1) | (expand_bits_21(qz) << 2);
        indices[i] = i;
    }
}

template <bool ResetMoments>
__global__ __launch_bounds__(128)
void rebind_compact_warp_kernel(
    const uint16_t* __restrict__ src_sh_rg, const int8_t* __restrict__ src_sh_b, const int8_t* __restrict__ src_sh_exp,
    const uint16_t* __restrict__ src_geom_mv, const uint16_t* __restrict__ src_geom_exp,
    const uint32_t* __restrict__ src_sh_mv, const planar_adam::ShMomentExponent* __restrict__ src_sh_exp_m,
    uint16_t* __restrict__ dst_sh_rg, int8_t* __restrict__ dst_sh_b, int8_t* __restrict__ dst_sh_exp,
    uint16_t* __restrict__ dst_geom_mv, uint16_t* __restrict__ dst_geom_exp,
    uint32_t* __restrict__ dst_sh_mv, planar_adam::ShMomentExponent* __restrict__ dst_sh_exp_m,
    const int32_t* __restrict__ order, const int32_t* __restrict__ raw_src,
    int n_keep, int new_n, int source_stride, int target_stride) {
    const int n_aligned = (new_n + 31) & ~31;
    const int lane = threadIdx.x & 31;

    for (int i = blockIdx.x * 128 + threadIdx.x; i < n_aligned; i += gridDim.x * 128) {
        const bool valid = (i < new_n);
        const int idx = valid ? (order ? order[i] : i) : 0;
        const int s = valid ? raw_src[idx] : 0;
        const bool is_child = (!valid) || (idx >= n_keep);
        const int dst_blk = i >> 5;
        const int src_blk = s >> 5;

        const auto* src_words = reinterpret_cast<const planar_adam::ShRestExponent*>(src_sh_exp);
        auto* dst_words = reinterpret_cast<planar_adam::ShRestExponent*>(dst_sh_exp);
        auto rexp_lane = planar_adam::kEmptyShRestExponent;
        #pragma unroll 1
        for (int k = 0; k < 15; ++k) {
            float3 c = make_float3(0.f, 0.f, 0.f);
            if (valid) {
                const auto se = src_words[int64_t(src_blk) * planar_adam::kShRestExpStride + k];
                c = planar_adam::load_sh_rest_coeff_exp(src_sh_rg, src_sh_b, source_stride, k, s, se);
            }
            const auto exp = planar_adam::sh_rest_group_exponent(c, valid);
            if (lane == k) rexp_lane = exp;
            if (valid) {
                const int64_t off = int64_t(k) * target_stride + i;
                const char3 encoded = planar_adam::quantize_sh_rest_components(c, exp, make_float3(0.f, 0.f, 0.f));
                dst_sh_rg[off] = planar_adam::pack_rg(encoded.x, encoded.y);
                dst_sh_b[off] = encoded.z;
            }
        }
        if (lane < 15) dst_words[int64_t(dst_blk) * planar_adam::kShRestExpStride + lane] = rexp_lane;

        if constexpr (!ResetMoments) {
            uint16_t gexp_lane = planar_adam::pack_exp_pair(int8_t(-126), int8_t(-126));
            #pragma unroll 1
            for (int ch = 0; ch < kGeomChannels; ++ch) {
                float m = 0.f, vr = 0.f;
                if (!is_child) {
                    const uint16_t w = src_geom_mv[geometry_moment_offset(ch, s, source_stride)];
                    const uint16_t ep = src_geom_exp[int64_t(src_blk) * planar_adam::kGeomExpStride + ch];
                    const int8_t em = static_cast<int8_t>(ep & 0xffu);
                    const int8_t ev = static_cast<int8_t>((ep >> 8) & 0xffu);
                    m = float(static_cast<int8_t>(w & 0xffu)) * planar_adam::pow2_fast(int(em) - 7);
                    vr = float(static_cast<uint8_t>((w >> 8) & 0xffu)) * planar_adam::pow2_fast(int(ev) - 8);
                }
                const int8_t nem = planar_adam::block_exponent_from_max(planar_adam::warp_max_nonneg(fabsf(m)));
                const int8_t nev = planar_adam::block_exponent_from_max(planar_adam::warp_max_nonneg(vr));
                if (lane == ch) gexp_lane = planar_adam::pack_exp_pair(nem, nev);
                if (valid) {
                    const int8_t mq = planar_adam::quantize_i8_sr(m, planar_adam::pow2_fast(7 - int(nem)), 0.f);
                    const uint8_t vq = planar_adam::quantize_u8_sr(vr, planar_adam::pow2_fast(8 - int(nev)), 0.f);
                    dst_geom_mv[geometry_moment_offset(ch, i, target_stride)] = static_cast<uint16_t>(static_cast<uint8_t>(mq))
                                                       | (static_cast<uint16_t>(vq) << 8);
                }
            }
            if (lane < kGeomChannels) dst_geom_exp[int64_t(dst_blk) * planar_adam::kGeomExpStride + lane] = gexp_lane;

            auto sexp_lane = planar_adam::initial_sh_moment_exponents();
            #pragma unroll 1
            for (int p = 0; p < kShPlanes; ++p) {
                float mr = 0.f, mg = 0.f, mb = 0.f, vr = 0.f;
                if (!is_child) {
                    const uint32_t w = src_sh_mv[int64_t(p) * source_stride + s];
                    const uint16_t ep = src_sh_exp_m[int64_t(src_blk) * planar_adam::kShExpStride + p];
                    const float scm = planar_adam::pow2_fast(int(static_cast<int8_t>(ep & 0xffu)) - 7);
                    const float scv = planar_adam::pow2_fast(int(static_cast<int8_t>((ep >> 8) & 0xffu)) - 8);
                    mr = float(static_cast<int8_t>(w & 0xffu)) * scm;
                    mg = float(static_cast<int8_t>((w >> 8) & 0xffu)) * scm;
                    mb = float(static_cast<int8_t>((w >> 16) & 0xffu)) * scm;
                    vr = float(static_cast<uint8_t>((w >> 24) & 0xffu)) * scv;
                }
                const float lmax_m = fmaxf(fabsf(mr), fmaxf(fabsf(mg), fabsf(mb)));
                const int8_t nem = planar_adam::block_exponent_from_max(planar_adam::warp_max_nonneg(lmax_m));
                const int8_t nev = planar_adam::block_exponent_from_max(planar_adam::warp_max_nonneg(vr));
                if (lane == p) sexp_lane = planar_adam::pack_exp_pair(nem, nev);
                if (valid) {
                    const float inv_m = planar_adam::pow2_fast(7 - int(nem));
                    const float inv_v = planar_adam::pow2_fast(8 - int(nev));
                    const uint32_t b0 = static_cast<uint8_t>(planar_adam::quantize_i8_sr(mr, inv_m, 0.f));
                    const uint32_t b1 = static_cast<uint8_t>(planar_adam::quantize_i8_sr(mg, inv_m, 0.f));
                    const uint32_t b2 = static_cast<uint8_t>(planar_adam::quantize_i8_sr(mb, inv_m, 0.f));
                    const uint32_t b3 = planar_adam::quantize_u8_sr(vr, inv_v, 0.f);
                    dst_sh_mv[int64_t(p) * target_stride + i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
            }
            if (lane < kShPlanes) dst_sh_exp_m[int64_t(dst_blk) * planar_adam::kShExpStride + lane] = sexp_lane;
        }
    }
}

__global__ __launch_bounds__(256)
void rebind_core_params_kernel(
    const float* __restrict__ src_means, const float* __restrict__ src_scales,
    const float* __restrict__ src_rots, const float* __restrict__ src_ops, const float* __restrict__ src_dc,
    const float* __restrict__ ov_means, const float* __restrict__ ov_scales, const float* __restrict__ ov_ops,
    float* __restrict__ dst_means, float* __restrict__ dst_scales,
    float* __restrict__ dst_rots, float* __restrict__ dst_ops, float* __restrict__ dst_dc,
    const int32_t* __restrict__ order, const int32_t* __restrict__ raw_src,
    int n_keep, int new_n, int cap) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < new_n; i += gridDim.x * 256) {
        const int idx = order ? order[i] : i;
        const int s = raw_src[idx];
        const bool is_child = (idx >= n_keep);
        const int ci = idx - n_keep;

        const float* pm = (is_child && ov_means) ? (ov_means + int64_t(ci) * 3) : (src_means + int64_t(s) * 3);
        const float* ps = (is_child && ov_scales) ? (ov_scales + int64_t(ci) * 3) : (src_scales + int64_t(s) * 3);
        dst_means[int64_t(i) * 3 + 0] = pm[0];
        dst_means[int64_t(i) * 3 + 1] = pm[1];
        dst_means[int64_t(i) * 3 + 2] = pm[2];
        dst_scales[int64_t(i) * 3 + 0] = ps[0];
        dst_scales[int64_t(i) * 3 + 1] = ps[1];
        dst_scales[int64_t(i) * 3 + 2] = ps[2];
        reinterpret_cast<float4*>(dst_rots)[i] = reinterpret_cast<const float4*>(src_rots)[s];
        dst_ops[i] = (is_child && ov_ops) ? ov_ops[ci] : src_ops[s];
        dst_dc[0 * int64_t(cap) + i] = src_dc[0 * int64_t(cap) + s];
        dst_dc[1 * int64_t(cap) + i] = src_dc[1 * int64_t(cap) + s];
        dst_dc[2 * int64_t(cap) + i] = src_dc[2 * int64_t(cap) + s];
    }
}

__global__ __launch_bounds__(256)
void rebind_aux_stats_kernel(
    const float* __restrict__ s_grad, const float* __restrict__ s_abs, const int32_t* __restrict__ s_denom,
    const uint8_t* __restrict__ s_evis, const int32_t* __restrict__ s_ms,
    const float* __restrict__ s_vcnt, const float* __restrict__ s_meta,
    const float* __restrict__ s_ehi, const float* __restrict__ s_elo,
    float* __restrict__ d_grad, float* __restrict__ d_abs, int32_t* __restrict__ d_denom,
    uint8_t* __restrict__ d_evis, int32_t* __restrict__ d_ms,
    float* __restrict__ d_vcnt, float* __restrict__ d_meta,
    float* __restrict__ d_ehi, float* __restrict__ d_elo,
    const int32_t* __restrict__ order, const int32_t* __restrict__ raw_src,
    int n_keep, int new_n, int child_step,
    bool do_grad, bool do_evis, bool do_freq, bool do_ms) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < new_n; i += gridDim.x * 256) {
        const int idx = order ? order[i] : i;
        const int s = raw_src[idx];
        const bool is_child = (idx >= n_keep);

        if (do_grad) {
            d_grad[i] = is_child ? 0.f : s_grad[s];
            d_abs[i] = is_child ? 0.f : s_abs[s];
            d_denom[i] = is_child ? 0 : s_denom[s];
        }
        if (do_evis) {
            d_evis[i] = is_child ? uint8_t(0) : s_evis[s];
        }
        if (do_ms) {
            d_ms[i] = is_child ? child_step : s_ms[s];
        }
        if (do_freq) {
            d_vcnt[i] = is_child ? 0.f : s_vcnt[s];
            d_ehi[i] = is_child ? 0.f : s_ehi[s];
            d_elo[i] = is_child ? 0.f : s_elo[s];
            d_meta[int64_t(i) * 3 + 0] = is_child ? 0.f : s_meta[int64_t(s) * 3 + 0];
            d_meta[int64_t(i) * 3 + 1] = is_child ? 0.f : s_meta[int64_t(s) * 3 + 1];
            d_meta[int64_t(i) * 3 + 2] = is_child ? 0.f : s_meta[int64_t(s) * 3 + 2];
        }
    }
}

// 1-warp-per-row coalesced gather for [new_n, 27] probe arrays (lanes 0..26 map 1:1 to probes 0..26!)
__global__ __launch_bounds__(256)
void rebind_aux_probes_warp_kernel(
    const uint16_t* __restrict__ s_pseen, const uint16_t* __restrict__ s_phigh, const float* __restrict__ s_ploss,
    uint16_t* __restrict__ d_pseen, uint16_t* __restrict__ d_phigh, float* __restrict__ d_ploss,
    const int32_t* __restrict__ order, const int32_t* __restrict__ raw_src,
    int n_keep, int new_n, const int32_t* __restrict__ probe_slots) {
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int grid_warps = gridDim.x * 8;
    for (int i = blockIdx.x * 8 + warp_in_blk; i < new_n; i += grid_warps) {
        const int idx = order ? order[i] : i;
        const int s = raw_src[idx];
        const bool is_child = (idx >= n_keep);
        if (lane < 27) {
            const int64_t dst = int64_t(i) * 27 + lane;
            if (is_child) {
                d_pseen[dst] = 0u;
                d_phigh[dst] = 0u;
                d_ploss[dst] = 0.f;
            } else {
                const int64_t src = int64_t(probe_slots ? probe_slots[s] : s) * 27 + lane;
                d_pseen[dst] = s_pseen[src];
                d_phigh[dst] = s_phigh[src];
                d_ploss[dst] = s_ploss[src];
            }
        }
    }
}

__global__ __launch_bounds__(256)
void rebind_probe_slots_kernel(const int32_t* __restrict__ src_slots, int32_t* __restrict__ dst_slots,
                               const int32_t* __restrict__ order, const int32_t* __restrict__ raw_src,
                               int n_keep, int new_n, int first_child_slot) {
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < new_n; row += gridDim.x * blockDim.x) {
        const int src = order ? order[row] : row;
        dst_slots[row] = src < n_keep ? src_slots[raw_src[src]] : first_child_slot + (src - n_keep);
    }
}

__global__ __launch_bounds__(256)
void opacity_decay_kernel(float* __restrict__ ops, int n, float decay) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        const float p = fminf(1.f - 1e-6f, fmaxf(1e-6f, sigmoidf_fast(ops[i]) * decay));
        ops[i] = __logf(p / (1.f - p));
    }
}

// Fused GPU long-axis densification (select parents + split in-place + emit keep & child overrides!)
template <bool InlineProbeClear>
__global__ __launch_bounds__(256)
void axis_densify_kernel(SessionBuffers buf, int n, int step,
                         float grad_thresh, float shrink, float offset_mult,
                         float child_op_scale, float prune_min_op, float densify_prune_min_op,
                         bool op_gate, bool clear_probes,
                         int32_t* __restrict__ out_keep, int32_t* __restrict__ out_child_src,
                         float* __restrict__ out_ov_means, float* __restrict__ out_ov_scales,
                         float* __restrict__ out_ov_ops, int* __restrict__ d_counts, int max_out) {
    const int lane = threadIdx.x & 31;
    const float ls_other = 0.5f * log1pf(-shrink * shrink);
    const float ls_long = log1pf(-shrink);
    const int64_t stride = buf.moment_stride;
    const int n_aligned = (n + 31) & ~31;

    for (int i = blockIdx.x * 256 + threadIdx.x; i < n_aligned; i += gridDim.x * 256) {
        const bool valid = (i < n);
        bool pkeep = false;
        bool ckeep = false;
        V3 c_mean(0.f), c_scale(0.f);
        float c_op = 0.f;

        if (valid) {
            const float denom = float(max(1, buf.denom[i]));
            const float sg = buf.xyz_grad_accum[i] / denom;
            const float ag = buf.xyz_grad_accum_abs[i] / denom;
            const float r = fminf(1.f, fmaxf(0.f, (sg + 1e-8f) / (ag + 1e-8f)));
            const float x = 1.f - r;
            const float x2 = x * x, x4 = x2 * x2, x8 = x4 * x4;
            const float x15 = x8 * x4 * x2 * x;
            const float op = sigmoidf_fast(buf.opacities[i]);
            bool sel = (ag * (0.8f + 25.f * x15) >= grad_thresh);
            if (op_gate) sel = sel && (op * child_op_scale >= prune_min_op);

            if (sel) {
                const V3 pm = load_model_triplet(buf.means + int64_t(i) * 3);
                const V3 ps = load_model_triplet(buf.scales + int64_t(i) * 3);
                const V4 pr = load_model_rotation(buf.rotations + int64_t(i) * 4);
                int axis = 0;
                float longest = ps.x;
                if (ps.y > longest) { longest = ps.y; axis = 1; }
                if (ps.z > longest) { longest = ps.z; axis = 2; }
                const M3 R = quat_to_rotmat(pr);
                const V3 delta = R[axis] * (__expf(longest) * offset_mult);
                const V3 ns(ps.x + (axis == 0 ? ls_long : ls_other),
                            ps.y + (axis == 1 ? ls_long : ls_other),
                            ps.z + (axis == 2 ? ls_long : ls_other));
                const float nop_p = fminf(1.f - 1e-6f, fmaxf(1e-6f, op * child_op_scale));
                const float nop_l = __logf(nop_p / (1.f - nop_p));

                buf.means[int64_t(i) * 3 + 0] = pm.x + delta.x;
                buf.means[int64_t(i) * 3 + 1] = pm.y + delta.y;
                buf.means[int64_t(i) * 3 + 2] = pm.z + delta.z;
                buf.scales[int64_t(i) * 3 + 0] = ns.x;
                buf.scales[int64_t(i) * 3 + 1] = ns.y;
                buf.scales[int64_t(i) * 3 + 2] = ns.z;
                buf.opacities[i] = nop_l;

                #pragma unroll
                for (int ch = 0; ch < kGeomChannels; ++ch) buf.geom_mv[geometry_moment_offset(ch, i, stride)] = 0u;
                #pragma unroll
                for (int p = 0; p < kShPlanes; ++p) buf.sh_mv[int64_t(p) * stride + i] = 0u;
                buf.moment_start[i] = step;
                buf.ever_visible[i] = 0u;
                if (InlineProbeClear && clear_probes) {
                    const int64_t pbase = int64_t(probe_slot(buf, i)) * 27;
                    #pragma unroll
                    for (int c = 0; c < 27; ++c) {
                        buf.probe_seen[pbase + c] = 0u;
                        buf.probe_high[pbase + c] = 0u;
                        buf.probe_loss[pbase + c] = 0.f;
                    }
                }

                pkeep = (nop_p >= densify_prune_min_op);
                ckeep = pkeep;
                c_mean = pm - delta;
                c_scale = ns;
                c_op = nop_l;
            } else {
                pkeep = (op >= densify_prune_min_op);
            }
        }

        const uint32_t kmask = __ballot_sync(0xffffffffu, pkeep);
        if (kmask) {
            int kbase = 0;
            if (lane == 0) kbase = atomicAdd(d_counts + 0, __popc(kmask));
            kbase = __shfl_sync(0xffffffffu, kbase, 0);
            if (pkeep) {
                const int kslot = kbase + __popc(kmask & ((1u << lane) - 1u));
                if (kslot < max_out) out_keep[kslot] = i;
            }
        }
        const uint32_t cmask = __ballot_sync(0xffffffffu, ckeep);
        if (cmask) {
            int cbase = 0;
            if (lane == 0) cbase = atomicAdd(d_counts + 1, __popc(cmask));
            cbase = __shfl_sync(0xffffffffu, cbase, 0);
            if (ckeep) {
                const int cslot = cbase + __popc(cmask & ((1u << lane) - 1u));
                if (cslot < max_out) {
                    out_child_src[cslot] = i;
                    out_ov_means[int64_t(cslot) * 3 + 0] = c_mean.x;
                    out_ov_means[int64_t(cslot) * 3 + 1] = c_mean.y;
                    out_ov_means[int64_t(cslot) * 3 + 2] = c_mean.z;
                    out_ov_scales[int64_t(cslot) * 3 + 0] = c_scale.x;
                    out_ov_scales[int64_t(cslot) * 3 + 1] = c_scale.y;
                    out_ov_scales[int64_t(cslot) * 3 + 2] = c_scale.z;
                    out_ov_ops[cslot] = c_op;
                }
            }
        }
    }
}

#ifdef LITE_PARITY_AXIS_PROBE_CLEAR
__global__ __launch_bounds__(256)
void clear_axis_parent_probes_kernel(SessionBuffers buf, const int32_t* __restrict__ parent_rows,
                                     const int* __restrict__ d_child_count, int capacity) {
    const int lane = threadIdx.x & 31;
    const int start = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int stride = gridDim.x * blockDim.x / 32;
    const int count = min(*d_child_count, capacity);
    if (lane >= 27) return;
    for (int child = start; child < count; child += stride) {
        const int64_t cell = int64_t(probe_slot(buf, parent_rows[child])) * 27 + lane;
        buf.probe_seen[cell] = 0u;
        buf.probe_high[cell] = 0u;
        buf.probe_loss[cell] = 0.f;
    }
}
#endif

template <bool IncludeStruct>
__global__ __launch_bounds__(256)
void reset_stats_kernel(float* __restrict__ xyz_grad, float* __restrict__ xyz_abs, int32_t* __restrict__ denom,
                        float* __restrict__ view_cnt, float* __restrict__ max_eta,
                        float* __restrict__ eta_high, float* __restrict__ eta_low,
                        uint8_t* __restrict__ ever_vis,
                        uint16_t* __restrict__ probe_seen, uint16_t* __restrict__ probe_high,
                        float* __restrict__ probe_loss, int n, bool clear_packed_visibility) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        xyz_grad[i] = 0.f;
        xyz_abs[i] = 0.f;
        denom[i] = 0;
        if constexpr (IncludeStruct) {
            view_cnt[i] = 0.f;
            max_eta[3 * i + 0] = 0.f; max_eta[3 * i + 1] = 0.f; max_eta[3 * i + 2] = 0.f;
            eta_high[i] = 0.f;
            eta_low[i] = 0.f;
            ever_vis[i] = 0u;
            if (probe_seen) {
                const int64_t pbase = int64_t(i) * 27;
                #pragma unroll
                for (int c = 0; c < 27; ++c) {
                    probe_seen[pbase + c] = 0u;
                    probe_high[pbase + c] = 0u;
                    probe_loss[pbase + c] = 0.f;
                }
            }
        }
    }
}
