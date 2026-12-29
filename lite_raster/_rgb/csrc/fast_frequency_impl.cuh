// ============================================================================
// 6. Frequency & 27-probe observation kernel (runs on 30 steps: step <= 600, % 20 == 0)
// ============================================================================
__device__ __forceinline__ uint32_t pcg_hash(uint32_t input) {
    const uint32_t state = input * 747796405u + 2891336453u;
    const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

__device__ __forceinline__ float sample_half_map(const __half* map, int w, int h, float x, float y) {
    if (!(x > -1.f && x < w && y > -1.f && y < h)) return 0.f;
    const int ix = __float2int_rd(x), iy = __float2int_rd(y);
    const float fx = x - ix, fy = y - iy;
    float v = 0.f;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int px = ix + i, py = iy + j;
            if (px >= 0 && px < w && py >= 0 && py < h)
                v += __half2float(map[py * w + px]) * (i ? fx : 1.f - fx) * (j ? fy : 1.f - fy);
        }
    }
    return v;
}

__device__ __forceinline__ float sample_dpx2_abs(const __half2* dpx2, int view_idx, int w, int h,
                                                 float inv_scale, float x, float y) {
    const int ix = __float2int_rd(x), iy = __float2int_rd(y);
    const float fx = x - ix, fy = y - iy;
    const int px2_h = (h + 1) >> 1;
    const int plane = px2_h * w;
    const int base = view_idx * 3 * plane;
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int px = ix + i, py = iy + j;
            if (px < 0 || px >= w || py < 0 || py >= h) continue;
            const int idx = (py >> 1) * w + px;
            const bool odd = (py & 1) != 0;
            float val = 0.f;
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                const __half2 hv = dpx2[base + c * plane + idx];
                val += fabsf(odd ? __high2float(hv) : __low2float(hv));
            }
            sum += (val * inv_scale) * (i ? fx : 1.f - fx) * (j ? fy : 1.f - fy);
        }
    }
    return sum;
}

__device__ __forceinline__ bool frequency_gradient_passes(
    const px2::ProjectedGradRecord& gr, const StepControl* ctrl) {
    const float gx = gr.d_xy_x * (0.5f * float(ctrl->W));
    const float gy = gr.d_xy_y * (0.5f * float(ctrl->H));
    return gx * gx + gy * gy > ctrl->freq_grad_thresh2;
}

template <int B>
__global__ void gate_frequency_gradient_kernel(SessionBuffers buf, const StepControl* ctrl) {
    if (buf.capacity_retry && buf.capacity_retry[0]) return;
    const int n = ctrl->n;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const uint8_t visible = visibility_mask<B>(buf, i);
        #pragma unroll
        for (int camera = 0; camera < B; ++camera) {
            if (!(visible & (1u << camera))) continue;
            const int64_t row = int64_t(camera) * ctrl->raster_stride + i;
            if (buf.freq_max_t[row] > 0.f
                && (!gradients_are_ready(buf, row, ctrl) || !frequency_gradient_passes(buf.d_packed[row], ctrl)))
                buf.freq_max_t[row] = 0.f;
        }
    }
}

template <int B, bool GradientGated, bool Indexed = false>
__device__ __forceinline__
void observe_frequency_rows(SessionBuffers buf, const StepControl* __restrict__ ctrl,
                            const int64_t* gaussian_ids = nullptr, const float* inverse_scale = nullptr) {
    if (buf.capacity_retry && buf.capacity_retry[0]) return;
    const int n = ctrl->n;
    const int W = ctrl->W, H = ctrl->H;
    for (int i = blockIdx.x * 128 + threadIdx.x; i < n; i += gridDim.x * 128) {
        const uint8_t vis = visibility_mask<B>(buf, i);
        if (!vis) continue;
        const int row = Indexed ? static_cast<int>(gaussian_ids[i]) : i;
        if (sigmoidf_fast(buf.opacities[row]) <= ctrl->freq_op_thresh) {
            #pragma unroll
            for (int cam = 0; cam < B; ++cam) {
                if ((vis & (1u << cam)) == 0u) continue;
                const int64_t gid = int64_t(cam) * ctrl->raster_stride + i;
                if (buf.freq_max_t[gid] > 0.f) __stcs(buf.freq_max_t + gid, 0.f);
            }
            continue;
        }

        float axes[9];
        bool have_axes = false;
        float seen = 0.f, high = 0.f, low = 0.f;
        float max_eta[3] = {0.f, 0.f, 0.f};

        #pragma unroll
        for (int cam = 0; cam < B; ++cam) {
            if ((vis & (1u << cam)) == 0u) continue;
            const int64_t gid = int64_t(cam) * ctrl->raster_stride + i;
            if (!(buf.freq_max_t[gid] > 0.f)) continue;
            __stcs(buf.freq_max_t + gid, 0.f);

            if constexpr (!GradientGated) {
                if (!gradients_are_ready(buf, gid, ctrl) || !frequency_gradient_passes(buf.d_packed[gid], ctrl)) continue;
            }

            if (!have_axes) {
                const V4 q = load_model_rotation(buf.rotations + 4 * row);
                const V3 rs = load_model_triplet(buf.scales + 3 * row);
                const M3 Rq = quat_to_rotmat(q);
                const float sx = __expf(rs.x), sy = __expf(rs.y), sz = __expf(rs.z);
                axes[0] = Rq[0][0] * sx; axes[1] = Rq[1][0] * sy; axes[2] = Rq[2][0] * sz;
                axes[3] = Rq[0][1] * sx; axes[4] = Rq[1][1] * sy; axes[5] = Rq[2][1] * sz;
                axes[6] = Rq[0][2] * sx; axes[7] = Rq[1][2] * sy; axes[8] = Rq[2][2] * sz;
                have_axes = true;
            }

            const px2::Px2Splat sp = buf.splats[gid];
            float2 sample = sp.xy;
            {
                const float inv = __fdividef(1.f, fmaxf(1e-30f, sp.c0 * sp.c2 - sp.c1 * sp.c1));
                const float l11 = sqrtf(fmaxf(1e-6f, sp.c2 * inv));
                const float l21 = -sp.c1 * inv / l11;
                const float l22 = sqrtf(fmaxf(1e-6f, sp.c0 * inv - l21 * l21));
                const uint32_t draw = ctrl->freq_seed ^ uint32_t(8 * ctrl->step + cam);
                const uint32_t h1 = pcg_hash(uint32_t(row) ^ pcg_hash(draw));
                const uint32_t h2 = pcg_hash(uint32_t(row) ^ pcg_hash(draw ^ 0x9e3779b9u ^ pcg_hash(0u)));
                const float u = 1.f - float(h1 >> 8) * 0x1p-24f;
                const float v = float(h2 >> 8) * 0x1p-24f;
                const float mag = sqrtf(-2.f * __logf(fmaxf(u, 1e-7f)));
                float sn, cs;
                __sincosf(6.283185307179586f * v, &sn, &cs);
                sample.x += l11 * (mag * cs);
                sample.y += l21 * (mag * cs) + l22 * (mag * sn);
            }

            const __half* fmap = ctrl->freq_maps[cam];
            if (!fmap) continue;
            const float wavelength = sample_half_map(fmap, W, H, sample.x - 0.5f, sample.y - 0.5f) + 1e-5f;

            const int cid = ctrl->cam_idx[cam];
            const float* view = buf.all_views + 16 * cid;
            const float* K = buf.all_K + 9 * cid;
            const float depth = buf.z_view[gid];
            const float inv_z = __fdividef(1.f, depth + 1e-7f);
            const float dx_f = K[0] * inv_z, dy_f = K[4] * inv_z;
            const float x_lim = 0.65f * float(W), y_lim = 0.65f * float(H);
            const float dzx = inv_z * fminf(x_lim, fmaxf(-x_lim, sp.xy.x - K[2]));
            const float dzy = inv_z * fminf(y_lim, fmaxf(-y_lim, sp.xy.y - K[5]));

            float eta[3], paxes[9];
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                const float ax = view[0] * axes[k] + view[1] * axes[3 + k] + view[2] * axes[6 + k];
                const float ay = view[4] * axes[k] + view[5] * axes[3 + k] + view[6] * axes[6 + k];
                const float az = view[8] * axes[k] + view[9] * axes[3 + k] + view[10] * axes[6 + k];
                paxes[k] = ax; paxes[3 + k] = ay; paxes[6 + k] = az;
                const float u = dx_f * ax - dzx * az;
                const float v = dy_f * ay - dzy * az;
                eta[k] = sqrtf(u * u + v * v + 1e-8f) * wavelength;
                max_eta[k] = fmaxf(max_eta[k], eta[k]);
            }

            if (ctrl->probe_radius > 0.f && buf.probe_seen) {
                const float fx = K[0], fy = K[4];
                const float cx_c = 0.5f * float(W - 1), cy_c = 0.5f * float(H - 1);
                const float vx = (sp.xy.x - K[2]) * depth / fx;
                const float vy = (sp.xy.y - K[5]) * depth / fy;
                const float xl = 0.65f * float(W) / fx, yl = 0.65f * float(H) / fy;
                const float gscale = float(W * H) / 3.f;
                const int64_t probe_base = int64_t(probe_slot(buf, row)) * 27;
                for (int cell = 0; cell < 27; ++cell) {
                    const float ox = float(cell / 9 - 1) * ctrl->probe_radius;
                    const float oy = float((cell / 3) % 3 - 1) * ctrl->probe_radius;
                    const float oz = float(cell % 3 - 1) * ctrl->probe_radius;
                    const float pz = depth + paxes[6] * ox + paxes[7] * oy + paxes[8] * oz;
                    if (pz <= 0.2f) continue;
                    const float tx = (vx + paxes[0] * ox + paxes[1] * oy + paxes[2] * oz) / pz;
                    const float ty = (vy + paxes[3] * ox + paxes[4] * oy + paxes[5] * oz) / pz;
                    const float sx = fx * tx + cx_c, sy = fy * ty + cy_c;
                    if (sx < 0.f || sx >= float(W) || sy < 0.f || sy >= float(H)) continue;
                    const float pdx = fx / pz, pdy = fy / pz;
                    const float pcx = -pdx * fminf(xl, fmaxf(-xl, tx));
                    const float pcy = -pdy * fminf(yl, fmaxf(-yl, ty));
                    float pmax = 0.f;
                    #pragma unroll
                    for (int a_k = 0; a_k < 3; ++a_k) {
                        const float pu = pdx * paxes[a_k] + pcx * paxes[6 + a_k];
                        const float pv = pdy * paxes[3 + a_k] + pcy * paxes[6 + a_k];
                        pmax = fmaxf(pmax, pu * pu + pv * pv + 1e-8f);
                    }
                    const float pfreq = sample_half_map(fmap, W, H, sx, sy) + 1e-5f;
                    const int64_t pid = probe_base + cell;
                    buf.probe_seen[pid] += 1u;
                    buf.probe_high[pid] += (sqrtf(pmax) * pfreq > ctrl->eta_high) ? 1u : 0u;
                    buf.probe_loss[pid] += gscale * sample_dpx2_abs(buf.dL_dpx2, cam, W, H, (Indexed ? *inverse_scale : ctrl->inv_grad_scale), sx, sy);
                }
            }

            const float mv = fmaxf(eta[0], fmaxf(eta[1], eta[2]));
            seen += 1.f;
            high += (mv > ctrl->eta_high) ? 1.f : 0.f;
            low  += (mv <= ctrl->eta_low) ? 1.f : 0.f;
        }

        if (seen > 0.f) {
            buf.accum_view_count[row] += seen;
            buf.eta_high_count[row] += high;
            buf.eta_low_count[row] += low;
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                buf.max_eta_3ch[3 * row + k] = fmaxf(buf.max_eta_3ch[3 * row + k], max_eta[k]);
            }
        }
    }
}

template <int B, bool GradientGated = false>
__global__ __launch_bounds__(128)
void fast_observe_frequency_kernel(SessionBuffers buf, const StepControl* __restrict__ ctrl) {
    observe_frequency_rows<B, GradientGated>(buf, ctrl);
}
