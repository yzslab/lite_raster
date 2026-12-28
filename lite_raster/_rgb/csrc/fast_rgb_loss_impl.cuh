// ============================================================================
// 4. Device-control wrapper for 0-smem uint8 rolling 3x3 SSIM+L1+L2 loss
// ============================================================================
__device__ __forceinline__ float roll3_f(float s[2], float v, float mid) {
    const float out = s[1] + v;
    s[1] = s[0] + mid * v;
    s[0] = v;
    return out;
}

__device__ __forceinline__ float3 ssim3_d(float mu1, float sx, float mu2, float sy,
                                          float sxx, float syy, float sxy,
                                          float C1, float scaled_C2, float edge_sq) {
    const float v1 = sxx - mu1 * sx;
    const float v2 = syy - mu2 * sy;
    const float v12 = sxy - mu1 * sy;
    const float C = 2.f * mu1 * mu2 + C1;
    const float D = 2.f * v12 + scaled_C2;
    const float A = mu1 * mu1 + mu2 * mu2 + C1;
    const float B = v1 + v2 + scaled_C2;
    const float inv_ab = __frcp_rn(A * B);
    const float cd_inv_ab2 = C * D * inv_ab * inv_ab;
    return make_float3(
        mu2 * fmaf(edge_sq, D, -C) * inv_ab - mu1 * cd_inv_ab2 * fmaf(edge_sq, B, -A),
        -cd_inv_ab2 * A,
        C * inv_ab);
}

template <int B>
__global__ __launch_bounds__(64)
void fast_loss_px2_u8_kernel(SessionBuffers buf, const StepControl* __restrict__ ctrl,
                             int H, int W, int strip_rows, int strips_x) {
    constexpr int kHalo = 2;
    constexpr int kCols = 28;
    constexpr float kEdge = 0.307801329123f;
    constexpr float kRatio = 0.384397341753f / kEdge;
    constexpr float kEdgeSq = kEdge * kEdge;
    constexpr float kC1 = 0.0001f;
    constexpr float kScaledC2 = 0.0009f / kEdgeSq;
    constexpr float kInv255 = 1.f / 255.f;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int strip = blockIdx.x * 2 + warp;
    const int strip_y = strip / strips_x;
    const int strip_x = strip - strip_y * strips_x;
    const int y0 = strip_y * strip_rows;
    if (y0 >= H) return;

    const int x = strip_x * kCols + lane - kHalo;
    const bool reads = (unsigned(x) < unsigned(W));
    const bool writes = (lane < kCols) && (x + kHalo < W);
    const int rows = min(strip_rows, (H - y0 + 1) & ~1);
    const int px2_h = (H + 1) >> 1;
    const int plane_px2 = px2_h * W;

    const int view_idx = blockIdx.z / 3;
    const int ch = blockIdx.z - view_idx * 3;
    const uint8_t* tgt_base = ctrl->targets[view_idx] + ch * H * W;
    const int img_plane_off = (view_idx * 3 + ch) * plane_px2;

    const float inv_n = ctrl->grad_scale / float(int64_t(3) * H * W);
    const float w_ssim = -2.0f * ctrl->lambda_dssim * inv_n;
    const float w_l1 = ctrl->lambda_l1 * inv_n;
    const float w_l2 = 2.0f * ctrl->lambda_l2 * inv_n;

    float mom[5][2] = {};
    float flt[3][2] = {};
    float2 center[2] = {};

    const int y_begin = y0 - kHalo;
    const int y_end = y0 + rows + kHalo;
    int px2_idx = img_plane_off + (y_begin >> 1) * W + x;

    for (int y = y_begin; y < y_end; y += 2, px2_idx += W) {
#ifdef LITE_PARITY_LOSS_LOOKAHEAD
        const int next_y = y + 2;
        if (reads && unsigned(next_y) < unsigned(H) && next_y < y_end) {
            asm volatile("prefetch.global.L1 [%0];" :: "l"(buf.out_px2 + px2_idx + W));
            planar_adam::prefetch_l2(tgt_base + next_y * W + x);
            if (next_y + 1 < H)
                planar_adam::prefetch_l2(tgt_base + (next_y + 1) * W + x);
        }
#endif
        float ir[2] = {0.f, 0.f};
        float tr[2] = {0.f, 0.f};
        if (reads && unsigned(y) < unsigned(H)) {
            const __half2 h = buf.out_px2[px2_idx];
            ir[0] = __low2float(h);
            tr[0] = float(tgt_base[y * W + x]) * kInv255;
            if (y + 1 < H) {
                ir[1] = __high2float(h);
                tr[1] = float(tgt_base[(y + 1) * W + x]) * kInv255;
            }
        }
        float grad[2];
        #pragma unroll
        for (int o = 0; o < 2; ++o) {
            const float a0 = ir[o], b0 = tr[o];
            const float a1 = __shfl_down_sync(0xffffffffu, a0, 1);
            const float b1 = __shfl_down_sync(0xffffffffu, b0, 1);
            const float a2 = __shfl_down_sync(0xffffffffu, a0, 2);
            const float b2 = __shfl_down_sync(0xffffffffu, b0, 2);

            const float ra1 = kRatio * a1, rb1 = kRatio * b1;
            const float sx  = roll3_f(mom[0], a0 + a2 + ra1, kRatio);
            const float sxx = roll3_f(mom[1], a0 * a0 + a2 * a2 + ra1 * a1, kRatio);
            const float sy  = roll3_f(mom[2], b0 + b2 + rb1, kRatio);
            const float syy = roll3_f(mom[3], b0 * b0 + b2 * b2 + rb1 * b1, kRatio);
            const float sxy = roll3_f(mom[4], a0 * b0 + a2 * b2 + ra1 * b1, kRatio);

            const bool inside = (unsigned(x + 1) < unsigned(W)) && (unsigned(y + o - 1) < unsigned(H));
            const float3 d = ssim3_d(kEdgeSq * sx, sx, kEdgeSq * sy, sy, sxx, syy, sxy,
                                     kC1, kScaledC2, kEdgeSq);
            const float dv[3] = {inside ? d.x : 0.f, inside ? d.y : 0.f, inside ? d.z : 0.f};
            float fd[3];
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                const float hsum = dv[k] + __shfl_down_sync(0xffffffffu, dv[k], 2)
                                 + kRatio * __shfl_down_sync(0xffffffffu, dv[k], 1);
                fd[k] = roll3_f(flt[k], hsum, kRatio);
            }
            const float p1 = center[o].x, p2 = center[o].y;
            const float diff = p1 - p2;
            const float ssim_t = w_ssim * (fd[0] + p1 * fd[1] + p2 * fd[2]);
            const float l1_t = (w_l1 != 0.f) ? (w_l1 * (float(diff > 0.f) - float(diff < 0.f))) : 0.f;
            grad[o] = fmaf(w_l2, diff, ssim_t + l1_t);
            center[o] = make_float2(a2, b2);
        }
        const int py = y - kHalo;
        if (writes && py >= y0) {
            buf.dL_dpx2[px2_idx - W + kHalo] = __floats2half2_rn(grad[0], (py + 1 < H) ? grad[1] : 0.f);
        }
    }
}
