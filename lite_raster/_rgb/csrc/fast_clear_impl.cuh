// ============================================================================
// 3. Low-priority concurrent clearing of ONLY visible 32B packed gradient rows
// ============================================================================
template <int B, bool HasAbs, bool HasFreq, int Threads = 128>
__global__ __launch_bounds__(Threads)
void fast_clear_visible_grads_kernel(SessionBuffers buf, const StepControl* __restrict__ ctrl) {
    const int n = ctrl->n;
    const int aligned = (n + 31) & ~31;
    const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
    const float2 z2 = make_float2(0.f, 0.f);
    for (int i = blockIdx.x * Threads + threadIdx.x; i < aligned; i += gridDim.x * Threads) {
        const uint8_t vis = i < n ? visibility_mask<B>(buf, i) : 0u;
        if (!__any_sync(0xffffffffu, vis != 0u)) continue;
        if (!vis) continue;
        if constexpr (Threads == 32) buf.d_opacity[i] = 0.f;
        else __stcs(buf.d_opacity + i, 0.f);
        #pragma unroll
        for (int cam = 0; cam < B; ++cam) {
            if ((vis & (1u << cam)) == 0u) continue;
            const int64_t g = int64_t(cam) * ctrl->raster_stride + i;
            float4* p4 = reinterpret_cast<float4*>(buf.d_packed + g);
            if constexpr (Threads == 32) {
                p4[0] = z4;
                p4[1] = z4;
                if constexpr (HasAbs) reinterpret_cast<float2*>(buf.d_absgrad)[g] = z2;
            } else {
                __stcs(p4 + 0, z4);
                __stcs(p4 + 1, z4);
                if constexpr (HasAbs) __stcs(reinterpret_cast<float2*>(buf.d_absgrad) + g, z2);
            }
            if constexpr (HasFreq) {
                __stcs(buf.freq_max_t + g, 0.f);
            }
        }
    }
}
