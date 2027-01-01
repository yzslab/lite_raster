// One thread per compact row. The same model row may occur in several views,
// but never in multiple compact rows under the verified renderer contract.
#include <cuda_runtime.h>
#include <cstdint>

namespace {
template <typename Index>
__global__ void accumulate(float* sum, float* count, const float2* grad, const bool* hit,
                           const float2* scale, const Index* ids, int b, int n, float mult,
                           int per_view, int size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t row = ids ? ids[i] : i;
    if (row < 0 || row >= size) return;
    float s = sum[row], hits = 0.f;
    for (int v = 0; v < b; ++v) {
        const int k = v * n + i;
        if (hit[k]) {
            const float2 g = grad[k];
            const float2 r = scale ? scale[per_view ? v : 0] : make_float2(1.f, 1.f);
            const float x = __fmul_rn(__fmul_rn(g.x, r.x), mult);
            const float y = __fmul_rn(__fmul_rn(g.y, r.y), mult);
            s += sqrtf(__fmaf_rn(y, y, __fmul_rn(x, x)));
            hits += 1.f;
        }
    }
    if (hits != 0.f) {
        sum[row] = s;
        count[row] += hits;
    }
}
}

extern "C" int update(float* sum, float* count, float2* grad, bool* hit, float2* scale, void* ids,
                      int b, int n, float mult, int per_view, int size, int wide, cudaStream_t stream) {
    #define LAUNCH(T) accumulate<T><<<(n+255)/256,256,0,stream>>>(sum,count,grad,hit,scale, \
        static_cast<T*>(ids),b,n,mult,per_view,size)
    if (wide) LAUNCH(int64_t); else LAUNCH(int32_t);
    #undef LAUNCH
    return cudaGetLastError();
}
