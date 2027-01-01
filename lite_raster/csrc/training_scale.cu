// FP32 camera-wise pixel footprint constraint without any [points, cameras] arrays.
#include <cuda_runtime.h>
#include <cstdint>

namespace {
__global__ void limits(const float3* __restrict__ centers, const float* __restrict__ fx,
                       const float* __restrict__ widths, const float3* __restrict__ means,
                       const float* __restrict__ factors, float* out, int n, int cameras,
                       float threshold, float inner, float delta, float scale, float extra,
                       float inv_std, float max_size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float3 p = means[i];
    float ratio = inner;
    if (factors && factors[i]>threshold) {
        float a = fminf(1.f, __fsub_rn(factors[i],threshold));
        ratio = __fadd_rn(__fmul_rn(a,delta),inner);
    }
    float bound = 9999999.f;
    #pragma unroll 4
    for (int j=0; j<cameras; ++j) {
        const float3 c = centers[j];
        float x = p.x-c.x, y = p.y-c.y, z = p.z-c.z;
        float dist = sqrtf(__fmaf_rn(z,z,__fmaf_rn(y,y,__fmul_rn(x,x))));
        float pixels = __fmul_rn(__fmul_rn(__fmul_rn(widths[j],ratio),scale),extra);
        float value = __fmul_rn(__fdiv_rn(pixels,fx[j]), fmaxf(.5f,dist));
        bound = fminf(bound,__fmul_rn(value,inv_std));
    }
    out[i] = max_size>0.f ? fminf(max_size,bound) : bound;
}
}

extern "C" int camera_limits(const float3* centers, const float* fx, const float* widths,
                              const float3* means, const float* factors, float* out, int n, int m,
                              float threshold, float inner, float delta, float scale, float extra,
                              float inv_std, float max_size, cudaStream_t stream) {
    limits<<<(n+255)/256,256,0,stream>>>(centers,fx,widths,means,factors,out,n,m,
        threshold,inner,delta,scale,extra,inv_std,max_size);
    return cudaGetLastError();
}
