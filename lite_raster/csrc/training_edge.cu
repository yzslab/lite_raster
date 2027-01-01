// Central differences on the resized RGB target. Each output block samples a
// one-pixel halo. Only the single-channel gradient and two extrema survive.
#include <cuda_runtime.h>
#include <math_constants.h>

namespace {
constexpr int W=32, H=8, N=W*H;

__device__ float interp(float a, float b, float f) {
    return (1.f-f)*a + f*b;
}

__device__ float3 sample(const unsigned char* rgb, int x, int y, int iw, int ih, float sx, float sy) {
    float px = fmaxf(0.f, sx*(x+.5f)-.5f);
    float py = fmaxf(0.f, sy*(y+.5f)-.5f);
    int xx = min(int(px),iw-1), yy = min(int(py),ih-1);
    int right = int(xx+1<iw), below = yy+1<ih? iw:0;
    float f = px-xx, g = py-yy;
    float result[3];
    #pragma unroll
    for (int c=0; c<3; ++c) {
        const unsigned char* p = rgb + (c*ih+yy)*iw+xx;
        float a = __fmul_rn(float(p[0]),1.f/255.f);
        float b = __fmul_rn(float(p[right]),1.f/255.f);
        float d = __fmul_rn(float(p[below]),1.f/255.f);
        float e = __fmul_rn(float(p[below+right]),1.f/255.f);
        result[c] = interp(interp(a,b,f),interp(d,e,f),g);
    }
    return make_float3(result[0],result[1],result[2]);
}

__device__ float difference(float3 a, float3 b) {
    return (fabsf(a.x-b.x)+fabsf(a.y-b.y)+fabsf(a.z-b.z))*(1.f/3.f);
}

__global__ void initialize(float2* extrema, int b) {
    int index = blockIdx.x*blockDim.x + threadIdx.x;
    if (index<b) extrema[index]=make_float2(CUDART_INF_F,0.f);
}

__global__ void derivative(const unsigned char* __restrict__ rgb, float* __restrict__ out,
                            float2* extrema, int iw, int ih, int w, int h, float sx, float sy) {
    const int v = blockIdx.z, t = threadIdx.x, ax = t%W, ay = t/W;
    const int ox = blockIdx.x*W, oy = blockIdx.y*H;
    const int x = ox+ax, y = oy+ay;
    __shared__ float3 tile[H+2][W+2];
    for (int i=t; i<(H+2)*(W+2); i+=N) {
        int u = i%(W+2), r = i/(W+2);
        int px = ox+u-1, py = oy+r-1;
        if (unsigned(px)<unsigned(w) && unsigned(py)<unsigned(h))
            tile[r][u] = sample(rgb+3*v*iw*ih,px,py,iw,ih,sx,sy);
    }
    __syncthreads();
    bool inner = x>0 && x<w-1 && y>0 && y<h-1;
    float g = 0.f;
    if (inner) {
        float dx = difference(tile[ay+1][ax+2],tile[ay+1][ax]);
        float dy = difference(tile[ay][ax+1],tile[ay+2][ax+1]);
        g = fmaxf(dx,dy);
        out[(v*h+y)*w+x] = g;
    }
    float mn = inner ? g : CUDART_INF_F;
    #pragma unroll
    for (int offset=16; offset>0; offset>>=1) {
        g = fmaxf(g,__shfl_down_sync(0xffffffff,g,offset));
        mn = fminf(mn,__shfl_down_sync(0xffffffff,mn,offset));
    }
    if (!ax && mn<CUDART_INF_F) {
        // All gradients are finite and nonnegative.
        atomicMin((unsigned*)&extrema[v].x,__float_as_uint(mn));
        atomicMax((unsigned*)&extrema[v].y,__float_as_uint(g));
    }
}

__global__ void normalize(float* out, const float2* __restrict__ extrema, int w, int h) {
    int x = blockIdx.x*W+threadIdx.x%W, y = blockIdx.y*H+threadIdx.x/W, v = blockIdx.z;
    if (x>=w || y>=h) return;
    float value = 0.f;
    const int i=(v*h+y)*w+x;
    if (x>0 && y>0 && x<w-1 && y<h-1) {
        float2 mm=extrema[v];
        value = fminf(1.f,fmaxf(0.f,1.f-(out[i]-mm.x)/fmaxf(mm.y-mm.x,1.e-8f)));
    }
    out[i] = value*value;
}
}

extern "C" int edge(const unsigned char* in, float* out, float2* extrema, int b, int ih, int iw,
                    int h, int w, cudaStream_t stream) {
    const dim3 grid((w+W-1)/W,(h+H-1)/H,b);
    initialize<<<(b+63)/64,64,0,stream>>>(extrema,b);
    derivative<<<grid,N,0,stream>>>(in,out,extrema,iw,ih,w,h,float(iw)/w,float(ih)/h);
    normalize<<<grid,N,0,stream>>>(out,extrema,w,h);
    return cudaGetLastError();
}
