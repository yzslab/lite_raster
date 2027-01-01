// Full-resolution supervision evaluated at the original depth camera size.
// Consume the packed depth (uint16) and normal (uint8) planes without making
// dense FP32 copies. Reduction and derivative conventions follow weighted_pixels.
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

struct View {
    const unsigned short* depth;
    const unsigned char* d_mask;
    const unsigned char* normal;
    const unsigned char* n_mask;
    const float* rotation;
    int rs, cs;
    float scale, bias, weight;
};

namespace {
__device__ float signum(float a) { return float(a>0.f)-float(a<0.f); }

__device__ float3 camera_normal(const unsigned char* p) {
    float x=float(p[0])*(1.f/255.f)*2.f-1.f;
    float y=float(p[1])*(1.f/255.f)*2.f-1.f;
    float z=float(p[2])*(1.f/255.f)*2.f-1.f;
    float m=fmaxf(1.e-12f,sqrtf(__fmaf_rn(z,z,__fmaf_rn(y,y,x*x))));
    return make_float3(x/m,y/m,z/m);
}
__device__ float rotated(const float3 v,const View &view,int c) {
    const float* r=view.rotation+c*view.cs;
    return __fmaf_rn(v.z,r[2*view.rs],__fmaf_rn(v.y,r[view.rs],v.x*r[0]));
}

template<bool normalize>
__device__ float cosine(float3 normal, float3 target, float weight, float mask, float3 &gradient) {
    float length=normalize?sqrtf(normal.x*normal.x+normal.y*normal.y+normal.z*normal.z):1.f;
    float denom=fmaxf(length,1.e-12f);
    float3 unit=make_float3(normal.x/denom,normal.y/denom,normal.z/denom);
    float dot=target.x*unit.x+target.y*unit.y+target.z*unit.z;
    float jac=signum(dot)*weight*mask*(1.f/denom);
    float q=normalize && length>=1.e-12f?dot:0.f;
    gradient=make_float3(jac*(target.x-unit.x*q),jac*(target.y-unit.y*q),jac*(target.z-unit.z*q));
    return fabsf(dot)*weight*mask;
}

template<bool Depth, bool FromDepth, bool Normal>
__global__ void evaluate(View view,int n,float applicable,
                         const float* depth, const float3* from_depth, const float* normal,
                         const float* pixel_weight, const float* edge,
                         float* grad_depth,float3* grad_from_depth,float* grad_normal,double* sums) {
    int j = blockIdx.x*blockDim.x+threadIdx.x;
    float ld=0.f,lz=0.f,ln=0.f,valid=0.f;
    if (j<n) {
        float w=pixel_weight[j];
        if constexpr (Depth) {
            float m=view.d_mask ? view.d_mask[j] : 1.f;
            float t=fmaxf(0.f,float(view.depth[j])*(1.f/65535.f)*view.scale+view.bias);
            float x=depth[j];
            float applied=applicable<=0.f || x<applicable ? 1.f : 0.f;
            float d=(t*m-x*m*applied)*w;
            ld=fabsf(d);
            grad_depth[j]=-(signum(d)*w*applied*m);
        }
        if constexpr (FromDepth || Normal) {
            valid=view.n_mask ? view.n_mask[j] : 1.f;
            float3 a=camera_normal(view.normal+3*j);
            float normal_weight=w*edge[j];
            if constexpr (FromDepth)
                lz=cosine<false>(from_depth[j],a,normal_weight,valid,grad_from_depth[j]);
            if constexpr (Normal) {
                float3 world=make_float3(rotated(a,view,0),rotated(a,view,1),rotated(a,view,2));
                float3 pred=make_float3(normal[j],normal[n+j],normal[2*n+j]);
                float3 g;
                ln=cosine<true>(pred,world,normal_weight,valid,g);
                grad_normal[j]=g.x;
                grad_normal[n+j]=g.y;
                grad_normal[2*n+j]=g.z;
            }
        }
        if (!j) sums[4]=view.weight;
    }
    #pragma unroll
    for (int i=16;i>0;i>>=1) {
        if constexpr (Depth) ld+=__shfl_down_sync(0xffffffffu,ld,i);
        if constexpr (FromDepth) lz+=__shfl_down_sync(0xffffffffu,lz,i);
        if constexpr (Normal) ln+=__shfl_down_sync(0xffffffffu,ln,i);
        if constexpr (FromDepth || Normal) valid+=__shfl_down_sync(0xffffffffu,valid,i);
    }
    if (!(threadIdx.x%32)) {
        if constexpr (Depth) atomicAdd(sums,double(ld));
        if constexpr (FromDepth) atomicAdd(sums+1,double(lz));
        if constexpr (Normal) atomicAdd(sums+2,double(ln));
        if constexpr (FromDepth || Normal) atomicAdd(sums+3,double(valid));
    }
}
}

extern "C" int geometry(const View* views,int b,int n,float applicable,
                        const float* depth,const float3* from_depth,const float* normal,
                        const float* pixel_weight,const float* edge,
                        float* grad_depth,float3* grad_from_depth,float* grad_normal,
                        double* sums,cudaStream_t stream) {
    for (int v=0;v<b;++v) {
        int pos=v*n;
        evaluate<(FLAGS & 1) != 0, (FLAGS & 2) != 0, (FLAGS & 4) != 0>
            <<<(n+255)/256,256,0,stream>>>(views[v],n,applicable,(depth ? depth+pos : nullptr),(from_depth ? from_depth+pos : nullptr),(normal ? normal+3*pos : nullptr),
            pixel_weight+pos,(edge ? edge+pos : nullptr),(grad_depth ? grad_depth+pos : nullptr),(grad_from_depth ? grad_from_depth+pos : nullptr),(grad_normal ? grad_normal+3*pos : nullptr),sums+5*v);
        if (auto status=cudaGetLastError()) return status;
    }
    return cudaSuccess;
}
