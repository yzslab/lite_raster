#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>

struct __align__(16) PackedSplat {
    float2 xy;
    float3 q, rgb;
    float opacity;
    int id;
    float2 support_radius;
};
static_assert(sizeof(PackedSplat)==48);

struct __align__(16) PackedHalf2Splat {
    float2 xy;
    float3 q, rgb;
    float opacity, slope;
    float2 cross_root;
};
static_assert(sizeof(PackedHalf2Splat)==sizeof(PackedSplat));

constexpr float Half2PowerScale = -.7213475204444817f;

__device__ __forceinline__ float3 half2_conic(float3 q) {
    const float slope=sqrtf(-Half2PowerScale*q.x), cross=(-Half2PowerScale*q.y)/slope;
    const float residual=fmaf(-cross,cross,-Half2PowerScale*q.z);
    return make_float3(slope,cross,sqrtf(fmaxf(residual,0.f)));
}

__device__ __forceinline__ PackedHalf2Splat make_packed_half2_splat(const float2 *xy,const float3 *q,
                                                      const float3 *rgb,const float *opacity,int id) {
    const float3 shape=q[id], coeff=half2_conic(shape);
    return {xy[id],shape,rgb[id],opacity[id],coeff.x,make_float2(coeff.y,coeff.z)};
}

__device__ __forceinline__ float2 fp32_support_radius(float3 q,float opacity) {
    const float qprod=q.x*q.z, det=fmaf(q.x,q.z,-q.y*q.y);
    if (!(q.x>0.f && q.z>0.f && det>1e-3f*qprod && opacity>0.f))
        return make_float2(CUDART_INF_F,CUDART_INF_F);
    const float bound=2.f*fmaxf(0.f,__logf(opacity*255.f))+1e-3f;
    const float rx=sqrtf(bound*q.z/det),ry=sqrtf(bound*q.x/det);
    if (isnan(rx) || isnan(ry)) return make_float2(CUDART_INF_F,CUDART_INF_F);
    return make_float2(rx*1.01f+.05f,ry*1.01f+.05f);
}

__device__ __forceinline__ PackedSplat make_packed_splat(const float2 *xy,const float3 *q,const float3 *rgb,
                                                         const float *opacity,int id) {
    return {xy[id],q[id],rgb[id],opacity[id],id,fp32_support_radius(q[id],opacity[id])};
}
