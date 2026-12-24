#pragma once
#include <cuda_runtime.h>
#include <cstdint>

#include "projection_api.h"
#include "rounding.cuh"

namespace lite_raster {
__device__ inline void adam_update(AdamGroup a, int64_t dst, float g) {
    float m = a.beta1 * a.first[dst] + (1.f - a.beta1) * g;
    float v = a.beta2 * a.second[dst] + (1.f - a.beta2) * g * g;
    // Projection uses fast math. Match standalone Adam's sqrt and division.
    a.param[dst] += __fdiv_rn(-a.lr * m, __fsqrt_rn(v) + a.eps);
    a.first[dst] = m;
    a.second[dst] = v;
}

template<bool BF16> __device__ inline float load_value(const float *p, int64_t index) {
    if constexpr (BF16) return __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(p)[index]);
    return p[index];
}

template<bool BF16> __device__ inline void store_value(float *p, int64_t index, float value, unsigned random) {
    if constexpr (BF16) reinterpret_cast<__nv_bfloat16 *>(p)[index] = stochastic(value, random);
    else p[index] = value;
}

// Keep the FP32 contraction identical in the packed and scalar BF16 row
// updates. A one-bit difference can change stochastic rounding.
__device__ inline float row_adam_first(float beta, float old, float grad) {
    return __fmaf_rn(1.f-beta,grad,__fmul_rn(beta,old));
}

__device__ inline float row_adam_parameter(float rate,float first,float old,bool second_of_pair) {
    return second_of_pair ? __fadd_rn(old,__fmul_rn(-rate,first)) : __fmaf_rn(-rate,first,old);
}

template<int Format, bool BF16Param> __device__ inline void adam_update_format(AdamGroup a, int64_t dst,
                                                                             float g, float row_rate=0.f) {
    if constexpr (Format==0 && !BF16Param) {
        adam_update(a,dst,g);
    } else {
        const unsigned random = mix32(static_cast<unsigned>(dst)^a.seed);
        float m = g;
        if constexpr (Format!=3) {
            const float old=load_value<Format!=0>(a.first,dst);
            if constexpr (Format==2 && BF16Param) m=row_adam_first(a.beta1,old,g);
            else m=a.beta1*old+(1.f-a.beta1)*g;
            store_value<Format!=0>(a.first,dst,m,random);
        }
        float delta;
        if constexpr (Format<2) {
            const float v = a.beta2*load_value<Format==1>(a.second,dst)+(1.f-a.beta2)*g*g;
            store_value<Format==1>(a.second,dst,v,random>>16);
            delta = __fdiv_rn(-a.lr*m,__fsqrt_rn(v)+a.eps);
        } else delta = -row_rate*m;
        const float old=load_value<BF16Param>(a.param,dst);
        const float p=Format==2 && BF16Param ? row_adam_parameter(row_rate,m,old,false) : old+delta;
        store_value<BF16Param>(a.param,dst,p,mix32(static_cast<unsigned>(dst)^a.seed^0xd1b54a35u));
    }
}

template<bool BF16Param> __device__ inline void adam_update_selected(AdamGroup a, int64_t dst, float g,
                                                                  float row_rate=0.f) {
    switch (a.moment_format) {
        case 0: adam_update_format<0,BF16Param>(a,dst,g,row_rate); break;
        case 1: adam_update_format<1,BF16Param>(a,dst,g,row_rate); break;
        case 2: adam_update_format<2,BF16Param>(a,dst,g,row_rate); break;
        case 3: adam_update_format<3,BF16Param>(a,dst,g,row_rate); break;
    }
}

// Two aligned BF16 coefficients of the same Gaussian. Write each stochastic
// rounding independently, including the odd-width SH3 row edges in the caller.
template<int Format> __device__ inline void adam_update_pair(AdamGroup a,int64_t dst,float2 gradient,float rate) {
    auto *param=reinterpret_cast<__nv_bfloat162*>(a.param)+dst/2;
    auto *first=reinterpret_cast<__nv_bfloat162*>(a.first);
    auto *second=reinterpret_cast<__nv_bfloat162*>(a.second);
    const __nv_bfloat162 old=*param;
    float m[2]={gradient.x,gradient.y},v[2]={};
    if constexpr (Format==0) {
        m[0]=a.beta1*a.first[dst]+(1.f-a.beta1)*gradient.x;
        m[1]=a.beta1*a.first[dst+1]+(1.f-a.beta1)*gradient.y;
        v[0]=a.beta2*a.second[dst]+(1.f-a.beta2)*gradient.x*gradient.x;
        v[1]=a.beta2*a.second[dst+1]+(1.f-a.beta2)*gradient.y*gradient.y;
    } else if constexpr (Format!=3) {
        const __nv_bfloat162 previous=first[dst/2];
        if constexpr (Format==2) {
            m[0]=row_adam_first(a.beta1,__bfloat162float(previous.x),gradient.x);
            m[1]=row_adam_first(a.beta1,__bfloat162float(previous.y),gradient.y);
        } else {
            m[0]=a.beta1*__bfloat162float(previous.x)+(1.f-a.beta1)*gradient.x;
            m[1]=a.beta1*__bfloat162float(previous.y)+(1.f-a.beta1)*gradient.y;
        }
        if constexpr (Format==1) {
            const __nv_bfloat162 variance=second[dst/2];
            v[0]=a.beta2*__bfloat162float(variance.x)+(1.f-a.beta2)*gradient.x*gradient.x;
            v[1]=a.beta2*__bfloat162float(variance.y)+(1.f-a.beta2)*gradient.y*gradient.y;
        }
    }
    const unsigned r0=mix32(static_cast<unsigned>(dst)^a.seed), r1=mix32(static_cast<unsigned>(dst+1)^a.seed);
    if constexpr (Format==0) {
        a.first[dst]=m[0]; a.first[dst+1]=m[1];
        a.second[dst]=v[0]; a.second[dst+1]=v[1];
    } else if constexpr (Format!=3) {
        first[dst/2]=__halves2bfloat162(stochastic(m[0],r0),stochastic(m[1],r1));
        if constexpr (Format==1) second[dst/2]=__halves2bfloat162(stochastic(v[0],r0>>16),stochastic(v[1],r1>>16));
    }
    const float delta0=Format<2?__fdiv_rn(-a.lr*m[0],__fsqrt_rn(v[0])+a.eps):-rate*m[0];
    const float delta1=Format<2?__fdiv_rn(-a.lr*m[1],__fsqrt_rn(v[1])+a.eps):-rate*m[1];
    const float old0=__bfloat162float(old.x),old1=__bfloat162float(old.y);
    const float p0=Format==2 ? row_adam_parameter(rate,m[0],old0,false) : old0+delta0;
    const float p1=Format==2 ? row_adam_parameter(rate,m[1],old1,true) : old1+delta1;
    *param=__halves2bfloat162(stochastic(p0,mix32(static_cast<unsigned>(dst)^a.seed^0xd1b54a35u)),
                             stochastic(p1,mix32(static_cast<unsigned>(dst+1)^a.seed^0xd1b54a35u)));
}

__device__ inline void adam_update_selected_pair(AdamGroup a,int64_t dst,float2 g,float rate) {
    switch (a.moment_format) {
        case 0: adam_update_pair<0>(a,dst,g,rate); break;
        case 1: adam_update_pair<1>(a,dst,g,rate); break;
        case 2: adam_update_pair<2>(a,dst,g,rate); break;
        case 3: adam_update_pair<3>(a,dst,g,rate); break;
    }
}
} // namespace lite_raster
