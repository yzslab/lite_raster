// Independent reverse-replay buckets with forward T/RGB prefix checkpoints.
// RGB-only, camera-major ids, and the native FP32 alpha/termination convention.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include "bucket_api.cuh"
#include "bucket_packed.cuh"
#include "bucket_tasks.cuh"

#ifndef BUCKET_SIZE
#define BUCKET_SIZE 64
#endif
#ifndef WARP_GROUP
#define WARP_GROUP 1
#endif
#ifndef HALF_CACHE
#define HALF_CACHE 0
#endif
#ifndef USE_BOUNDS
#define USE_BOUNDS 1
#endif
#ifndef HALF_MODE
#define HALF_MODE 0
#endif
#ifndef PACK_HALF2_CONIC
#define PACK_HALF2_CONIC 0
#endif
#ifndef LOG_GRAD
#define LOG_GRAD 0
#endif
#ifndef FAST_RCP
#define FAST_RCP 0
#endif
#ifndef REGION_MASK
#define REGION_MASK 0
#endif
#ifndef EDGE_GUARD
#define EDGE_GUARD 0
#endif
#define USE_LOG_GRAD (LOG_GRAD || HALF_MODE >= 4)

namespace {
constexpr int BucketSize = BUCKET_SIZE, Warps = 4, Group = WARP_GROUP;
constexpr int PairRows = 2 * (32 / TileWidth);
constexpr unsigned All = 0xffffffffu;
static_assert(BucketSize == 32 || BucketSize == 64 || BucketSize == 128);
static_assert(Group == 1 || Group == 2 || Group == 4);

struct __align__(16) Splat {
    float2 xy;
    float3 q, rgb;
    float opacity;
    int id;
    float2 support_radius;
#if HALF_MODE > 0
    float4 power;
#endif
#if HALF_MODE == 5
    __half2 coefficients[3];
    float support;
#endif
};

__device__ __forceinline__ Splat prepare_splat(Splat s,float xref,float yref,float3 coeff) {
#if HALF_MODE > 0
    constexpr float k=Half2PowerScale;
    const float determinant=fmaf(s.q.x,s.q.z,-s.q.y*s.q.y);
    bool safe=s.q.x>0.f && s.q.z>0.f && s.opacity>0.f &&
        determinant>1e-3f*s.q.x*s.q.z && isfinite(s.opacity);
    safe=safe && fabsf(s.xy.x-xref)<4080.f && fabsf(s.xy.y-yref)<4080.f &&
        fabsf(s.q.x)<=1e6f && fabsf(s.q.y)<=1e6f && fabsf(s.q.z)<=1e6f;
    s.power=make_float4(k*s.q.x,k*s.q.y,k*s.q.z,safe?__log2f(s.opacity):CUDART_NAN_F);
    const float slope=coeff.x, cross=coeff.y, r=coeff.z;
    const float residual=fmaf(-cross,cross,-k*s.q.z);
    const float u0=fmaf(cross,yref-s.xy.y,slope*(xref-s.xy.x)),v0=r*(yref-s.xy.y);
    safe=safe && residual>=0.f && slope<=16.f && fabsf(cross)<=16.f && r<=16.f &&
        fabsf(u0)<=32.f && fabsf(v0)<=32.f;
    if (!safe)
        s.power.w=CUDART_NAN_F;
    s.coefficients[0]=__floats2half2_rn(slope,cross);
    s.coefficients[1]=__floats2half2_rn(r,u0);
    s.coefficients[2]=__floats2half2_rn(v0,s.power.w);
    const float margin=.002f*(fabsf(u0)+fabsf(v0)+7.5f*(slope+fabsf(cross)+r))+.01f;
    const float radius=sqrtf(fmaxf(0.f,s.power.w+8.f)+.03f)+margin;
    s.support=radius*radius/(-k);
#endif
    return s;
}

__device__ __forceinline__ float sigma_at(float3 q, float dx, float dy) {
    const float yy = __fmul_rn(__fmul_rn(q.z, dy), dy);
    const float diag = __fmaf_rn(__fmul_rn(q.x, dx), dx, yy);
    return __fmaf_rn(__fmul_rn(q.y, dx), dy, __fmul_rn(.5f, diag));
}

#if HALF_MODE > 0
struct AlphaPair {
    float2 raw;
};

__device__ __forceinline__ __half2 exp2_pair(__half2 value) {
    __half2 result;
    asm("ex2.approx.f16x2 %0, %1;" : "=r"(*reinterpret_cast<unsigned *>(&result))
                                  : "r"(*reinterpret_cast<const unsigned *>(&value)));
    return result;
}

__device__ __forceinline__ float guarded_raw(Splat s,float raw,float dx,float dy) {
    if constexpr (EDGE_GUARD) {
        // Density and saturation decisions are especially sensitive to small
        // exponent errors. Use the reference arithmetic in a narrow band.
        if (raw>=.98f || (raw>=.0037f && raw<=.00415f)) {
            const float sigma=sigma_at(s.q,dx,dy);
            return sigma<0.f?0.f:s.opacity*__expf(-sigma);
        }
    }
    return raw;
}

// Both kernels use the identical vertical pixel pair and power difference.
// FP32 fallback protects degenerate ellipses and very distant centers.
__device__ __forceinline__ AlphaPair alpha_pair(Splat s,float dx,float dy0,float dy1,__half2 lx,__half2 ly) {
    if (isfinite(s.power.w)) {
        const __half2 a=__half2half2(__low2half(s.coefficients[0]));
        const __half2 b=__half2half2(__high2half(s.coefficients[0]));
        const __half2 c=__half2half2(__low2half(s.coefficients[1]));
        const __half2 u0=__half2half2(__high2half(s.coefficients[1]));
        const __half2 v0=__half2half2(__low2half(s.coefficients[2]));
        const __half2 l=__half2half2(__high2half(s.coefficients[2]));
        const __half2 u=__hfma2(a,lx,__hfma2(b,ly,u0)),v=__hfma2(c,ly,v0);
        const __half2 p=__hfma2(__hneg2(u),u,__hfma2(__hneg2(v),v,l));
        const __half2 value=exp2_pair(p);
        const float2 raw=EDGE_GUARD?__half22float2(value):
            __half22float2(__hmul2(value,__hge2(p,__float2half2_rn(-8.f))));
        return {make_float2(guarded_raw(s,raw.x,dx,dy0),guarded_raw(s,raw.y,dx,dy1))};
    }
    const float sigma0=sigma_at(s.q,dx,dy0),sigma1=sigma_at(s.q,dx,dy1);
    const float f0=sigma0<0.f?0.f:__expf(-sigma0),f1=sigma1<0.f?0.f:__expf(-sigma1);
    return {make_float2(s.opacity*f0,s.opacity*f1)};
}
#endif


__device__ __forceinline__ size_t checkpoint_index(int slot, int local) {
    return size_t(slot) * TileArea + local;
}

__device__ __forceinline__ void write_state(BucketArgs data, int slot, int local, float t, float r, float g, float b) {
    const size_t index = checkpoint_index(slot, local);
    if constexpr (HALF_CACHE) {
        uint2 result;
        // Most RGBs use a fixed 128x scale, retaining the precision of small
        // suffixes. Very bright features use a smaller shared power-of-two scale.
        const float maximum=fmaxf(fabsf(r),fmaxf(fabsf(g),fabsf(b)));
        const int exponent=min(7,141-int((__float_as_uint(maximum)>>23)&255));
        data.state_exponents[index]=exponent;
        const float scale=ldexpf(1.f,exponent);
        const __half2 tr = __floats2half2_rn(t, r*scale), gb = __floats2half2_rn(g*scale, b*scale);
        result.x = *reinterpret_cast<const unsigned *>(&tr);
        result.y = *reinterpret_cast<const unsigned *>(&gb);
        static_cast<uint2 *>(data.states)[index] = result;
    } else {
        static_cast<float4 *>(data.states)[index] = make_float4(t, r, g, b);
    }
}

__device__ __forceinline__ float4 read_state(BucketArgs data, int slot, int local) {
    const size_t index = checkpoint_index(slot, local);
    if constexpr (HALF_CACHE) {
        const uint2 words = static_cast<const uint2 *>(data.states)[index];
        const float2 tr = __half22float2(*reinterpret_cast<const __half2 *>(&words.x));
        const float2 gb = __half22float2(*reinterpret_cast<const __half2 *>(&words.y));
        const float scale=ldexpf(1.f,-int(data.state_exponents[index]));
        return make_float4(tr.x, tr.y*scale, gb.x*scale, gb.y*scale);
    } else {
        return static_cast<const float4 *>(data.states)[index];
    }
}

#include "bucket_order.cuh"

__device__ __forceinline__ Splat unpack_splat(BucketArgs data,int id,float xref,float yref);
template<int Strips> __global__ void bucket_forward(BucketArgs data, int width, int height) {
    constexpr int Threads = TileArea / (2 * Strips), Stage = Strips == 1 ? 128 : Threads;
    Args a = data.raster;
    const int tw = Strips == 1 ? gridDim.x : width, th = Strips == 1 ? gridDim.y : height;
    const int tiles = tw * th * (Strips == 1 ? gridDim.z : a.cameras);
    const int linear = Strips == 1 ? (blockIdx.z * th + blockIdx.y) * tw + blockIdx.x : blockIdx.x / Strips;
    const int strip = blockIdx.x % Strips;
    const int tile=data.order?data.order[linear]:linear;
    const int camera=tile/(tw*th),tx=tile%tw,ty=(tile/tw)%th;
    const int pair_row = threadIdx.y + strip * (TileHeight / (2 * Strips));
    const long long pixel_base=static_cast<long long>(camera)*a.width*a.height;
    a.out[RGB]=static_cast<float*>(a.out[RGB])+3*pixel_base;
    if constexpr (FLAGS & ReturnAlpha)
        a.out[Alpha]=static_cast<float*>(a.out[Alpha])+pixel_base;
    a.cache[Last]=static_cast<int*>(a.cache[Last])+pixel_base;
    a.cache[Trans]=static_cast<float*>(a.cache[Trans])+pixel_base;
    a.in[Background]=static_cast<float*>(a.in[Background])+3*camera;
    const int x=tx*TileWidth+threadIdx.x,y=ty*TileHeight+2*pair_row;
    const int tid=threadIdx.y*TileWidth+threadIdx.x;
    const int *offsets = static_cast<const int *>(a.in[Offsets]);
    const int begin = offsets[tile], end = tile+1 == tiles ? a.count : offsets[tile+1];
    const int *ids = static_cast<const int *>(a.in[Ids]);
    const int base_slot = begin / BucketSize;
    const int area = a.width*a.height;
    const float xref=tx*TileWidth+.5f*TileWidth,yref=ty*TileHeight+.5f*TileHeight;
#if HALF_MODE == 5
    const __half2 lx=__float2half2_rn(x+.5f-xref);
    const __half2 ly=__floats2half2_rn(y+.5f-yref,y+1.5f-yref);
#else
    const __half2 lx={},ly={};
#endif
    __shared__ Splat splats[Stage];
    __shared__ int last_warp[Threads / 32];
    const bool inside[2] = {x < a.width && y < a.height, x < a.width && y+1 < a.height};
    bool done[2] = {!inside[0], !inside[1]};
    int last[2] = {-1,-1};
    float trans[2] = {1.f,1.f};
    float rgb[3][2] = {};
#if HALF_CACHE == 2
    float previous[3][2]={};
    int written[2]={0,0};
#endif
    for (int base = begin; base < end; base += Stage) {
        if constexpr (Strips == 1) {
            if (!__syncthreads_or(!done[0] || !done[1]))
                break;
        } else {
            __syncwarp(All);
            if (!__any_sync(All, !done[0] || !done[1]))
                break;
        }
        const int length = min(Stage, end-base);
        if constexpr (Threads == Stage) {
            if (tid < length)
                splats[tid] = unpack_splat(data,ids[base+tid],xref,yref);
        } else {
            for (int i=tid;i<length;i+=Threads)
                splats[i] = unpack_splat(data,ids[base+i],xref,yref);
        }
        if constexpr (Strips == 1) __syncthreads();
        else __syncwarp(All);
        for (int chunk=0;chunk<(Strips == 1 ? length : 32);chunk+=32) {
            const int lane=tid&31, warp=Strips == 1 ? tid>>5 : 0;
            bool hit=chunk+lane<length;
            if (hit) {
                const Splat candidate=splats[chunk+lane];
                const float xmin=tx*TileWidth+.5f,ymin=ty*TileHeight+PairRows*(warp+strip*(Threads/32))+.5f;
                const float dx=candidate.xy.x-fminf(fmaxf(candidate.xy.x,xmin),xmin+(TileWidth-1));
                const float dy=candidate.xy.y-fminf(fmaxf(candidate.xy.y,ymin),ymin+(PairRows-1));
                hit=fabsf(dx)<=candidate.support_radius.x && fabsf(dy)<=candidate.support_radius.y;
            }
            unsigned hits=__ballot_sync(All,hit);
            for (;hits && (!done[0] || !done[1]);hits&=hits-1) {
                const int j=chunk+__ffs(hits)-1;
            const Splat s = splats[j];
            const float dx = s.xy.x-(x+.5f);
#if HALF_MODE > 0
            const AlphaPair pair=alpha_pair(s,dx,s.xy.y-(y+.5f),s.xy.y-(y+1.5f),lx,ly);
            const float raw[2]={pair.raw.x,pair.raw.y};
#endif
#if HALF_MODE == 0
            const float sigma[2] = {sigma_at(s.q,dx,s.xy.y-(y+.5f)),
                                    sigma_at(s.q,dx,s.xy.y-(y+1.5f))};
#endif
#pragma unroll
            for (int p=0; p<2; ++p) {
#if HALF_MODE == 0
                if (done[p] || sigma[p] < 0.f)
                    continue;
                const float alpha = fminf(LITE_RASTER_ALPHA_CAP, s.opacity*__expf(-sigma[p]));
#else
                if (done[p])
                    continue;
                const float alpha=fminf(LITE_RASTER_ALPHA_CAP,raw[p]);
#endif
                if (alpha < 1.f/255.f)
                    continue;
                const float next = trans[p]*(1.f-alpha);
                if (next <= 1e-4f) {
                    done[p] = true;
                    continue;
                }
                const float w = trans[p]*alpha;
                rgb[0][p] += w*s.rgb.x;
                rgb[1][p] += w*s.rgb.y;
                rgb[2][p] += w*s.rgb.z;
                trans[p] = next;
                last[p] = base+j;
                if (FLAGS & ReturnHit)
                    static_cast<bool *>(a.cache[Hit])[s.id] = true;
            }
            }
            const int j=chunk+31;
            const int phase = Strips == 1 ? j : base+j-begin;
            if (j<length && (phase & (BucketSize-1)) == BucketSize-1 && base+j+1 < end) {
                const int slot = base_slot + (base+j-begin)/BucketSize;
#pragma unroll
                for (int p=0;p<2;++p)
                    if (!done[p]) {
#if HALF_CACHE == 2
                        write_state(data,slot,(pair_row*2+p)*TileWidth+threadIdx.x,trans[p],
                                    (rgb[0][p]-previous[0][p]),(rgb[1][p]-previous[1][p]),
                                    (rgb[2][p]-previous[2][p]));
#pragma unroll
                        for (int c=0;c<3;++c) previous[c][p]=rgb[c][p];
                        ++written[p];
#else
                        write_state(data,slot,(pair_row*2+p)*TileWidth+threadIdx.x,
                                    trans[p],rgb[0][p],rgb[1][p],rgb[2][p]);
#endif
                    }
            }
        }
    }
    const float *bg = static_cast<const float *>(a.in[Background]);
#if HALF_CACHE == 2
    // Compact suffix of globally weighted colors. The subtraction is FP32
    // before half conversion, so small contributions are retained.
#pragma unroll
    for (int p=0;p<2;++p) {
        const int local=(pair_row*2+p)*TileWidth+threadIdx.x;
        float remaining[3];
#pragma unroll
        for (int c=0;c<3;++c)
            remaining[c]=fmaf(trans[p],bg[c],rgb[c][p]-previous[c][p]);
        for (int j=written[p]-1;j>=0;--j) {
            const int slot=base_slot+j;
            const float4 checkpoint=read_state(data,slot,local);
            write_state(data,slot,local,checkpoint.x,remaining[0],remaining[1],remaining[2]);
            remaining[0]+=checkpoint.y;
            remaining[1]+=checkpoint.z;
            remaining[2]+=checkpoint.w;
        }
    }
#endif
#pragma unroll
    for (int p=0;p<2;++p)
        if (inside[p]) {
            const int pixel=(y+p)*a.width+x;
#pragma unroll
            for (int c=0;c<3;++c)
                static_cast<float *>(a.out[RGB])[c*area+pixel] = rgb[c][p]+trans[p]*bg[c];
            static_cast<int *>(a.cache[Last])[pixel]=last[p];
            static_cast<float *>(a.cache[Trans])[pixel]=trans[p];
            if constexpr (FLAGS & ReturnAlpha)
                static_cast<float *>(a.out[Alpha])[pixel]=1.f-trans[p];
        }
    if constexpr (Strips == 1) {
        // The ranges cover the entire overallocated task table without a memset
        // or another device-to-host count. Empty/early-terminated buckets are -1.
        int mx=max(last[0],last[1]);
#if PACK_HALF2_CONIC && __CUDA_ARCH__ >= 800
        mx=__reduce_max_sync(All,mx);
#else
#pragma unroll
        for (int shift=16;shift;shift>>=1)
            mx=max(mx,__shfl_down_sync(All,mx,shift));
#endif
        if ((tid&31)==0)
            last_warp[tid>>5]=mx;
        __syncthreads();
        if constexpr (Threads == 128) {
            mx=max(max(last_warp[0],last_warp[1]),max(last_warp[2],last_warp[3]));
        } else {
            mx=last_warp[0];
#pragma unroll
            for (int warp=1;warp<Threads/32;++warp)
                mx=max(mx,last_warp[warp]);
        }
        const int first=tile+begin/BucketSize, stop=tile+1+end/BucketSize;
        for (int i=first+tid;i<stop;i+=Threads)
            data.tasks[i] = int64_t(begin)+int64_t(i-first)*BucketSize <= mx ? tile : -1;
    } else {
        int mx = max(last[0], last[1]);
#if __CUDA_ARCH__ >= 800
        mx = __reduce_max_sync(All, mx);
#else
        #pragma unroll
        for (int shift = 16; shift; shift >>= 1)
            mx = max(mx, __shfl_down_sync(All, mx, shift));
#endif
        if (tid == 0)
            data.tasks[a.count / BucketSize + tiles + tile * Strips + strip] = mx;
    }
}

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int s=16;s;s>>=1)
        value += __shfl_down_sync(All,value,s);
    return value;
}

// Reduce all screen-space gradient fields together, keeping one field sum in
// each designated output lane. Odd fields share the otherwise unused lanes.
template<int N,int Delta> __device__ __forceinline__ float reduce_fields(const float (&values)[N],int lane) {
    if constexpr (Delta==1) {
        static_assert(N==1);
        return values[0]+__shfl_xor_sync(All,values[0],1);
    } else {
        constexpr int Half=N/2,Next=(N+1)/2;
        float merged[Next];
        const bool upper=(lane&Delta)!=0;
        #pragma unroll
        for (int j=0;j<Half;++j) {
            const float own=upper?values[j+Half]:values[j];
            const float other=upper?values[j]:values[j+Half];
            merged[j]=own+__shfl_xor_sync(All,other,Delta);
        }
        if constexpr (N&1)
            merged[Next-1]=values[N-1]+__shfl_xor_sync(All,values[N-1],Delta);
        return reduce_fields<Next,Delta/2>(merged,lane);
    }
}

constexpr bool CollectMoments = FLAGS & (1 << 13);
constexpr bool Candidate = FLAGS & (1 << 14);
constexpr bool MaxT = FLAGS & MaxTransmittance, Weight = FLAGS & BlendWeight;

struct Grad {
    float d=0, dx=0, dy=0, xx=0, xy=0, yy=0, r=0, g=0, b=0, ax=0, ay=0;
    float stats[6]={}, max_t=0.f, weight=0.f;

    template<bool Abs>
    __device__ __forceinline__ void add(Splat s,float gx,float gy,float dz,float t,float w,float3 upstream) {
        r+=w*upstream.x; g+=w*upstream.y; b+=w*upstream.z;
        d+=dz; dx+=dz*gx; dy+=dz*gy;
        xx+=(dz*gx)*gx; xy+=(dz*gx)*gy; yy+=(dz*gy)*gy;
        if constexpr (Abs || CollectMoments) {
            const float ds=USE_LOG_GRAD?-dz:-s.opacity*dz;
            const float x=ds*(s.q.x*gx+s.q.y*gy), y=ds*(s.q.y*gx+s.q.z*gy);
            if constexpr (Abs) {
                ax+=fabsf(x);
                ay+=fabsf(y);
            }
            if constexpr (CollectMoments) {
                stats[0]+=x; stats[1]+=y; stats[2]+=x*x; stats[3]+=x*y;
                stats[4]+=y*y; stats[5]+=1.f;
            }
        }
        if constexpr (MaxT) max_t=fmaxf(max_t,t);
        if constexpr (Weight) weight+=w;
    }

    template<bool Abs>
    __device__ __forceinline__ void flush(const Args &a,Splat s,int lane) {
        if constexpr (Candidate) {
            if (a.absgrad_candidates[s.id]) {
                const float x=warp_sum(ax), y=warp_sum(ay);
                if (lane==0) {
                    atomicAdd(static_cast<float*>(a.absgrad)+2*s.id,x);
                    atomicAdd(static_cast<float*>(a.absgrad)+2*s.id+1,y);
                }
            }
            return;
        }
        if constexpr (CollectMoments) {
            #pragma unroll
            for (int i=0;i<6;++i) {
                const float sum=warp_sum(stats[i]);
                if (lane==0) atomicAdd(static_cast<float*>(a.moments)+6*s.id+i,sum);
            }
        }
        if constexpr (Weight) {
            const float sum=warp_sum(weight);
            if (lane==0 && sum>0.f) atomicAdd(a.blend_weight+s.id,sum);
        }
        if constexpr (MaxT) {
            #pragma unroll
            for (int i=16;i;i>>=1) max_t=fmaxf(max_t,__shfl_down_sync(All,max_t,i));
            if (lane==0 && max_t>0.f) atomicMax(reinterpret_cast<unsigned*>(a.max_transmittance+s.id),__float_as_uint(fminf(max_t,1.f)));
        }
        float value;
        int field=-1;
        if constexpr (Abs) {
            const float values[11]={dx,dy,xx,xy,yy,d,r,g,b,ax,ay};
            value=reduce_fields<11,16>(values,lane);
            if ((lane&3)==0) {
                const int q=lane>>2;
                field=q+(q>>2)+((q>>1)&1);
            } else if (lane==2) field=2;
            else if (lane==10) field=10;
            else if (lane==18) field=7;
        } else {
            const float values[9]={dx,dy,xx,xy,yy,d,r,g,b};
            value=reduce_fields<9,16>(values,lane);
            if ((lane&3)==0) field=lane>>2;
            else if (lane==2) field=8;
        }
        const float other=__shfl_xor_sync(All,value,4);
        const float sign=USE_LOG_GRAD?-1.f:-s.opacity;
        float* dst=nullptr;
        if (field==0 || field==1) {
            dst=static_cast<float*>(a.din[XY])+2*s.id+field;
            value=sign*(field==0?s.q.x*value+s.q.y*other:s.q.y*other+s.q.z*value);
        } else if (field>=2 && field<5) {
            dst=static_cast<float*>(a.din[Conic])+3*s.id+field-2;
            value*=field==3?sign:.5f*sign;
        } else if (field==5) {
            dst=static_cast<float*>(a.din[Opacity])+s.id;
            if constexpr (USE_LOG_GRAD) value=s.opacity>0.f?value/s.opacity:0.f;
        } else if (field>=6 && field<9) {
            dst=static_cast<float*>(a.din[Color])+3*s.id+field-6;
        } else if constexpr (Abs) {
            if (field>=9) dst=static_cast<float*>(a.absgrad)+2*s.id+field-9;
        }
        if (dst && value!=0.f) atomicAdd(dst,value);
    }
};

struct Pixel {
    float t,suffix;
    float3 g;
    int last;
};


__device__ __forceinline__ float2 bounds(Splat s) {
    // Conservatively inflate the support of a well-conditioned FP32 ellipse.
    // Ill-conditioned or exceptional inputs use the full tile instead.
    const float qprod=s.q.x*s.q.z, det=fmaf(s.q.x,s.q.z,-s.q.y*s.q.y);
    if (!(s.q.x>0.f && s.q.z>0.f && det>1e-3f*qprod && s.opacity>0.f))
        return make_float2(CUDART_INF_F,CUDART_INF_F);
    float bound=2.f*fmaxf(0.f,__logf(s.opacity*255.f))+(HALF_MODE>0?.06f:1e-3f);
#if HALF_MODE == 5
    if (isfinite(s.power.w))
        bound=EDGE_GUARD?fmaxf(bound,s.support):s.support;
#endif
    const float rx=sqrtf(bound*s.q.z/det),ry=sqrtf(bound*s.q.x/det);
    if (isnan(rx) || isnan(ry))
        return make_float2(CUDART_INF_F,CUDART_INF_F);
    return make_float2(rx*(HALF_MODE>0?1.02f:1.01f)+.05f,ry*(HALF_MODE>0?1.02f:1.01f)+.05f);
}

__device__ __forceinline__ Splat unpack_splat(BucketArgs data,int id,float xref,float yref) {
#if PACK_HALF2_CONIC
    const auto p=static_cast<const PackedHalf2Splat*>(data.packed)[id];
    Splat s{p.xy,p.q,p.rgb,p.opacity,id,{}};
    s=prepare_splat(s,xref,yref,make_float3(p.slope,p.cross_root.x,p.cross_root.y));
#else
    const PackedSplat p=static_cast<const PackedSplat*>(data.packed)[id];
    Splat s{p.xy,p.q,p.rgb,p.opacity,p.id,p.support_radius};
    if constexpr (HALF_MODE>0) s=prepare_splat(s,xref,yref,half2_conic(p.q));
#endif
    if constexpr (HALF_MODE>0) s.support_radius=bounds(s);
    return s;
}
__global__ void pack_splats(BucketArgs data) {
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    if (id>=data.rows) return;
    const Args& a=data.raster;
#if PACK_HALF2_CONIC
    static_cast<PackedHalf2Splat*>(data.packed)[id]=
        make_packed_half2_splat(static_cast<const float2*>(a.in[XY]),static_cast<const float3*>(a.in[Conic]),
                               static_cast<const float3*>(a.in[Color]),static_cast<const float*>(a.in[Opacity]),id);
#else
    const auto s=make_packed_splat(static_cast<const float2*>(a.in[XY]),static_cast<const float3*>(a.in[Conic]),
                                   static_cast<const float3*>(a.in[Color]),static_cast<const float*>(a.in[Opacity]),id);
    static_cast<PackedSplat*>(data.packed)[id]=s;
#endif
}
__device__ __forceinline__ float reciprocal(float v) {
    return FAST_RCP ? __fdividef(1.f,v) : 1.f/v;
}

template<bool Abs> __device__ __forceinline__ void replay_bucket(
    BucketArgs data,int task,int task_count,int tile_w,int tile_h,Splat (*splats)[32],float2 (*radii)[32]) {
    Args a=data.raster;
    const int lane=threadIdx.x,warp=threadIdx.y,region=warp%Group;
    if (task>=task_count)
        return;
    const int tile=data.tasks[task];
    if (tile<0)
        return;
    const int tiles_per_camera=tile_w*tile_h, camera=tile/tiles_per_camera;
    const int local_tile=tile%tiles_per_camera;
    const int x0=(local_tile%tile_w)*TileWidth,y0=(local_tile/tile_w)*TileHeight;
    const int *offsets=static_cast<const int *>(a.in[Offsets]);
    const int tile_begin=offsets[tile],tile_end=tile+1==tiles_per_camera*a.cameras?a.count:offsets[tile+1];
    const int group=task-(tile+tile_begin/BucketSize);
    const int begin=tile_begin+group*BucketSize,end=min(begin+BucketSize,tile_end);
    const int area=a.width*a.height;
    const long long pixel_base=static_cast<long long>(camera)*area;
    const float *image=static_cast<const float *>(a.out[RGB])+3*pixel_base;
    const float *upstream=static_cast<const float *>(a.dout[RGB])+3*pixel_base;
    const float *bg=static_cast<const float *>(a.in[Background])+3*camera;
    const int *last=static_cast<const int *>(a.cache[Last])+pixel_base;
    const float *final_t=static_cast<const float *>(a.cache[Trans])+pixel_base;
    const int x=x0+lane%TileWidth, ystart=y0+region*(TileHeight/Group)+2*(lane/TileWidth);
    const float px=x+.5f;
    const float xref=x0+.5f*TileWidth,yref=y0+.5f*TileHeight;
    constexpr int Pixels=TileArea/(32*Group);
#if HALF_MODE == 5
    const __half2 lx=__float2half2_rn(px-xref);
    __half2 ly[Pixels/2];
#pragma unroll
    for (int p=0;p<Pixels;p+=2) {
        const int y=ystart+PairRows*(p/2);
        ly[p/2]=__floats2half2_rn(y+.5f-yref,y+1.5f-yref);
    }
#else
    const __half2 lx={};
    const __half2 ly[Pixels/2]={};
#endif
    Pixel state[Pixels];
    int mx=-1;
#pragma unroll
    for (int p=0;p<Pixels;++p) {
        const int y=ystart+PairRows*(p/2)+(p&1);
        const int pixel=y*a.width+x;
        Pixel s{};
        s.last=-1;
        if (x<a.width && y<a.height && last[pixel]>=begin) {
            s.last=last[pixel];
            s.g={upstream[pixel],upstream[area+pixel],upstream[2*area+pixel]};
            if (s.last<end) {
                s.t=final_t[pixel];
                s.suffix=s.t*fmaf(s.g.z,bg[2],fmaf(s.g.y,bg[1],s.g.x*bg[0]));
            } else {
                const float4 checkpoint=read_state(data,tile_begin/BucketSize+group,(y-y0)*TileWidth+x-x0);
                s.t=checkpoint.x;
#if HALF_CACHE == 2
                s.suffix=fmaf(s.g.z,checkpoint.w,fmaf(s.g.y,checkpoint.z,s.g.x*checkpoint.y));
#else
                s.suffix=fmaf(s.g.z,image[2*area+pixel]-checkpoint.w,
                              fmaf(s.g.y,image[area+pixel]-checkpoint.z,
                                   s.g.x*(image[pixel]-checkpoint.y)));
#endif
            }
            if constexpr (FLAGS & ReturnAlpha)
                s.suffix -= final_t[pixel] * static_cast<const float *>(a.dout[Alpha])[pixel_base+pixel];
            if constexpr (USE_LOG_GRAD)
                s.suffix/=s.t;
        }
        state[p]=s;
        mx=max(mx,s.last);
    }
#if PACK_HALF2_CONIC && __CUDA_ARCH__ >= 800
    mx=__reduce_max_sync(All,mx);
#else
#pragma unroll
    for (int shift=16;shift;shift>>=1)
        mx=max(mx,__shfl_down_sync(All,mx,shift));
    mx=__shfl_sync(All,mx,0);
#endif
    if (mx<begin)
        return;
    const int *ids=static_cast<const int *>(a.in[Ids]);
    for (int start=min(end-1,mx);start>=begin;start-=32) {
        const int length=min(32,start-begin+1);
        bool region_hit=lane<length;
        if (lane<length) {
            const Splat s=unpack_splat(data,ids[start-lane],xref,yref);
            splats[warp][lane]=s;
            if constexpr (USE_BOUNDS) {
                const float2 radius=s.support_radius;
                if constexpr (!PACK_HALF2_CONIC) radii[warp][lane]=radius;
                if constexpr (REGION_MASK) {
                    const float ylo=y0+region*(TileHeight/Group)+.5f;
                    const float dx=s.xy.x-fminf(fmaxf(s.xy.x,x0+.5f),x0+TileWidth-.5f);
                    const float dy=s.xy.y-fminf(fmaxf(s.xy.y,ylo),ylo+TileHeight/Group-1.f);
                    region_hit=fabsf(dx)<=radius.x && fabsf(dy)<=radius.y;
                }
            }
        }
        const unsigned hits=REGION_MASK?__ballot_sync(All,region_hit):
            (length==32?All:((1u<<length)-1));
        __syncwarp();
        unsigned pending=hits;
        for (int j=0;j<length;++j) {
            if constexpr (REGION_MASK) {
                if (!pending)
                    break;
                j=__ffs(pending)-1;
                pending&=pending-1;
            }
            const Splat s=splats[warp][j];
            const int idx=start-j;
            const float dx=s.xy.x-px;
            const float2 radius=USE_BOUNDS?(PACK_HALF2_CONIC?s.support_radius:radii[warp][j])
                                           :make_float2(CUDART_INF_F,CUDART_INF_F);
            Grad grad{};
            bool touched=false;
            if (fabsf(dx)<=radius.x) {
#if HALF_MODE > 0
#pragma unroll
                for (int p=0;p<Pixels;p+=2) {
                    const int y=ystart+PairRows*(p/2);
                    const float dy[2]={s.xy.y-(y+.5f),s.xy.y-(y+1.5f)};
                    const bool possible[2]={idx<=state[p].last && fabsf(dy[0])<=radius.y,
                                            idx<=state[p+1].last && fabsf(dy[1])<=radius.y};
                    if (!possible[0] && !possible[1])
                        continue;
                    const AlphaPair pair=alpha_pair(s,dx,dy[0],dy[1],lx,ly[p/2]);
                    const float raw[2]={pair.raw.x,pair.raw.y};
                    const float alpha[2]={fminf(LITE_RASTER_ALPHA_CAP,raw[0]),fminf(LITE_RASTER_ALPHA_CAP,raw[1])};
                    const bool valid[2]={possible[0] && alpha[0]>=1.f/255.f,possible[1] && alpha[1]>=1.f/255.f};
                    if (!valid[0] && !valid[1])
                        continue;
                    float3 color=s.rgb;
#pragma unroll
                    for (int q=0;q<2;++q) {
                        if (!valid[q])
                            continue;
                        Pixel &pix=state[p+q];
                        const float ra=reciprocal(1.f-alpha[q]),t=pix.t*ra,w=t*alpha[q];
                        const float dot=fmaf(pix.g.z,color.z,fmaf(pix.g.y,color.y,pix.g.x*color.x));
                        const float delta=dot-pix.suffix;
                        const float d=raw[q]<=LITE_RASTER_ALPHA_CAP?w*delta:0.f;
                        pix.suffix=fmaf(alpha[q],delta,pix.suffix);
                        pix.t=t;
                        grad.add<Abs>(s,dx,dy[q],d,t,w,pix.g);
                        touched=true;
                    }
                }
#else
#pragma unroll
                for (int p=0;p<Pixels;++p) {
                    Pixel &pix=state[p];
                    const int y=ystart+PairRows*(p/2)+(p&1);
                    const float dy=s.xy.y-(y+.5f);
                    if (idx>pix.last || fabsf(dy)>radius.y)
                        continue;
                    const float sigma=sigma_at(s.q,dx,dy);
                    const float fall=__expf(-sigma),raw=s.opacity*fall,alpha=fminf(LITE_RASTER_ALPHA_CAP,raw);
                    if (sigma<0.f || alpha<1.f/255.f)
                        continue;
                    const float ra=reciprocal(1.f-alpha),t=pix.t*ra,w=t*alpha;
                    const float dot=fmaf(pix.g.z,s.rgb.z,fmaf(pix.g.y,s.rgb.y,pix.g.x*s.rgb.x));
                    float d;
                    if constexpr (USE_LOG_GRAD) {
                        const float delta=dot-pix.suffix;
                        d=raw<=LITE_RASTER_ALPHA_CAP?w*delta:0.f;
                        pix.suffix=fmaf(alpha,delta,pix.suffix);
                    } else {
                        d=raw<=LITE_RASTER_ALPHA_CAP?fall*(t*dot-pix.suffix*ra):0.f;
                        pix.suffix=fmaf(w,dot,pix.suffix);
                    }
                    pix.t=t;
                    grad.add<Abs>(s,dx,dy,d,t,w,pix.g);
                    touched=true;
                }
#endif
            }
            if (__any_sync(All,touched))
                grad.flush<Abs>(a,s,lane);
        }
        __syncwarp();
    }
}

template<bool Abs> __global__ void bucket_backward(BucketArgs data,int task_count,int tile_w,int tile_h) {
    __shared__ Splat splats[Warps][32];
    __shared__ float2 radii[Warps][32];
    for (;;) {
        int task=threadIdx.x==0?atomicAdd(data.counter,1):0;
        task=__shfl_sync(All,task,0);
        if (task>=task_count)
            return;
        replay_bucket<Abs>(data,task,task_count,tile_w,tile_h,splats,radii);
    }
}

__global__ void bg_backward(Args a) {
    const int area=a.width*a.height,pixel=blockIdx.x*blockDim.x+threadIdx.x;
    const int camera=blockIdx.z, channel=blockIdx.y;
    const long long base=static_cast<long long>(camera)*area;
    const float g=pixel<area?static_cast<const float *>(a.cache[Trans])[base+pixel]*
                            static_cast<const float *>(a.dout[RGB])[3*base+channel*area+pixel]:0.f;
    const float sum=warp_sum(g);
    if ((threadIdx.x&31)==0)
        atomicAdd(static_cast<float *>(a.din[Background])+3*camera+channel,sum);
}
}  // namespace

extern "C" int bucket_launch(const BucketArgs *data,cudaStream_t stream,bool backward) {
    const Args &a=data->raster;
    const int w=(a.width+TileWidth-1)/TileWidth,h=(a.height+TileHeight-1)/TileHeight;
    if (!backward) {
        if (data->rows) {
            pack_splats<<<(data->rows+255)/256,256,0,stream>>>(*data);
            const auto status=cudaGetLastError();
            if (status!=cudaSuccess) return status;
        }
        if (data->order) {
            order_tiles<<<1,1024,0,stream>>>(static_cast<const int*>(a.in[Offsets]),data->order,a.count,w*h*a.cameras);
            const auto status=cudaGetLastError();
            if (status!=cudaSuccess) return status;
        }
        if constexpr (BucketForwardStrips == 1) {
            bucket_forward<1><<<dim3(w,h,a.cameras),dim3(TileWidth,TileHeight/2),0,stream>>>(*data, w, h);
        } else {
            bucket_forward<BucketForwardStrips><<<w*h*a.cameras*BucketForwardStrips,
                dim3(TileWidth,TileHeight/(2*BucketForwardStrips)),0,stream>>>(*data, w, h);
            const auto status = cudaGetLastError();
            if (status != cudaSuccess) return status;
            return launch_bucket_strip_tasks<BucketSize, false, true>(*data, w, h, stream);
        }
    } else {
        const int tasks=a.count/BucketSize+w*h*a.cameras;
        const auto status=cudaMemsetAsync(data->counter,0,sizeof(int),stream);
        if (status!=cudaSuccess) return status;
        const int blocks=min((tasks-1)/(Warps/Group)+1,512);
        if (a.absgrad)
            bucket_backward<true><<<blocks,dim3(32,Warps),0,stream>>>(*data,tasks,w,h);
        else
            bucket_backward<false><<<blocks,dim3(32,Warps),0,stream>>>(*data,tasks,w,h);
        if (a.din[Background]) {
            const auto status=cudaGetLastError();
            if (status!=cudaSuccess)
                return status;
            bg_backward<<<dim3((a.width*a.height+255)/256,3,a.cameras),256,0,stream>>>(a);
        }
    }
    return cudaGetLastError();
}
