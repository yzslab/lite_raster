// Fused row gathering, vanilla activations, indexed SH and per-view density statistics.
#include "sh_color.cu"
#include "adam.cuh"
#include "bucket_packed.cuh"
#include "px2_common.cuh"
#include <cmath>

namespace {
template<int Width,int Pitch,bool BF16>
__device__ void load_active_coefficients(float *tile,const float *rest,int row,int start,int n,int capacity,unsigned mask) {
    if constexpr (Width==0) return;
    if (!mask) return;
    const int lane=threadIdx.x&31, stride=(capacity-1)*3;
    const int base=__shfl_sync(0xffffffff,row,0);
    const bool consecutive=__all_sync(0xffffffff,start+lane<n && row==base+lane);
    if constexpr (!BF16) {
        if (consecutive && stride==Width) {
            transfer<Width,Pitch,false>(tile,const_cast<float *>(rest)+int64_t(base)*stride,32,mask);
        } else for (int j=lane;j<32*Width;j+=32) {
            const int r=j/Width,c=j%Width;
            const int source=__shfl_sync(0xffffffff,row,r);
            if (mask&(1u<<r)) tile[r*Pitch+c]=rest[int64_t(source)*stride+c];
        }
    } else {
        // The first/last coefficient of odd rows can be unaligned. Interior
        // pairs are loaded together even when selected model IDs are sparse.
        constexpr int groups=(Width+2)/2;
        const auto *values=reinterpret_cast<const __nv_bfloat16*>(rest);
        if (consecutive && stride==Width && Pitch==Width && !(int64_t(base)*stride&1)) {
            const int64_t offset=int64_t(base)*stride;
            #pragma unroll 4
            for (int j=lane;j<16*Width;j+=32) {
                const int k=2*j;
                if (!(mask&((1u<<(k/Width))|(1u<<((k+1)/Width))))) continue;
                const auto pair=*reinterpret_cast<const __nv_bfloat162*>(values+offset+k);
                tile[k]=__bfloat162float(pair.x);
                tile[k+1]=__bfloat162float(pair.y);
            }
        } else for (int j=lane;j<32*groups;j+=32) {
            const int r=j/groups,g=j%groups;
            const int source=__shfl_sync(0xffffffff,row,r);
            if (!(mask&(1u<<r))) continue;
            const int64_t offset=int64_t(source)*stride;
            const int c=2*g-(offset&1);
            if (c>=0 && c+1<Width) {
                const auto pair=*reinterpret_cast<const __nv_bfloat162*>(values+offset+c);
                tile[r*Pitch+c]=__bfloat162float(pair.x);
                tile[r*Pitch+c+1]=__bfloat162float(pair.y);
            } else if (c<Width) {
                const int k=max(0,c);
                tile[r*Pitch+k]=__bfloat162float(values[offset+k]);
            }
        }
    }
    __syncwarp();
}

__global__ void geometry_fwd(const int64_t *ids, int n, const float3 *position, const float3 *scale,
                             const float4 *rot, const float *opacity, float3 *out_pos, float3 *out_scale,
                             float4 *out_rot, float *out_op, float *denom) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int row = ids[i];
    float3 s = scale[row];
    float4 q = rot[row];
    // ATen reduces four contiguous components with shuffle offsets 1, then 2.
    float xy = __fadd_rn(__fmul_rn(q.x, q.x), __fmul_rn(q.y, q.y));
    float zw = __fadd_rn(__fmul_rn(q.z, q.z), __fmul_rn(q.w, q.w));
    float length = sqrtf(__fadd_rn(xy, zw));
    float norm = fmaxf(length, 1.e-12f);
    out_pos[i] = position[row];
    out_scale[i] = make_float3(expf(s.x), expf(s.y), expf(s.z));
    out_rot[i] = make_float4(q.x / norm, q.y / norm, q.z / norm, q.w / norm);
    out_op[i] = 1.f / (1.f + expf(-opacity[row]));
    denom[i] = length;
}

__global__ void geometry_bwd(int n, const float3 *scale, const float4 *rot, const float *opacity,
                             const float *length, const float3 *ds, const float4 *dr, const float *dop,
                             float3 *gs, float4 *gr, float *go) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    if (ds) {
        float3 s = scale[i], d = ds[i];
        gs[i] = make_float3(s.x * d.x, s.y * d.y, s.z * d.z);
    }
    if (dr) {
        float4 q = rot[i], d = dr[i];
        float norm = fmaxf(length[i], 1.e-12f);
        float dot = length[i] >= 1.e-12f ? q.x * d.x + q.y * d.y + q.z * d.z + q.w * d.w : 0.f;
        gr[i] = make_float4((d.x - q.x * dot) / norm, (d.y - q.y * dot) / norm, (d.z - q.z * dot) / norm,
                            (d.w - q.w * dot) / norm);
    }
    if (dop)
        go[i] = dop[i] * (1.f - opacity[i]) * opacity[i];
}

// Load only the active bands of projected rows; no full compact SH copy.
struct Packing {
    const float2 *xy;
    const float3 *conic;
    const float *opacity;
    void *out;
    const int *radii;
};

template <int Degree, bool BF16 = false, int Pack = 0>
__global__ void indexed_sh(Buffers a, const int64_t *ids, int n, int capacity, Packing packing) {
    constexpr int width = ((Degree + 1) * (Degree + 1) - 1) * 3;
    constexpr int pitch = width | 1;
    __shared__ __align__(16) float storage[4][32 * pitch];
    int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x % 32;
    int first = i - lane;
    if (first >= n)
        return;
    int row = i < n ? ids[i] : 0;
    const int projected=blockIdx.y*n+i;
    bool vis = false;
    if (i<n) {
        if constexpr (Pack) {
            vis=packing.radii[projected]>0;
            const_cast<bool*>(a.visible)[projected]=vis;
        } else vis=a.visible[projected];
    }
    unsigned mask = __ballot_sync(0xffffffff, vis);
    float *tile = storage[threadIdx.x / 32];
    if constexpr (width) load_active_coefficients<width,pitch,BF16>(tile,a.rest,row,first,n,capacity,mask);
    if (i < n) {
        const int j=blockIdx.y*n+i;
        float rgb[3];
        evaluate<Degree, false, false, Pack==3>(a,j,capacity,a.dc+int64_t(row)*3,tile+lane*pitch,rgb);
        if constexpr (Pack==3) {
            if (vis) {
                const float3 conic=packing.conic[j];
                const float op=packing.opacity[j];
                const float log_op=op>=lite_raster::px2::kMinAlpha ? __log2f(op) : -16.f;
                static_cast<lite_raster::px2::Px2Splat*>(packing.out)[j]={
                    packing.xy[j],conic.x,conic.y,conic.z,j,
                    __floats2half2_rn(rgb[0],rgb[1]),__floats2half2_rn(rgb[2],log_op)};
            }
        } else if constexpr (Pack==2) {
            if (vis) static_cast<PackedHalf2Splat*>(packing.out)[j]=
                make_packed_half2_splat(packing.xy,packing.conic,reinterpret_cast<const float3*>(a.rgb),packing.opacity,j);
        } else if constexpr (Pack) {
            if (vis) static_cast<PackedSplat*>(packing.out)[j]=
                make_packed_splat(packing.xy,packing.conic,reinterpret_cast<const float3*>(a.rgb),packing.opacity,j);
        }
    }
}

__global__ void update_stats(const int64_t *ids, int n, const int *tiles, const int *radii, const float2 *grad,
                             const float *scale, float *maxrad, float *acc, float *den, int cameras) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    int row = ids ? ids[i] : i;
    for (int camera = 0; camera < cameras; ++camera) {
        int j = camera*n + i;
        if (tiles[j] <= 0) continue;
        float dx = grad[j].x * (scale ? scale[2*camera] : 1.f);
        float dy = grad[j].y * (scale ? scale[2*camera+1] : 1.f);
        maxrad[row] = fmaxf(maxrad[row], float(radii[j]));
        acc[row] += sqrtf(dx * dx + dy * dy);
        den[row] += 1.f;
    }
}
} // namespace
extern "C" int geometry(void **p, int n, bool back, cudaStream_t st) {
    if (!n)
        return 0;
    if (!back)
        geometry_fwd<<<(n + 127) / 128, 128, 0, st>>>(
            (int64_t *)p[0], n, (float3 *)p[1], (float3 *)p[2], (float4 *)p[3], (float *)p[4], (float3 *)p[5],
            (float3 *)p[6], (float4 *)p[7], (float *)p[8], (float *)p[9]);
    else
        geometry_bwd<<<(n + 127) / 128, 128, 0, st>>>(
            n, (float3 *)p[0], (float4 *)p[1], (float *)p[2], (float *)p[3], (float3 *)p[4], (float4 *)p[5],
            (float *)p[6], (float3 *)p[7], (float4 *)p[8], (float *)p[9]);
    return cudaGetLastError();
}
template<bool BF16, int Pack = 0> int launch_colors(void **p, int n, int degree, int capacity, int cameras, cudaStream_t st) {
    if (!n)
        return 0;
    Buffers a{(const float3 *)p[0], (float *)p[1], (float *)p[2],
              (const bool *)p[3],   (float *)p[4], (uint8_t *)p[5]};
    Packing packing{};
    if constexpr (Pack) packing={static_cast<const float2*>(p[7]),static_cast<const float3*>(p[8]),
                                  static_cast<const float*>(p[9]),p[10],
                                  static_cast<const int*>(p[11])};
#define SH(D)                                                                                                  \
    case D:                                                                                                    \
        indexed_sh<D,BF16,Pack><<<dim3((n + 127) / 128, cameras), 128, 0, st>>>(a, (int64_t *)p[6], n, capacity, packing);                       \
        break
    switch (degree) {
        SH(0);
        SH(1);
        SH(2);
        SH(3);
        SH(4);
    default:
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
extern "C" int colors(void **p, int n, int degree, int capacity, int cameras, cudaStream_t st) {
    return launch_colors<false>(p,n,degree,capacity,cameras,st);
}
extern "C" int colors_bf16(void **p, int n, int degree, int capacity, int cameras, cudaStream_t st) {
    return launch_colors<true>(p,n,degree,capacity,cameras,st);
}
extern "C" int colors_pack(void **p,int n,int degree,int capacity,int cameras,cudaStream_t st,bool bf16) {
    if (bf16) return launch_colors<true,1>(p,n,degree,capacity,cameras,st);
    return launch_colors<false,1>(p,n,degree,capacity,cameras,st);
}
extern "C" int colors_pack_half2(void **p,int n,int degree,int capacity,int cameras,cudaStream_t st,bool bf16) {
    if (bf16) return launch_colors<true,2>(p,n,degree,capacity,cameras,st);
    return launch_colors<false,2>(p,n,degree,capacity,cameras,st);
}
extern "C" int colors_pack_px2(void **p,int n,int degree,int capacity,int cameras,cudaStream_t st,bool bf16) {
    if (bf16) return launch_colors<true,3>(p,n,degree,capacity,cameras,st);
    return launch_colors<false,3>(p,n,degree,capacity,cameras,st);
}
extern "C" int stats(void **p, int n, int cameras, cudaStream_t st) {
    if (n)
        update_stats<<<(n + 127) / 128, 128, 0, st>>>((int64_t *)p[0], n, (int *)p[1], (int *)p[2],
                                                      (float2 *)p[3], (float *)p[4], (float *)p[5],
                                                      (float *)p[6], (float *)p[7], cameras);
    return cudaGetLastError();
}

namespace {
#include "sh_direction.cuh"
// Four aligned BF16 coefficients of a contiguous SH3 warp. Groups may
// cross one row boundary; the mask preserves the inactive row's state.
struct __align__(8) BFloat4 { __nv_bfloat162 lo, hi; };

__device__ inline void update_four_bf16(lite_raster::AdamGroup a,int64_t dst,float4 gradient,unsigned mask) {
    auto *param=reinterpret_cast<BFloat4*>(a.param)+dst/4;
    auto *first=reinterpret_cast<BFloat4*>(a.first)+dst/4;
    auto *second=reinterpret_cast<BFloat4*>(a.second)+dst/4;
    const BFloat4 p=*param,m=*first,v=*second;
    __nv_bfloat16 pp[4]={p.lo.x,p.lo.y,p.hi.x,p.hi.y};
    __nv_bfloat16 mm[4]={m.lo.x,m.lo.y,m.hi.x,m.hi.y};
    __nv_bfloat16 vv[4]={v.lo.x,v.lo.y,v.hi.x,v.hi.y};
    const float gg[4]={gradient.x,gradient.y,gradient.z,gradient.w};
    #pragma unroll
    for (int k=0;k<4;++k) if (mask&(1u<<k)) {
        const float g=gg[k],m=a.beta1*__bfloat162float(mm[k])+(1.f-a.beta1)*g;
        const float v=a.beta2*__bfloat162float(vv[k])+(1.f-a.beta2)*g*g;
        const unsigned index=static_cast<unsigned>(dst+k),random=mix32(index^a.seed);
        mm[k]=stochastic(m,random);
        vv[k]=stochastic(v,random>>16);
        pp[k]=stochastic(__bfloat162float(pp[k])+__fdiv_rn(-a.lr*m,__fsqrt_rn(v)+a.eps),
                         mix32(index^a.seed^0xd1b54a35u));
    }
    *param={__halves2bfloat162(pp[0],pp[1]),__halves2bfloat162(pp[2],pp[3])};
    *first={__halves2bfloat162(mm[0],mm[1]),__halves2bfloat162(mm[2],mm[3])};
    *second={__halves2bfloat162(vv[0],vv[1]),__halves2bfloat162(vv[2],vv[3])};
}

__device__ inline void update_four_row_adam(lite_raster::AdamGroup a,int64_t dst,float4 gradient,unsigned mask,
                                            const float *row_rate,int k) {
    auto *param=reinterpret_cast<BFloat4*>(a.param)+dst/4;
    auto *first=reinterpret_cast<BFloat4*>(a.first)+dst/4;
    const BFloat4 p=*param,m=*first;
    __nv_bfloat16 pp[4]={p.lo.x,p.lo.y,p.hi.x,p.hi.y};
    __nv_bfloat16 mm[4]={m.lo.x,m.lo.y,m.hi.x,m.hi.y};
    const float gg[4]={gradient.x,gradient.y,gradient.z,gradient.w};
    #pragma unroll
    for (int j=0;j<4;++j) if (mask&(1u<<j)) {
        const unsigned index=static_cast<unsigned>(dst+j);
        const float value=lite_raster::row_adam_first(a.beta1,__bfloat162float(mm[j]),gg[j]);
        const int coefficient=k+j;
        const bool second_of_pair=(index&1u) && coefficient%45!=0;
        mm[j]=stochastic(value,mix32(index^a.seed));
        pp[j]=stochastic(lite_raster::row_adam_parameter(row_rate[coefficient/45],value,
                                                       __bfloat162float(pp[j]),second_of_pair),
                         mix32(index^a.seed^0xd1b54a35u));
    }
    *param={__halves2bfloat162(pp[0],pp[1]),__halves2bfloat162(pp[2],pp[3])};
    *first={__halves2bfloat162(mm[0],mm[1]),__halves2bfloat162(mm[2],mm[3])};
}


__device__ inline void update_four_rms(lite_raster::AdamGroup a,int64_t dst,float4 gradient,unsigned mask,
                                       const float *row_rate,int k) {
    auto *param=reinterpret_cast<BFloat4*>(a.param)+dst/4;
    const BFloat4 p=*param;
    __nv_bfloat16 pp[4]={p.lo.x,p.lo.y,p.hi.x,p.hi.y};
    const float gg[4]={gradient.x,gradient.y,gradient.z,gradient.w};
    #pragma unroll
    for (int j=0;j<4;++j) if (mask&(1u<<j)) {
        const unsigned index=static_cast<unsigned>(dst+j);
        pp[j]=stochastic(__bfloat162float(pp[j])-row_rate[(k+j)/45]*gg[j],
                         mix32(index^a.seed^0xd1b54a35u));
    }
    *param={__halves2bfloat162(pp[0],pp[1]),__halves2bfloat162(pp[2],pp[3])};
}

struct ColorGroups { lite_raster::AdamGroup dc, rest; };

template<int Degree, bool Direction, bool BF16, int Format=-1>
__global__ void color_backward_step(Buffers a, const int64_t *ids, ColorGroups groups, int n, int capacity,
                                     int cameras, float3 *direction, bool selective) {
    constexpr int bands = (Degree + 1) * (Degree + 1);
    constexpr int active_width = (bands - 1) * 3, pitch = active_width | 1;
    __shared__ __align__(16) float tile[4][32][pitch];
    __shared__ float row_rate[4][32];
    __shared__ bool selected[4][32];
    int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32, start = i - lane;
    if (start >= n) return;
    int row = i < n ? ids[i] : 0;
    bool active = i < n;
    if (selective && active) {
        active = false;
        for (int camera=0;camera<cameras;++camera) {
            const int j=camera*n+i;
            const uint8_t mask=a.gate[j];
            const float *g=a.rgb+3*int64_t(j);
            active |= ((mask&1)&&g[0]!=0.f) || ((mask&2)&&g[1]!=0.f) || ((mask&4)&&g[2]!=0.f);
        }
    }
    const unsigned active_mask=__ballot_sync(0xffffffff,active);
    if (!active_mask) {
        if constexpr (Direction) if (i<n)
            for (int camera=0;camera<cameras;++camera) direction[camera*n+i]=float3{};
        return;
    }
    selected[warp_id][lane]=active;
    if constexpr (Direction && Degree>0) {
        load_active_coefficients<active_width,pitch,BF16>(&tile[warp_id][0][0],groups.rest.param,row,start,n,capacity,active_mask);
    }
    if constexpr (Direction) if (i<n) {
        for (int camera=0;camera<cameras;++camera) {
            const int j=camera*n+i;
            float3 g{};
            if (active) {
                const float *u=a.rgb+3*int64_t(j);
                const uint8_t mask=a.gate[j];
                g={mask&1?u[0]:0.f,mask&2?u[1]:0.f,mask&4?u[2]:0.f};
            }
            direction[j]=(g.x!=0.f || g.y!=0.f || g.z!=0.f) ? direction_grad<Degree>(a.dirs[j],g,tile[warp_id][lane]) : float3{};
        }
    }
    if (active) {
        float dc[3];
        evaluate_views<Degree, true>(a, i, n, cameras, bands, dc, tile[warp_id][lane]);
        for (int c = 0; c < 3; ++c) adam_update(groups.dc, int64_t(row)*3+c, dc[c]);
        if (groups.rest.moment_format>=2 && capacity>1) {
            float norm=0.f;
            for (int j=0;j<active_width;++j) norm+=tile[warp_id][lane][j]*tile[warp_id][lane][j];
            const float v=groups.rest.beta2*groups.rest.second[row]+(1.f-groups.rest.beta2)*(norm/(active_width?active_width:1));
            groups.rest.second[row]=v;
            row_rate[warp_id][lane]=__fdiv_rn(groups.rest.lr,__fsqrt_rn(v)+groups.rest.eps);
        } else row_rate[warp_id][lane]=0.f;
    }
    __syncwarp();
    // All lanes participate in the shuffle, including the last partial warp.
    int width = (capacity - 1) * 3;
    if constexpr (BF16) {
        if constexpr (Degree==3 && Format>=0) {
            const int base=__shfl_sync(0xffffffff,row,0);
            const bool consecutive=__all_sync(0xffffffff,start+lane<n && row==base+lane);
            if constexpr (Format==1 || Format==2 || Format==3) if (consecutive && capacity==16 && !(base&3)) {
                const int64_t offset=int64_t(base)*45;
                const auto *flat=reinterpret_cast<const float4*>(&tile[warp_id][0][0]);
                #pragma unroll 4
                for (int j=lane;j<32*45/4;j+=32) {
                    const int k=4*j,first=k/45,last=(k+3)/45;
                    unsigned mask=(active_mask&(1u<<first))?15u:0u;
                    if (first!=last) {
                        const unsigned low=(1u<<(45-k%45))-1;
                        mask=(mask&low)|((active_mask&(1u<<last))?(15u^low):0u);
                    }
                    if (mask) {
                        if constexpr (Format==1) update_four_bf16(groups.rest,offset+k,flat[j],mask);
                        else if constexpr (Format==2) update_four_row_adam(groups.rest,offset+k,flat[j],mask,row_rate[warp_id],k);
                        else update_four_rms(groups.rest,offset+k,flat[j],mask,row_rate[warp_id],k);
                    }
                }
                return;
            }
            if (consecutive && capacity==16 && !(base&1)) {
                constexpr int width=45;
                const int64_t offset=int64_t(base)*width;
                #pragma unroll 4
                for (int j=lane;j<16*width;j+=32) {
                    const int k=2*j,r0=k/width,r1=(k+1)/width,c=k%width;
                    if (r0==r1) {
                        if (active_mask&(1u<<r0))
                            lite_raster::adam_update_pair<Format>(groups.rest,offset+k,
                                {tile[warp_id][r0][c],tile[warp_id][r0][c+1]},row_rate[warp_id][r0]);
                    } else {
                        if (active_mask&(1u<<r0))
                            lite_raster::adam_update_format<Format,true>(groups.rest,offset+k,tile[warp_id][r0][c],row_rate[warp_id][r0]);
                        if (active_mask&(1u<<r1))
                            lite_raster::adam_update_format<Format,true>(groups.rest,offset+k+1,tile[warp_id][r1][0],row_rate[warp_id][r1]);
                    }
                }
                return;
            }
        }
        const int groups_per_row=(width+2)/2;
        for (int j=lane;j<32*groups_per_row;j+=32) {
            const int r=j/groups_per_row,g=j%groups_per_row;
            const int dst=__shfl_sync(0xffffffff,row,r);
            if (!selected[warp_id][r]) continue;
            const int64_t offset=int64_t(dst)*width;
            const int c=2*g-(offset&1);
            if (c>=0 && c+1<width) {
                const float2 grad={c<active_width?tile[warp_id][r][c]:0.f,
                                   c+1<active_width?tile[warp_id][r][c+1]:0.f};
                if constexpr (Format>=0)
                    lite_raster::adam_update_pair<Format>(groups.rest,offset+c,grad,row_rate[warp_id][r]);
                else lite_raster::adam_update_selected_pair(groups.rest,offset+c,grad,row_rate[warp_id][r]);
            } else if (c<width) {
                const int k=max(0,c);
                const float grad=k<active_width?tile[warp_id][r][k]:0.f;
                if constexpr (Format>=0)
                    lite_raster::adam_update_format<Format,true>(groups.rest,offset+k,grad,row_rate[warp_id][r]);
                else lite_raster::adam_update_selected<true>(groups.rest,offset+k,grad,row_rate[warp_id][r]);
            }
        }
    } else for (int j = lane; j < 32*width; j += 32) {
        int r = j / width, c = j % width;
        int dst = __shfl_sync(0xffffffff, row, r);
        if (selected[warp_id][r]) {
            float grad = c < active_width ? tile[warp_id][r][c] : 0.f;
            lite_raster::adam_update_selected<BF16>(groups.rest, int64_t(dst)*width+c, grad,row_rate[warp_id][r]);
        }
    }
}
} // namespace

template<bool Direction,bool BF16>
int launch_colors_adam(void **p, const lite_raster::AdamGroup *groups, int n, int degree,
                       int capacity, int cameras, cudaStream_t stream, bool selective) {
    if (!n) return cudaSuccess;
    Buffers a{(const float3 *)p[1], nullptr, nullptr, nullptr, (float *)p[3], (uint8_t *)p[2]};
    ColorGroups sh{groups[0], groups[1]};
    float3 *direction = Direction ? static_cast<float3 *>(p[4]) : nullptr;
    if constexpr (BF16) if (degree==3 && capacity==16) {
        // A contiguous tensor may still start at a nonzero storage offset.
        const uintptr_t addresses = reinterpret_cast<uintptr_t>(sh.rest.param) |
            reinterpret_cast<uintptr_t>(sh.rest.first) | reinterpret_cast<uintptr_t>(sh.rest.second);
        if (sh.rest.moment_format==1 && addresses%alignof(BFloat4)==0) {
            color_backward_step<3,Direction,true,1><<<(n+127)/128,128,0,stream>>>(a,(int64_t *)p[0],sh,n,capacity,cameras,direction,selective);
            return cudaGetLastError();
        }
        if (sh.rest.moment_format==2 && cameras==1 && addresses%alignof(BFloat4)==0) {
            color_backward_step<3,Direction,true,2><<<(n+127)/128,128,0,stream>>>(a,(int64_t *)p[0],sh,n,capacity,cameras,direction,selective);
            return cudaGetLastError();
        }
        if (sh.rest.moment_format==3 && reinterpret_cast<uintptr_t>(sh.rest.param)%alignof(BFloat4)==0) {
            color_backward_step<3,Direction,true,3><<<(n+127)/128,128,0,stream>>>(a,(int64_t *)p[0],sh,n,capacity,cameras,direction,selective);
            return cudaGetLastError();
        }
    }
#define STEP(d) case d: color_backward_step<d,Direction,BF16><<<(n+127)/128,128,0,stream>>>(a,(int64_t *)p[0],sh,n,capacity,cameras,direction,selective); break
    switch (degree) {
        STEP(0); STEP(1); STEP(2); STEP(3); STEP(4);
        default: return cudaErrorInvalidValue;
    }
#undef STEP
    return cudaGetLastError();
}

extern "C" int colors_adam(void **p,const lite_raster::AdamGroup *groups,int n,int degree,int capacity,int cameras,cudaStream_t stream) {
    return launch_colors_adam<false,false>(p,groups,n,degree,capacity,cameras,stream,false);
}

extern "C" int colors_adam_ex(void **p,const lite_raster::AdamGroup *groups,int n,int degree,int capacity,int cameras,
                              cudaStream_t stream,bool direction,bool selective) {
    if (groups[1].parameter_bf16) {
        if (direction) return launch_colors_adam<true,true>(p,groups,n,degree,capacity,cameras,stream,selective);
        return launch_colors_adam<false,true>(p,groups,n,degree,capacity,cameras,stream,selective);
    }
    if (direction) return launch_colors_adam<true,false>(p,groups,n,degree,capacity,cameras,stream,selective);
    return launch_colors_adam<false,false>(p,groups,n,degree,capacity,cameras,stream,selective);
}
