// Independent soft and hard map replay. The forward pass stores transmittance and
// weighted feature suffixes at bucket boundaries; map derivatives and density
// statistics reuse the same MapReplay as the chunk scheduler.
#include <cuda_runtime.h>
#include <math_constants.h>
#include "bucket_api.cuh"
#include "bucket_packed.cuh"
#include "bucket_tasks.cuh"
#include "bucket_occupancy.cuh"

#ifndef BUCKET_SIZE
#define BUCKET_SIZE 128
#endif
#ifndef BUCKET_SKIP_ALPHA_ADJOINT
#define BUCKET_SKIP_ALPHA_ADJOINT 0
#endif

namespace {
constexpr int D = CHANNELS;
constexpr int F = FLAGS & ((1 << 11) - 1);
// Keep forward flags and checkpoint strides even when the loss did not use
// one of the rendered images.
constexpr int AdjointFlags = BUCKET_SKIP_ALPHA_ADJOINT ? F & ~ReturnAlpha : F;
constexpr int Area = TileArea, Warps = 4, BucketSize = BUCKET_SIZE;
constexpr unsigned All = 0xffffffffu;
constexpr bool Inv = F & Inverse, Exp = F & Expected, Med = F & Median, NrmOut = F & Normal;
constexpr bool HardInv = F & Hard, HardDepthOut = F & HardDepth, HardBlend = HardInv || HardDepthOut || (F & ReturnHardAlpha);
constexpr bool SoftDepth = Inv || Exp || Med, SoftPlaneDepth = SoftDepth && (F & Rade);
constexpr bool Depth = SoftDepth || HardInv || HardDepthOut, PlaneDepth = Depth && (F & Rade);
constexpr int InvField = D, ExpField = D + Inv, NormalField = D + Inv + Exp;
constexpr int Features = D + Inv + Exp + 3 * NrmOut;
// RGB plus expected depth can use the FP32 RGB prefix checkpoint. The final
// unnormalized depth follows from the rendered depth and final transmittance.
constexpr bool Prefix = D == 3 && Exp && !Inv && !Med && !NrmOut && !HardBlend;
// No backward task consumes the weighted prefix of the first bucket.
#ifdef LITE_RASTER_FIXED_PAIRS
constexpr bool SkipFirstDelta = (D == 3 || D == 0) && Exp;
#else
constexpr bool SkipFirstDelta = D == 3 && Exp;
#endif
// High-dimensional feature images would otherwise need a full feature vector
// for every pixel at every bucket boundary. Build their scalar adjoint suffix
// in backward, and retain only the boundary T and one scalar per pixel.
constexpr bool Wide = D > 8;
constexpr int HardFields = HardInv + HardDepthOut;
constexpr int HardState = Wide ? 1 : 1 + Features;
constexpr int StateWidth = HardState + (HardBlend ? 1 + HardFields : 0);
constexpr int RegionArea = Wide ? 64 : 128;
constexpr int Regions = Area > RegionArea ? Area / RegionArea : 1;
constexpr int PixelsPerLane = Area / (32 * Regions);
constexpr bool MaxT = FLAGS & MaxTransmittance, Weight = FLAGS & BlendWeight;
constexpr bool Moments = FLAGS & (1 << 13), Candidate = FLAGS & (1 << 14);
static_assert(BucketSize == 32 || BucketSize == 64 || BucketSize == 128
                  || BucketSize == 256 || BucketSize == 512 || BucketSize == 1024);

#include "raster_replay.cuh"
#include "chunk_maps.cuh"
#include "bucket_order.cuh"

__device__ __forceinline__ float *checkpoint(BucketArgs data, int slot, int local) {
    return static_cast<float *>(data.states) + size_t(slot) * Area * StateWidth + local;
}

__device__ __forceinline__ SplatData load_splat(const Args &a, int id) {
    SplatData s{};
    s.id = id;
    s.xy = static_cast<const float2 *>(a.in[XY])[id];
    s.q = static_cast<const float3 *>(a.in[Conic])[id];
    s.opacity = static_cast<const float *>(a.in[Opacity])[id];
    if constexpr (D == 3)
        s.rgb = static_cast<const float3 *>(a.in[Color])[id];
    return s;
}

struct StagedSplat {
    SplatData s;
    float3 depth;
    float3 normal;
    float2 radius;
    float inverse_depth;
};

__device__ __forceinline__ StagedSplat load_staged(const Args &a, int id) {
    StagedSplat item{};
    item.s = load_splat(a, id);
    item.radius = fp32_support_radius(item.s.q, HardBlend ? fmaxf(1.f, item.s.opacity) : item.s.opacity);
    if constexpr (PlaneDepth)
        item.depth = static_cast<const float3 *>(a.in[Plane])[id];
    else if constexpr (Depth)
        item.depth.z = static_cast<const float *>(a.in[CenterZ])[id];
    if constexpr ((Inv || HardInv) && !PlaneDepth)
        item.inverse_depth = 1.f / (item.depth.z + 1.e-8f);
    if constexpr (NrmOut)
        item.normal = static_cast<const float3 *>(a.in[Normals])[id];
    return item;
}

template<int Strips> __global__ void forward(BucketArgs data) {
    constexpr int Stage = Area / Strips;
    Args a = data.raster;
    const int tw = gridDim.x / Strips, th = gridDim.y, ntiles = tw * th * gridDim.z;
    const int linear = (blockIdx.z * th + blockIdx.y) * tw + blockIdx.x / Strips;
    const int strip = blockIdx.x % Strips;
    const int tile = data.order ? data.order[linear] : linear;
    const int camera = tile / (tw * th), tx = tile % tw, ty = (tile / tw) % th;
    bucket_camera_images<D>(a, camera);
    const int thread = threadIdx.y * TileWidth + threadIdx.x;
    const int local = strip * Stage + thread;
    const int x = tx * TileWidth + threadIdx.x, y = ty * TileHeight + local / TileWidth;
    const int pixel = y * a.width + x, area = a.width * a.height;
    const bool inside = x < a.width && y < a.height;
    const auto *offsets = static_cast<const int *>(a.in[Offsets]);
    const auto *ids = static_cast<const int *>(a.in[Ids]);
#ifdef LITE_RASTER_FIXED_PAIRS
    const int begin = offsets[tile], end = offsets[tile + 1];
#else
    const int begin = offsets[tile], end = tile + 1 == ntiles ? a.count : offsets[tile + 1];
#endif
    const int slot_base = begin / BucketSize;
    float sum[Features ? Features : 1] = {}, delta[Wide || !Features ? 1 : Features] = {};
    float t = 1.f, median = 0.f, ray_z = 0.f;
    int last = -1, med_id = -1, written = 0;
    bool done = !inside;
    float ht = 1.f, hsum[HardFields ? HardFields : 1] = {}, hdelta[HardFields ? HardFields : 1] = {};
    int hlast = -1, hwritten = 0;
    bool hdone = !inside;
    if constexpr (PlaneDepth) {
        const auto *k = static_cast<const float *>(a.in[K]);
        const float u = (x + .5f - k[2]) / k[0], v = (y + .5f - k[5]) / k[4];
        ray_z = rsqrtf(1.f + u * u + v * v);
    }
    __shared__ StagedSplat splats[Stage];
    __shared__ int last_warp[Area / 32];
    for (int base = begin; base < end; base += Stage) {
        if (__syncthreads_count(!done) == 0) break;
        const int length = min(Stage, end - base);
        if (thread < length) splats[thread] = load_staged(a, ids[base + thread]);
        __syncthreads();
        for (int chunk = 0; chunk < length; chunk += 32) {
            const bool keep_delta = !Prefix && (!SkipFirstDelta || base + chunk - begin >= BucketSize);
            const int lane = local & 31, warp = local / 32;
            bool region_hit = chunk + lane < length;
            if (region_hit) {
                const StagedSplat candidate = splats[chunk + lane];
                const float xmin = tx * TileWidth + .5f, ymin = ty * TileHeight + (32 / TileWidth) * warp + .5f;
                const float dx = candidate.s.xy.x - fminf(fmaxf(candidate.s.xy.x, xmin), xmin + (TileWidth - 1));
                const float dy = candidate.s.xy.y - fminf(fmaxf(candidate.s.xy.y, ymin), ymin + (32 / TileWidth - 1));
                region_hit = fabsf(dx) <= candidate.radius.x && fabsf(dy) <= candidate.radius.y;
            }
            unsigned hits = __ballot_sync(All, region_hit);
            for (; hits && !done; hits &= hits - 1) {
                const int j = chunk + __ffs(hits) - 1, idx = base + j;
                const StagedSplat item = splats[j];
                const SplatData s = item.s;
                const float dx = s.xy.x - (x + .5f), dy = s.xy.y - (y + .5f);
                if (fabsf(dx) > item.radius.x || fabsf(dy) > item.radius.y) continue;
                const float sigma = sigma_at(s.q, dx, dy);
                if (!(sigma >= 0.f)) continue;
                const float fall = __expf(-sigma);
                const float alpha = fminf(LITE_RASTER_ALPHA_CAP, s.opacity * fall);
                const float next = t * (1.f - alpha);
                bool soft_accept = alpha >= 1.f / 255.f;
                if (soft_accept && next <= 1.e-4f) {
                    soft_accept = false;
                    done = true;
                }
                const float ha = fminf(.999f, fall), hnext = ht * (1.f - ha);
                bool hard_accept = HardBlend && !hdone && ha >= 1.f / 255.f;
                if (hard_accept && hnext <= 1.e-4f) {
                    hard_accept = false;
                    hdone = true;
                }
                if (!soft_accept && !hard_accept) continue;
                // Both passes evaluate the same plane at this pixel. Weight
                // the single evaluation with each pass's own transmittance.
                float z = 0.f, inv_z = 0.f;
                if constexpr (PlaneDepth)
                    z = pixel_depth(item.depth, dx, dy, ray_z);
                else if constexpr (Depth)
                    z = item.depth.z;
                if constexpr (Inv || HardInv)
                    inv_z = PlaneDepth ? (z > 1.e-8f ? 1.f / z : 0.f) : item.inverse_depth;
                if (hard_accept) {
                    const float w = ht * ha;
                    if constexpr (HardInv) {
                        hsum[0] += w * inv_z;
                        if (keep_delta) hdelta[0] += w * inv_z;
                    }
                    if constexpr (HardDepthOut) {
                        hsum[HardInv] += w * z;
                        if (keep_delta) hdelta[HardInv] += w * z;
                    }
                    ht = hnext;
                    hlast = idx;
                }
                if (!soft_accept) continue;
                const float w = t * alpha;
                #pragma unroll (D>0 && D<=8 ? D : 1)
                for (int c = 0; c < D; ++c) {
                    float value;
                    if constexpr (D == 3) {
                        const float values[3] = {s.rgb.x, s.rgb.y, s.rgb.z};
                        value = values[c];
                    } else
                        value = static_cast<const float *>(a.in[Color])[int64_t(s.id) * D + c];
                    sum[c] += w * value;
                    if constexpr (!Wide) if (keep_delta) delta[c] += w * value;
                }
                if constexpr (Inv) {
                    sum[InvField] += w * inv_z;
                    if constexpr (!Wide) if (keep_delta) delta[InvField] += w * inv_z;
                }
                if constexpr (Exp) {
                    sum[ExpField] += w * z;
                    if constexpr (!Wide) if (keep_delta) delta[ExpField] += w * z;
                }
                if constexpr (NrmOut) {
                    const float3 normal = item.normal;
                    const float values[3] = {normal.x, normal.y, normal.z};
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        sum[NormalField + c] += w * values[c];
                        if constexpr (!Wide) if (keep_delta) delta[NormalField + c] += w * values[c];
                    }
                }
                if constexpr (Med) if (t > .5f) {
                    median = z;
                    med_id = idx;
                }
                t = next;
                last = idx;
                if constexpr (F & ReturnHit)
                    static_cast<bool *>(a.cache[Hit])[s.id] = true;
            }
            const int idx = base + chunk + 31;
            const bool boundary = chunk + 31 < length && (idx - begin + 1) % BucketSize == 0 && idx + 1 < end;
            if (!done && boundary) {
                float *dst = checkpoint(data, slot_base + written++, local);
                dst[0] = t;
                if constexpr (Prefix) {
                    #pragma unroll
                    for (int c = 0; c < Features; ++c) dst[Area * (c + 1)] = sum[c];
                } else if constexpr (!Wide) if (keep_delta) {
                    #pragma unroll
                    for (int c = 0; c < Features; ++c) {
                        dst[Area * (c + 1)] = delta[c];
                        delta[c] = 0.f;
                    }
                }
            }
            if constexpr (HardBlend) if (!done && !hdone && boundary) {
                float *dst = checkpoint(data, slot_base + hwritten++, local);
                dst[Area * HardState] = ht;
                if (keep_delta) {
                    #pragma unroll
                    for (int c = 0; c < HardFields; ++c) {
                        dst[Area * (HardState + 1 + c)] = hdelta[c];
                        hdelta[c] = 0.f;
                    }
                }
            }
        }
    }
    if (inside) {
        if constexpr (HardBlend) {
            for (int i = hwritten - 1; i >= int(SkipFirstDelta); --i) {
                float *dst = checkpoint(data, slot_base + i, local);
                #pragma unroll
                for (int c = 0; c < HardFields; ++c) {
                    const float value = dst[Area * (HardState + 1 + c)];
                    dst[Area * (HardState + 1 + c)] = hdelta[c];
                    hdelta[c] += value;
                }
            }
            if constexpr (SkipFirstDelta) if (hwritten > 0) {
                float *dst = checkpoint(data, slot_base, local);
                #pragma unroll
                for (int c = 0; c < HardFields; ++c)
                    dst[Area * (HardState + 1 + c)] = hdelta[c];
            }
            static_cast<int *>(a.cache[LastHard])[pixel] = hlast;
            static_cast<float *>(a.cache[HardTrans])[pixel] = ht;
            if constexpr (HardInv) static_cast<float *>(a.out[HardInvZ])[pixel] = hsum[0];
            if constexpr (HardDepthOut) static_cast<float *>(a.out[HardZ])[pixel] = hsum[HardInv];
            if constexpr (F & ReturnHardAlpha) static_cast<float *>(a.out[HardAlpha])[pixel] = 1.f - ht;
        }
        // Replace local weighted contributions with the weighted suffix. This
        // avoids subtracting normalized outputs or nearly equal cumulative colors.
        if constexpr (!Wide && !Prefix) {
            for (int i = written - 1; i >= int(SkipFirstDelta); --i) {
                float *dst = checkpoint(data, slot_base + i, local);
                #pragma unroll
                for (int c = 0; c < Features; ++c) {
                    const float value = dst[Area * (c + 1)];
                    dst[Area * (c + 1)] = delta[c];
                    delta[c] += value;
                }
            }
            if constexpr (SkipFirstDelta) if (written > 0) {
                float *dst = checkpoint(data, slot_base, local);
                #pragma unroll
                for (int c = 0; c < Features; ++c)
                    dst[Area * (c + 1)] = delta[c];
            }
        }
        #pragma unroll (D>0 && D<=8 ? D : 1)
        for (int c = 0; c < D; ++c)
            static_cast<float *>(a.out[RGB])[c * area + pixel] = sum[c] + t * static_cast<const float *>(a.in[Background])[c];
        static_cast<int *>(a.cache[Last])[pixel] = last;
        static_cast<float *>(a.cache[Trans])[pixel] = t;
        if constexpr (F & ReturnAlpha) static_cast<float *>(a.out[Alpha])[pixel] = 1.f - t;
        if constexpr (Inv) static_cast<float *>(a.out[InvZ])[pixel] = sum[InvField];
        if constexpr (Exp) static_cast<float *>(a.out[ExpZ])[pixel] = last >= 0 ? sum[ExpField] / (1.f - t) : 0.f;
        if constexpr (Med) {
            static_cast<float *>(a.out[MedZ])[pixel] = median;
            static_cast<int *>(a.cache[MedId])[pixel] = med_id;
        }
        if constexpr (NrmOut) {
            float3 n = {sum[NormalField], sum[NormalField + 1], sum[NormalField + 2]};
            if constexpr (!(F & RawNormal)) {
                const float len = sqrtf(dot3(n, n)), den = fmaxf(len, 1.e-12f);
                static_cast<float *>(a.cache[NormLength])[pixel] = len;
                n = {n.x / den, n.y / den, n.z / den};
            }
            write_normal(a.out[Nrm], pixel, area, n);
        }
    }
    if constexpr (Strips == 1) {
        int mx = HardBlend ? max(last, hlast) : last;
        #pragma unroll
        for (int d = 16; d; d >>= 1) mx = max(mx, __shfl_down_sync(All, mx, d));
        if ((local & 31) == 0) last_warp[local / 32] = mx;
        __syncthreads();
        mx = -1;
        #pragma unroll
        for (int i = 0; i < Area / 32; ++i) mx = max(mx, last_warp[i]);
        const int first = tile + begin / BucketSize, stop = tile + 1 + end / BucketSize;
        for (int i = first + local; i < stop; i += Area)
            data.tasks[i] = int64_t(begin) + int64_t(i - first) * BucketSize <= mx ? tile : -1;
    }
}

template<bool Enabled=Wide> __global__ void wide_suffix(BucketArgs data) {
    if constexpr (Enabled) {
        using Replay=MapReplay<D,F & ~(Hard | HardDepth | ReturnHardAlpha),false,false,false,false,Area>;
        __shared__ typename Replay::Pixels pixels;
        __shared__ SplatData splats[Area];
        Args a=data.raster;
        const int tile=(blockIdx.z*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
        const int tiles=gridDim.x*gridDim.y*gridDim.z;
        bucket_camera_images<D>(a,blockIdx.z);
        const int local=threadIdx.y*TileWidth+threadIdx.x, x=blockIdx.x*TileWidth+threadIdx.x,y=blockIdx.y*TileHeight+threadIdx.y;
        const bool inside=x<a.width && y<a.height;
        const int pixel=y*a.width+x,area=a.width*a.height;
        const auto *offsets=static_cast<const int*>(a.in[Offsets]), *ids=static_cast<const int*>(a.in[Ids]);
#ifdef LITE_RASTER_FIXED_PAIRS
        const int begin=offsets[tile],end=offsets[tile+1];
#else
        const int begin=offsets[tile],end=tile+1==tiles?a.count:offsets[tile+1];
#endif
        const int last=inside?static_cast<const int*>(a.cache[Last])[pixel]:-1;
        if (last>=begin) Replay::initialize(a,pixels,local,x,y);
        float t=1.f,delta=0.f;
        int written=0;
        for (int base=begin;base<end;base+=Area) {
            if (__syncthreads_count(base<=last)==0) break;
            const int length=min(Area,end-base);
            if (local<length) splats[local]=load_splat(a,ids[base+local]);
            __syncthreads();
            for (int j=0;j<length && base+j<=last;++j) {
                const auto s=splats[j];
                const float dx=s.xy.x-(x+.5f),dy=s.xy.y-(y+.5f),sigma=sigma_at(s.q,dx,dy);
                if (sigma>=0.f) {
                    const float alpha=fminf(LITE_RASTER_ALPHA_CAP,s.opacity*__expf(-sigma));
                    if (alpha>=1.f/255.f) {
                        float dot=0.f;
                        for (int c=0;c<D;++c)
                            dot+=static_cast<const float*>(a.dout[RGB])[c*area+pixel]*
                                 static_cast<const float*>(a.in[Color])[int64_t(s.id)*D+c];
                        float z=0.f;
                        if constexpr (SoftPlaneDepth) z=pixel_depth(static_cast<const float3*>(a.in[Plane])[s.id],dx,dy,pixels.ray_z[local]);
                        else if constexpr (SoftDepth) z=static_cast<const float*>(a.in[CenterZ])[s.id];
                        if constexpr (Inv) dot+=pixels.inv[local]*(SoftPlaneDepth?(z>1.e-8f?1.f/z:0.f):1.f/(z+1.e-8f));
                        if constexpr (Exp) dot+=pixels.expected[local]*z;
                        if constexpr (NrmOut) dot+=dot3(pixels.normals[local],static_cast<const float3*>(a.in[Normals])[s.id]);
                        delta+=t*alpha*dot;
                        t*=1.f-alpha;
                    }
                }
                const int idx=base+j;
                if ((idx-begin+1)%BucketSize==0 && idx<last) {
                    data.wide_suffix[(size_t(begin/BucketSize+written++)*Area)+local]=delta;
                    delta=0.f;
                }
            }
        }
        for (int i=written-1;i>=0;--i) {
            float *dst=data.wide_suffix+(size_t(begin/BucketSize+i)*Area)+local;
            const float local_sum=*dst;
            *dst=delta;
            delta+=local_sum;
        }
    }
}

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

template<bool Abs, typename Replay>
__device__ __forceinline__ void flush_maps(Args &a, Replay &r, const typename Replay::Pixels &p,
                                          const SplatData &s, int lane) {
#ifdef LITE_RASTER_FIXED_PAIRS
    constexpr bool Fused = D == 3 || D == 0;
#else
    constexpr bool Fused = D == 3 || (D == 0 && HardBlend);
#endif
    if constexpr (Fused) {
        // Keep the fixed three depth slots of the RGB-without-normals layout.
        constexpr bool FixedDepthSlots = D == 3 && !NrmOut;
        constexpr int DepthFirst = 6 + D;
        constexpr int DepthSlots = FixedDepthSlots || PlaneDepth ? 3 : int(Depth);
        constexpr int CenterDepthField = DepthFirst + (FixedDepthSlots ? 2 : 0);
        constexpr int NormalFirst = DepthFirst + DepthSlots, AbsFirst = NormalFirst + 3 * NrmOut;
        static_assert(!Fused || AbsFirst <= 15);

        r.blend_stats.flush(a, s.id);
        if constexpr (Moments) {
            #pragma unroll
            for (int i = 0; i < 6; ++i)
                warp_add(static_cast<float *>(a.moments) + 6 * s.id + i, r.stats[i]);
        }
        float values[16] = {r.xy.x, r.xy.y, r.conic.x, r.conic.y, r.conic.z, r.opacity};
        if constexpr (D == 3) {
            values[6] = r.colors[0];
            values[7] = r.colors[1];
            values[8] = r.colors[2];
        }
        if constexpr (PlaneDepth) {
            values[DepthFirst] = r.dz_sum.x;
            values[DepthFirst + 1] = r.dz_sum.y;
            values[DepthFirst + 2] = r.dz_sum.z;
        } else if constexpr (Depth) {
            values[CenterDepthField] = r.dz_sum.z;
        }
        if constexpr (NrmOut) {
            values[NormalFirst] = r.dn_sum.x;
            values[NormalFirst + 1] = r.dn_sum.y;
            values[NormalFirst + 2] = r.dn_sum.z;
        }
        if constexpr (Abs) {
            values[AbsFirst] = r.absolute.x;
            // RGB, RaDe, normals and AbsGrad together need 17 fields.
            if constexpr (AbsFirst + 1 < 16)
                values[AbsFirst + 1] = r.absolute.y;
            else
                warp_add(static_cast<float *>(a.absgrad) + 2 * s.id + 1, r.absolute.y);
        }

        const float value = reduce_fields<16,16>(values, lane);
        if (lane & 1) return;
        const int field = lane >> 1;
        float *dst = nullptr;
        if (field < 2) dst = static_cast<float *>(a.din[XY]) + 2 * s.id + field;
        else if (field < 5) dst = static_cast<float *>(a.din[Conic]) + 3 * s.id + field - 2;
        else if (field == 5) dst = static_cast<float *>(a.din[Opacity]) + s.id;
        else if constexpr (D == 3) {
            if (field < DepthFirst) dst = static_cast<float *>(a.din[Color]) + 3 * s.id + field - 6;
        }
        if constexpr (PlaneDepth) {
            if (field >= DepthFirst && field < NormalFirst)
                dst = static_cast<float *>(a.din[Plane]) + 3 * s.id + field - DepthFirst;
        } else if constexpr (Depth) {
            if (field == CenterDepthField) dst = static_cast<float *>(a.din[CenterZ]) + s.id;
        }
        if constexpr (NrmOut) {
            if (field >= NormalFirst && field < AbsFirst)
                dst = static_cast<float *>(a.din[Normals]) + 3 * s.id + field - NormalFirst;
        }
        if constexpr (Abs) {
            if (field >= AbsFirst && field < AbsFirst + 2)
                dst = static_cast<float *>(a.absgrad) + 2 * s.id + field - AbsFirst;
        }
        if (dst) atomicAdd(dst, value);
    } else {
        r.flush(a, p, s);
    }
}

template<bool Abs>
__global__
// Match the RGB + Expected + Hard + Normal + Rade replay tested with 16x16
// tiles and 128-entry buckets. Four resident blocks improve this replay's throughput.
#if CHANNELS == 3 && (FLAGS & (4 | 2 | 16 | 32)) == (4 | 2 | 16 | 32) && \
    LR_TILE_W == 16 && LR_TILE_H == 16 && BUCKET_SIZE == 128
__launch_bounds__(128, 4)
#endif
#if defined(LITE_RASTER_FIXED_PAIRS) && CHANNELS == 0 && BUCKET_SIZE == 128
__launch_bounds__(128, 5)
#endif
void backward(BucketArgs data, int tasks, int tw, int th) {
    using Replay = MapReplay<D, AdjointFlags, Abs, Moments, MaxT, Weight,
                             Wide ? Warps * PixelsPerLane * 32 : PixelsPerLane, true, true>;
    typename Replay::Pixels private_pixels;
    __shared__ typename Replay::Pixels shared_pixels;
    typename Replay::Pixels &pixels = Wide ? shared_pixels : private_pixels;
    __shared__ StagedSplat staged[Warps][32];
    const int lane = threadIdx.x, warp = threadIdx.y, nt = tw * th;
    const auto *offsets = static_cast<const int *>(data.raster.in[Offsets]);
    const auto *ids = static_cast<const int *>(data.raster.in[Ids]);
    for (;;) {
        int work = lane == 0 ? atomicAdd(data.counter, 1) : 0;
        work = __shfl_sync(All, work, 0);
#ifdef LITE_RASTER_FIXED_PAIRS
        if (work >= (offsets[nt * data.raster.cameras] / BucketSize + nt * data.raster.cameras) * Regions) return;
#else
        if (work >= tasks * Regions) return;
#endif
        const int task = work / Regions, region = work % Regions, tile = data.tasks[task];
        if (tile < 0) continue;
        Args a = data.raster;
        bucket_camera_images<D>(a, tile / nt);
        const int x0 = (tile % tw) * TileWidth, y0 = ((tile / tw) % th) * TileHeight;
#ifdef LITE_RASTER_FIXED_PAIRS
        const int tile_begin = offsets[tile], tile_end = offsets[tile + 1];
#else
        const int tile_begin = offsets[tile], tile_end = tile + 1 == nt * a.cameras ? a.count : offsets[tile + 1];
#endif
        const int group = task - tile - tile_begin / BucketSize;
        const int begin = tile_begin + group * BucketSize, end = min(begin + BucketSize, tile_end);
        constexpr bool NeedSoft = !HardBlend || D > 0 || SoftDepth || NrmOut || (F & ReturnAlpha) || Moments || MaxT || Weight;
        int last[PixelsPerLane], mx = -1;
        #pragma unroll
        for (int p = 0; p < PixelsPerLane; ++p) {
            const int local = (region * PixelsPerLane + p) * 32 + lane, k = Wide ? (warp * PixelsPerLane + p) * 32 + lane : p;
            const int x = x0 + local % TileWidth, y = y0 + local / TileWidth;
            last[p] = -1;
            if (x >= a.width || y >= a.height) continue;
            const int soft_last = NeedSoft ? static_cast<const int *>(a.cache[Last])[y * a.width + x] : -1;
            int hard_last = -1;
            if constexpr (HardBlend)
                hard_last = static_cast<const int *>(a.cache[LastHard])[y * a.width + x];
            last[p] = max(soft_last, hard_last);
            if (last[p] < begin) continue;
            Replay::initialize(a, pixels, k, x, y);
            if constexpr (HardBlend && !NeedSoft) pixels.last[k] = -1;
            if (soft_last >= end) {
                const float *src = checkpoint(data, tile_begin / BucketSize + group, local);
                pixels.trans[k] = src[0];
                float suffix = pixels.suffix[k];
                if constexpr (Prefix) {
                    const int pixel = y * a.width + x, area = a.width * a.height;
                    const float final_t = static_cast<const float *>(a.cache[Trans])[pixel];
                    const auto *image = static_cast<const float *>(a.out[RGB]);
                    const auto *background = static_cast<const float *>(a.in[Background]);
                    #pragma unroll
                    for (int c = 0; c < D; ++c) {
                        const float remaining = (image[c * area + pixel] - src[Area * (1 + c)]) - final_t * background[c];
                        suffix += pixels.colors[c][k] * remaining;
                    }
                    const float final_depth_sum = static_cast<const float *>(a.out[ExpZ])[pixel] * (1.f - final_t);
                    suffix += pixels.expected[k] * (final_depth_sum - src[Area * (1 + ExpField)]);
                } else if constexpr (Wide) suffix+=data.wide_suffix[size_t(tile_begin/BucketSize+group)*Area+local];
                else {
                    #pragma unroll
                    for (int c = 0; c < D; ++c) suffix += pixels.colors[c][k] * src[Area * (1 + c)];
                    if constexpr (Inv) suffix += pixels.inv[k] * src[Area * (1 + InvField)];
                    if constexpr (Exp) suffix += pixels.expected[k] * src[Area * (1 + ExpField)];
                    if constexpr (NrmOut) {
                        const float3 g = pixels.normals[k];
                        suffix += dot3(g, {src[Area * (1 + NormalField)], src[Area * (2 + NormalField)], src[Area * (3 + NormalField)]});
                    }
                }
                pixels.suffix[k] = suffix;
                // Initialize's alpha (and normalization) term used final T, as
                // desired for the adjoint of contributions behind this bucket.
            }
            if constexpr (HardBlend) if (hard_last >= end) {
                const float *src = checkpoint(data, tile_begin / BucketSize + group, local);
                pixels.hard_trans[k] = src[Area * HardState];
                float suffix = pixels.hard_suffix[k];
                if constexpr (HardInv)
                    suffix += pixels.hard_inv[k] * src[Area * (HardState + 1)];
                if constexpr (HardDepthOut)
                    suffix += pixels.hard_z[k] * src[Area * (HardState + 1 + HardInv)];
                pixels.hard_suffix[k] = suffix;
            }
            pixels.suffix[k] /= pixels.trans[k];
            mx = max(mx, last[p]);
        }
        #pragma unroll
        for (int d = 16; d; d >>= 1) mx = max(mx, __shfl_down_sync(All, mx, d));
        mx = __shfl_sync(All, mx, 0);
        if (mx < begin) continue;
        for (int start = min(end - 1, mx); start >= begin; start -= 32) {
            const int count = min(32, start - begin + 1);
            bool region_hit = false;
            if (lane < count) {
                const StagedSplat item = load_staged(a, ids[start - lane]);
                staged[warp][lane] = item;
                const float2 radius = item.radius;
                const float ylo = y0 + region * (TileHeight / Regions) + .5f;
                const float dx = item.s.xy.x - fminf(fmaxf(item.s.xy.x, x0 + .5f), x0 + TileWidth - .5f);
                const float dy = item.s.xy.y - fminf(fmaxf(item.s.xy.y, ylo), ylo + TileHeight / Regions - 1.f);
                region_hit = fabsf(dx) <= radius.x && fabsf(dy) <= radius.y;
            }
            const unsigned hits = __ballot_sync(All, region_hit);
            __syncwarp();
            for (unsigned pending = hits; pending; pending &= pending - 1) {
                const int j = __ffs(pending) - 1;
                const StagedSplat item = staged[warp][j];
                const SplatData s = item.s;
                const int idx = start - j;
                Replay replay{};
                bool visited = false;
                #pragma unroll
                for (int p = 0; p < PixelsPerLane; ++p) {
                    if (last[p] < idx) continue;
                    const int local = (region * PixelsPerLane + p) * 32 + lane, k = Wide ? (warp * PixelsPerLane + p) * 32 + lane : p;
                    const float dx = s.xy.x - (x0 + local % TileWidth + .5f);
                    const float dy = s.xy.y - (y0 + local / TileWidth + .5f);
                    if (fabsf(dx) > item.radius.x || fabsf(dy) > item.radius.y) continue;
                    visited |= replay.visit(a, pixels, s, k, idx, dx, dy, item.depth, item.normal, item.inverse_depth);
                }
                if (__any_sync(All, visited)) {
                    if constexpr (Candidate) {
                        if (a.absgrad_candidates[s.id]) {
                            warp_add(static_cast<float *>(a.absgrad) + 2 * s.id, replay.absolute.x);
                            warp_add(static_cast<float *>(a.absgrad) + 2 * s.id + 1, replay.absolute.y);
                        }
                    } else flush_maps<Abs>(a, replay, pixels, s, lane);
                }
            }
            __syncwarp();
        }
    }
}

__global__ void background_backward(Args a) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x, c = blockIdx.y, camera = blockIdx.z;
    const int area = a.width * a.height;
    const long long base = static_cast<long long>(camera) * area;
    const float g = p < area ? static_cast<const float *>(a.cache[Trans])[base + p] *
        static_cast<const float *>(a.dout[RGB])[D * base + c * area + p] : 0.f;
    const float sum = warp_sum(g);
    if ((threadIdx.x & 31) == 0) atomicAdd(static_cast<float *>(a.din[Background]) + camera * D + c, sum);
}
}  // namespace

extern "C" int bucket_launch(const BucketArgs *data, cudaStream_t stream, bool back) {
    const Args &a = data->raster;
    const int w = (a.width + TileWidth - 1) / TileWidth, h = (a.height + TileHeight - 1) / TileHeight;
    if (!back) {
        if (data->order) {
            order_tiles<<<1, 1024, 0, stream>>>(static_cast<const int *>(a.in[Offsets]), data->order,
                                               a.count, w * h * a.cameras);
            const auto err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        }
        forward<BucketForwardStrips><<<dim3(w*BucketForwardStrips, h, a.cameras),
            dim3(TileWidth, TileHeight/BucketForwardStrips), 0, stream>>>(*data);
        if constexpr (BucketForwardStrips > 1) {
            const auto status = cudaGetLastError();
            if (status != cudaSuccess) return status;
            return launch_bucket_strip_tasks<BucketSize, HardBlend>(*data, w, h, stream);
        }
    } else {
        if constexpr (Wide) {
            wide_suffix<<<dim3(w,h,a.cameras),dim3(TileWidth,TileHeight),0,stream>>>(*data);
            const auto err=cudaGetLastError();
            if (err!=cudaSuccess) return err;
        }
        const int tasks = a.count / BucketSize + w * h * a.cameras;
        int limit;
        const auto limit_status = a.absgrad
            ? lite_raster::bucket_resident_limit<backward<true>, 32 * Warps>(limit)
            : lite_raster::bucket_resident_limit<backward<false>, 32 * Warps>(limit);
        if (limit_status != cudaSuccess) return limit_status;
        const auto status = cudaMemsetAsync(data->counter, 0, sizeof(int), stream);
        if (status != cudaSuccess) return status;
        const int blocks = min(tasks, limit);
        if (a.absgrad) backward<true><<<blocks, dim3(32, Warps), 0, stream>>>(*data, tasks, w, h);
        else backward<false><<<blocks, dim3(32, Warps), 0, stream>>>(*data, tasks, w, h);
        if constexpr (D > 0) if (a.din[Background]) {
            const auto err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            background_backward<<<dim3((a.width * a.height + 255) / 256, D, a.cameras), 256, 0, stream>>>(a);
        }
    }
    return cudaGetLastError();
}
