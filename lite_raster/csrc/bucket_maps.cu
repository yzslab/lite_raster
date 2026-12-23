// Independent non-hard map replay. The forward pass stores transmittance and
// weighted feature suffixes at bucket boundaries; map derivatives and density
// statistics reuse the same MapReplay as the chunk scheduler.
#include <cuda_runtime.h>
#include <math_constants.h>
#include "bucket_api.cuh"

#ifndef BUCKET_SIZE
#define BUCKET_SIZE 128
#endif

namespace {
constexpr int D = CHANNELS;
constexpr int F = FLAGS & ((1 << 11) - 1);
constexpr int Tile = 16, Area = 256, Chunks = 8, Warps = 4, BucketSize = BUCKET_SIZE;
constexpr unsigned All = 0xffffffffu;
constexpr bool Inv = F & Inverse, Exp = F & Expected, Med = F & Median, NrmOut = F & Normal;
constexpr bool Depth = Inv || Exp || Med, PlaneDepth = Depth && (F & Rade);
constexpr int InvField = D, ExpField = D + Inv, NormalField = D + Inv + Exp;
constexpr int Features = D + Inv + Exp + 3 * NrmOut;
// High-dimensional feature images would otherwise need a full feature vector
// for every pixel at every bucket boundary. Build their scalar adjoint suffix
// in backward, and retain only the boundary T and one scalar per pixel.
constexpr bool Wide = D > 8;
constexpr int StateWidth = Wide ? 1 : 1 + Features;
constexpr bool MaxT = FLAGS & MaxTransmittance, Weight = FLAGS & BlendWeight;
constexpr bool Moments = FLAGS & (1 << 13), Candidate = FLAGS & (1 << 14);
static_assert(!(F & (Hard | HardDepth | ReturnHardAlpha)));
static_assert(BucketSize == 32 || BucketSize == 64 || BucketSize == 128);

#include "raster_replay.cuh"
#include "chunk_maps.cuh"
#include "bucket_order.cuh"

__device__ __forceinline__ float *checkpoint(BucketArgs data, int slot, int local) {
    return static_cast<float *>(data.states) + (size_t(slot) * Area + local) * StateWidth;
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

__global__ void forward(BucketArgs data) {
    Args a = data.raster;
    const int tw = gridDim.x, th = gridDim.y, ntiles = tw * th * gridDim.z;
    const int linear = (blockIdx.z * th + blockIdx.y) * tw + blockIdx.x;
    const int tile = data.order ? data.order[linear] : linear;
    const int camera = tile / (tw * th), tx = tile % tw, ty = (tile / tw) % th;
    bucket_camera_images<D>(a, camera);
    const int local = threadIdx.y * Tile + threadIdx.x;
    const int x = tx * Tile + threadIdx.x, y = ty * Tile + threadIdx.y;
    const int pixel = y * a.width + x, area = a.width * a.height;
    const bool inside = x < a.width && y < a.height;
    const auto *offsets = static_cast<const int *>(a.in[Offsets]);
    const auto *ids = static_cast<const int *>(a.in[Ids]);
    const int begin = offsets[tile], end = tile + 1 == ntiles ? a.count : offsets[tile + 1];
    const int slot_base = begin / BucketSize;
    float sum[Features ? Features : 1] = {}, delta[Wide || !Features ? 1 : Features] = {};
    float t = 1.f, median = 0.f, ray_z = 0.f;
    int last = -1, med_id = -1, written = 0;
    bool done = !inside;
    if constexpr (PlaneDepth) {
        const auto *k = static_cast<const float *>(a.in[K]);
        const float u = (x + .5f - k[2]) / k[0], v = (y + .5f - k[5]) / k[4];
        ray_z = rsqrtf(1.f + u * u + v * v);
    }
    __shared__ SplatData splats[Area];
    __shared__ int last_warp[Area / 32];
    for (int base = begin; base < end; base += Area) {
        if (__syncthreads_count(!done) == 0) break;
        const int length = min(Area, end - base);
        if (local < length) splats[local] = load_splat(a, ids[base + local]);
        __syncthreads();
        for (int j = 0; j < length && !done; ++j) {
            const int idx = base + j;
            const SplatData s = splats[j];
            const float dx = s.xy.x - (x + .5f), dy = s.xy.y - (y + .5f);
            const float sigma = sigma_at(s.q, dx, dy);
            if (sigma >= 0.f) {
                const float alpha = fminf(LITE_RASTER_ALPHA_CAP, s.opacity * __expf(-sigma));
                if (alpha >= 1.f / 255.f) {
                    const float next = t * (1.f - alpha);
                    if (next <= 1.e-4f) {
                        done = true;
                    } else {
                        const float w = t * alpha;
                        float z = 0.f;
                        if constexpr (PlaneDepth)
                            z = pixel_depth(static_cast<const float3 *>(a.in[Plane])[s.id], dx, dy, ray_z);
                        else if constexpr (Depth)
                            z = static_cast<const float *>(a.in[CenterZ])[s.id];
                        #pragma unroll (D>0 && D<=8 ? D : 1)
                        for (int c = 0; c < D; ++c) {
                            const float value = static_cast<const float *>(a.in[Color])[int64_t(s.id) * D + c];
                            sum[c] += w * value;
                            if constexpr (!Wide) delta[c] += w * value;
                        }
                        if constexpr (Inv) {
                            const float inv_z = PlaneDepth ? (z > 1.e-8f ? 1.f / z : 0.f) : 1.f / (z + 1.e-8f);
                            sum[InvField] += w * inv_z;
                            if constexpr (!Wide) delta[InvField] += w * inv_z;
                        }
                        if constexpr (Exp) {
                            sum[ExpField] += w * z;
                            if constexpr (!Wide) delta[ExpField] += w * z;
                        }
                        if constexpr (NrmOut) {
                            const float3 normal = static_cast<const float3 *>(a.in[Normals])[s.id];
                            const float values[3] = {normal.x, normal.y, normal.z};
                            #pragma unroll
                            for (int c = 0; c < 3; ++c) {
                                sum[NormalField + c] += w * values[c];
                                if constexpr (!Wide) delta[NormalField + c] += w * values[c];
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
                }
            }
            if (!done && (idx - begin + 1) % BucketSize == 0 && idx + 1 < end) {
                float *dst = checkpoint(data, slot_base + written++, local);
                dst[0] = t;
                if constexpr (!Wide) {
                    #pragma unroll
                    for (int c = 0; c < Features; ++c) {
                        dst[c + 1] = delta[c];
                        delta[c] = 0.f;
                    }
                }
            }
        }
    }
    if (inside) {
        // Replace local weighted contributions with the weighted suffix. This
        // avoids subtracting normalized outputs or nearly equal cumulative colors.
        if constexpr (!Wide) for (int i = written - 1; i >= 0; --i) {
            float *dst = checkpoint(data, slot_base + i, local);
            #pragma unroll
            for (int c = 0; c < Features; ++c) {
                const float value = dst[c + 1];
                dst[c + 1] = delta[c];
                delta[c] += value;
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
    int mx = last;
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

template<bool Enabled=Wide> __global__ void wide_suffix(BucketArgs data) {
    if constexpr (Enabled) {
        using Replay=MapReplay<D,F,false,false,false,false>;
        __shared__ typename Replay::Pixels pixels;
        __shared__ SplatData splats[Area];
        Args a=data.raster;
        const int tile=(blockIdx.z*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
        const int tiles=gridDim.x*gridDim.y*gridDim.z;
        bucket_camera_images<D>(a,blockIdx.z);
        const int local=threadIdx.y*Tile+threadIdx.x, x=blockIdx.x*Tile+threadIdx.x,y=blockIdx.y*Tile+threadIdx.y;
        const bool inside=x<a.width && y<a.height;
        const int pixel=y*a.width+x,area=a.width*a.height;
        const auto *offsets=static_cast<const int*>(a.in[Offsets]), *ids=static_cast<const int*>(a.in[Ids]);
        const int begin=offsets[tile],end=tile+1==tiles?a.count:offsets[tile+1];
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
                        if constexpr (PlaneDepth) z=pixel_depth(static_cast<const float3*>(a.in[Plane])[s.id],dx,dy,pixels.ray_z[local]);
                        else if constexpr (Depth) z=static_cast<const float*>(a.in[CenterZ])[s.id];
                        if constexpr (Inv) dot+=pixels.inv[local]*(PlaneDepth?(z>1.e-8f?1.f/z:0.f):1.f/(z+1.e-8f));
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

template<bool Abs>
__global__ void backward(BucketArgs data, int tasks, int tw, int th) {
    using Replay = MapReplay<D, F, Abs, Moments, MaxT, Weight>;
    __shared__ typename Replay::Pixels pixels;
    __shared__ SplatData staged[Warps][32];
    const int lane = threadIdx.x, warp = threadIdx.y, nt = tw * th;
    const auto *offsets = static_cast<const int *>(data.raster.in[Offsets]);
    const auto *ids = static_cast<const int *>(data.raster.in[Ids]);
    for (;;) {
        int work = lane == 0 ? atomicAdd(data.counter, 1) : 0;
        work = __shfl_sync(All, work, 0);
        if (work >= tasks * 4) return;
        const int task = work / 4, region = work % 4, tile = data.tasks[task];
        if (tile < 0) continue;
        Args a = data.raster;
        bucket_camera_images<D>(a, tile / nt);
        const int x0 = (tile % tw) * Tile, y0 = ((tile / tw) % th) * Tile;
        const int tile_begin = offsets[tile], tile_end = tile + 1 == nt * a.cameras ? a.count : offsets[tile + 1];
        const int group = task - tile - tile_begin / BucketSize;
        const int begin = tile_begin + group * BucketSize, end = min(begin + BucketSize, tile_end);
        int last[2] = {-1, -1}, mx = -1;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int local = (region * 2 + p) * 32 + lane, k = (warp * 2 + p) * 32 + lane;
            const int x = x0 + local % Tile, y = y0 + local / Tile;
            if (x >= a.width || y >= a.height) continue;
            last[p] = static_cast<const int *>(a.cache[Last])[y * a.width + x];
            if (last[p] < begin) continue;
            Replay::initialize(a, pixels, k, x, y);
            if (last[p] >= end) {
                const float *src = checkpoint(data, tile_begin / BucketSize + group, local);
                pixels.trans[k] = src[0];
                float suffix = pixels.suffix[k];
                if constexpr (Wide) suffix+=data.wide_suffix[size_t(tile_begin/BucketSize+group)*Area+local];
                else {
                    #pragma unroll
                    for (int c = 0; c < D; ++c) suffix += pixels.colors[c][k] * src[1 + c];
                    if constexpr (Inv) suffix += pixels.inv[k] * src[1 + InvField];
                    if constexpr (Exp) suffix += pixels.expected[k] * src[1 + ExpField];
                    if constexpr (NrmOut) {
                        const float3 g = pixels.normals[k];
                        suffix += dot3(g, {src[1 + NormalField], src[2 + NormalField], src[3 + NormalField]});
                    }
                }
                pixels.suffix[k] = suffix;
                // Initialize's alpha (and normalization) term used final T, as
                // desired for the adjoint of contributions behind this bucket.
            }
            mx = max(mx, last[p]);
        }
        #pragma unroll
        for (int d = 16; d; d >>= 1) mx = max(mx, __shfl_down_sync(All, mx, d));
        mx = __shfl_sync(All, mx, 0);
        if (mx < begin) continue;
        for (int start = min(end - 1, mx); start >= begin; start -= 32) {
            const int count = min(32, start - begin + 1);
            if (lane < count) staged[warp][lane] = load_splat(a, ids[start - lane]);
            __syncwarp();
            for (int j = 0; j < count; ++j) {
                const SplatData s = staged[warp][j];
                const int idx = start - j;
                Replay replay{};
                bool visited = false;
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    if (last[p] < idx) continue;
                    const int local = (region * 2 + p) * 32 + lane, k = (warp * 2 + p) * 32 + lane;
                    replay.visit(a, pixels, s, k, idx, s.xy.x - (x0 + local % Tile + .5f),
                                 s.xy.y - (y0 + local / Tile + .5f));
                    visited = true;
                }
                if (__any_sync(All, visited)) {
                    if constexpr (Candidate) {
                        if (a.absgrad_candidates[s.id]) {
                            warp_add(static_cast<float *>(a.absgrad) + 2 * s.id, replay.absolute.x);
                            warp_add(static_cast<float *>(a.absgrad) + 2 * s.id + 1, replay.absolute.y);
                        }
                    } else replay.flush(a, pixels, s);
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
    const int w = (a.width + 15) / 16, h = (a.height + 15) / 16;
    if (!back) {
        if (data->order) {
            order_tiles<<<1, 1024, 0, stream>>>(static_cast<const int *>(a.in[Offsets]), data->order,
                                               a.count, w * h * a.cameras);
            const auto err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        }
        forward<<<dim3(w, h, a.cameras), dim3(16, 16), 0, stream>>>(*data);
    } else {
        if constexpr (Wide) {
            wide_suffix<<<dim3(w,h,a.cameras),dim3(16,16),0,stream>>>(*data);
            const auto err=cudaGetLastError();
            if (err!=cudaSuccess) return err;
        }
        const int tasks = a.count / BucketSize + w * h * a.cameras;
        const auto status = cudaMemsetAsync(data->counter, 0, sizeof(int), stream);
        if (status != cudaSuccess) return status;
        const int blocks = min(tasks, 512);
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
