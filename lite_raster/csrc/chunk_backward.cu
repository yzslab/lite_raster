// FP32 backward using 8x4 pixel chunks within each tile. The last contributor
// and transmittance allow back-to-front replay without per-splat checkpoints.
#include <cuda/atomic>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include <type_traits>
#include "raster_args.cuh"

namespace {
constexpr unsigned All = 0xffffffffu;
constexpr int Batch = 32;
constexpr int ChunksAcross = TileWidth / 8, Chunks = TileArea / 32;
constexpr int Warps = 4;
#ifndef LITE_RASTER_REPRODUCIBLE
constexpr int ImageFlags = FLAGS & ~(MaxTransmittance | BlendWeight);
#endif

#include "raster_replay.cuh"

template<int N, int Delta>
__device__ __forceinline__ float reduce_moment_fields(const float (&values)[N], int lane) {
    if constexpr (Delta == 1) {
        static_assert(N == 1);
        const float other = __shfl_xor_sync(All, values[0], 1);
        return lane & 1 ? __fadd_rn(other, values[0]) : __fadd_rn(values[0], other);
    } else {
        const bool upper = (lane & Delta) != 0;
        float merged[N / 2];
        #pragma unroll
        for (int j = 0; j < N / 2; ++j) {
            const float own = upper ? values[j + N / 2] : values[j];
            const float sent = upper ? values[j] : values[j + N / 2];
            const float other = __shfl_xor_sync(All, sent, Delta);
            // Match the existing shfl_down tree, including its operand order.
            merged[j] = upper ? __fadd_rn(other, own) : __fadd_rn(own, other);
        }
        return reduce_moment_fields<N / 2, Delta / 2>(merged, lane);
    }
}

#ifdef LITE_RASTER_REPRODUCIBLE
struct Reduction {
    const int *slots;
    const int64_t *ends;
    float *partials;
    int rows;
    uint8_t *written;
};

template <bool Moments>
constexpr int partial_stride = Moments ? 16 : 12;
#endif

template <typename Pixels> struct Tile {
    Pixels pixels;
    int last[TileArea], last_chunk[Chunks], ticket[Chunks];
    unsigned hits[Chunks];
    SplatData splats[Batch];
};

// A convex quadratic attains its minimum in the box at its center (if inside)
// or on an edge. For an outside center only the separating edges need testing.
__device__ bool intersects(const SplatData &s, float opacity_bound, float x, float y) {
    float x1 = s.xy.x - x, x0 = x1 - 7.f, y1 = s.xy.y - y, y0 = y1 - 3.f;
    float dx = fmaxf(x0, fminf(x1, 0.f)), dy = fmaxf(y0, fminf(y1, 0.f));
    if (dx == 0.f && dy == 0.f)
        return true;
    float3 q = s.q;
    if (!(q.x > 0.f && q.z > 0.f && fmaf(q.x, q.z, -q.y * q.y) > 2.e-6f * q.x * q.z))
        return true;
    float lower = CUDART_INF_F;
    if (dx != 0.f)
        lower = sigma_at(q, dx, fmaxf(y0, fminf(y1, -q.y * dx / q.z)));
    if (dy != 0.f)
        lower = fminf(lower, sigma_at(q, fmaxf(x0, fminf(x1, -q.y * dy / q.x)), dy));
    float mx = fmaxf(fabsf(x0), fabsf(x1)), my = fmaxf(fabsf(y0), fabsf(y1));
    float slack = 2.e-5f * (1.f + q.x * mx * mx + 2.f * fabsf(q.y) * mx * my + q.z * my * my);
    return !(lower > slack && opacity_bound * __expf(slack - lower) < .99999f / 255.f);
}

template <bool Abs, bool Moments, bool MaxT, bool Weight> struct RgbReplay {
    static constexpr bool hard = false;
    struct Pixels {
        float trans[256], suffix[256], upstream[3][256];
    };

    static __device__ int initialize(const Args &a, Pixels &tile, int slot, int x, int y) {
        const int area = a.width * a.height;
        const float *bg = static_cast<const float *>(a.in[Background]);
        int k = y * a.width + x;
        int last = static_cast<const int *>(a.cache[Last])[k];
        float t = static_cast<const float *>(a.cache[Trans])[k], suffix = 0.f;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            float v = static_cast<const float *>(a.dout[RGB])[c * area + k];
            tile.upstream[c][slot] = v;
            suffix += t * v * bg[c];
        }
        tile.trans[slot] = t;
        tile.suffix[slot] = suffix;
        return last;
    }

    // Weighted constant, first and quadratic terms. With Moments, the two first
    // terms hold the actual center gradient, reused for both output buffers.
    float scalars[6] = {};
    float color[3] = {}, abs_x = 0.f, abs_y = 0.f;
    float xx = 0.f, xy_cross = 0.f, yy = 0.f;
    static constexpr bool parallel_moments = Moments && !MaxT && !Weight;
    using SampleCounter = std::conditional_t<parallel_moments, unsigned, float>;
    SampleCounter samples = 0;

    __device__ float sample_total() const {
#if __CUDA_ARCH__ >= 800
        if constexpr (parallel_moments)
            return float(__reduce_add_sync(All, unsigned(samples)));
#endif
        return warp_sum(float(samples));
    }
    BlendStats<MaxT, Weight> blend_stats;

    __device__ void visit(const Args &, Pixels &tile, const SplatData &s, int k, int idx, float dx, float dy) {
        float sigma = sigma_at(s.q, dx, dy);
        float fall = __expf(-sigma), raw = s.opacity * fall, alpha = fminf(.999f, raw);
        if (sigma >= 0.f && alpha >= 1.f / 255.f) {
            float ra = 1.f / (1.f - alpha), t = tile.trans[k] * ra, w = t * alpha;
            blend_stats.visit(t, w);
            float vx = tile.upstream[0][k], vy = tile.upstream[1][k],
                  vz = tile.upstream[2][k];
            float dot = fmaf(vz, s.rgb.z, fmaf(vy, s.rgb.y, vx * s.rgb.x));
            float suffix = tile.suffix[k];
            tile.trans[k] = t;
            tile.suffix[k] = fmaf(w, dot, suffix);
            color[0] += w * vx;
            color[1] += w * vy;
            color[2] += w * vz;
            if (raw <= .999f) {
                float d = fall * (t * dot - suffix * ra);
                scalars[0] += d;
                if constexpr (!Moments) {
                    scalars[1] += d * dx;
                    scalars[2] += d * dy;
                }
                scalars[3] += (d * dx) * dx;
                scalars[4] += (d * dx) * dy;
                scalars[5] += (d * dy) * dy;
                if constexpr (Abs || Moments) {
                    float ds = -s.opacity * d;
                    float gx = ds * (s.q.x * dx + s.q.y * dy);
                    float gy = ds * (s.q.y * dx + s.q.z * dy);
                    if constexpr (Abs) {
                        abs_x += fabsf(gx);
                        abs_y += fabsf(gy);
                    }
                    if constexpr (Moments) {
                        // These first moments are also the ordinary center gradient.
                        scalars[1] += gx;
                        scalars[2] += gy;
                        xx += gx * gx;
                        xy_cross += gx * gy;
                        yy += gy * gy;
                    }
                }
            }
            // A clamped alpha has zero center derivative but still contributed.
            if constexpr (Moments)
                samples += SampleCounter(1);
        }
    }

    __device__ void flush_parallel(const Args &a, const SplatData &s
#ifdef LITE_RASTER_REPRODUCIBLE
                                   , float *partials, uint8_t *written
#endif
    ) {
        int lane = threadIdx.x;
        const int field = lane / 2;
        // Each even lane reduces one field using the original FP32 sum order.
        const float values[16] = {scalars[1], scalars[2], scalars[3], scalars[4], scalars[5], scalars[0],
                                  color[0], color[1], color[2], abs_x, abs_y, xx, xy_cross, yy, 0.f, 0.f};
        float value = reduce_moment_fields<16, 16>(values, lane);
        const float count = sample_total();
        if (lane & 1)
            return;
        if (field == 14)
            value = count;

        // The former lane-zero multiplier still runs after the exact same sum.
        const float sign = -s.opacity;
        if (field == 2 || field == 4)
            value = .5f * sign * value;
        if (field == 3)
            value = sign * value;
#ifdef LITE_RASTER_REPRODUCIBLE
        float *partial = partials + size_t(s.id) * partial_stride<true>;
        if (field < 9 || Abs)
            partial[field] = value;
        else if (field >= 11)
            partial[field - 2] = value;
        if (lane == 0)
            written[s.id] = 1;
#else
        if (field < 2) {
            atomicAdd(static_cast<float *>(a.din[XY]) + 2 * s.id + field, value);
            atomicAdd(static_cast<float *>(a.moments) + 6 * s.id + field, value);
        } else if (field < 5) {
            atomicAdd(static_cast<float *>(a.din[Conic]) + 3 * s.id + field - 2, value);
        } else if (field == 5) {
            atomicAdd(static_cast<float *>(a.din[Opacity]) + s.id, value);
        } else if (field < 9) {
            atomicAdd(static_cast<float *>(a.din[Color]) + 3 * s.id + field - 6, value);
        } else if (field < 11) {
            if constexpr (Abs)
                atomicAdd(static_cast<float *>(a.absgrad) + 2 * s.id + field - 9, value);
        } else if (field < 15) {
            atomicAdd(static_cast<float *>(a.moments) + 6 * s.id + field - 9, value);
        }
#endif
    }

    __device__ void flush(const Args &a, const Pixels &, const SplatData &s
#ifdef LITE_RASTER_REPRODUCIBLE
                          , float *partials, uint8_t *written
#endif
    ) {
        blend_stats.flush(a, s.id);
        if constexpr (parallel_moments) {
            flush_parallel(a, s
#ifdef LITE_RASTER_REPRODUCIBLE
                           , partials, written
#endif
            );
            return;
        }
        float count = 0.f;
        int lane = threadIdx.x;
#pragma unroll
        for (int j = 0; j < 6; ++j)
            scalars[j] = warp_sum(scalars[j]);
#pragma unroll
        for (int j = 0; j < 3; ++j)
            color[j] = warp_sum(color[j]);
        if constexpr (Abs) {
            abs_x = warp_sum(abs_x);
            abs_y = warp_sum(abs_y);
        }
        if constexpr (Moments) {
            xx = warp_sum(xx);
            xy_cross = warp_sum(xy_cross);
            yy = warp_sum(yy);
            count = sample_total();
        }
        if (lane == 0) {
#ifdef LITE_RASTER_REPRODUCIBLE
            // Every slot starts on a 16-byte boundary. Only lane zero writes.
            auto *partial = reinterpret_cast<float4 *>(partials + size_t(s.id) * partial_stride<Moments>);
            float sign = -s.opacity;
            float gx = Moments ? scalars[1] : sign * (s.q.x * scalars[1] + s.q.y * scalars[2]);
            float gy = Moments ? scalars[2] : sign * (s.q.y * scalars[1] + s.q.z * scalars[2]);
            partial[0] = make_float4(gx, gy, .5f * sign * scalars[3], sign * scalars[4]);
            partial[1] = make_float4(.5f * sign * scalars[5], scalars[0], color[0], color[1]);
            if constexpr (Abs && Moments) {
                partial[2] = make_float4(color[2], abs_x, abs_y, xx);
                partial[3] = make_float4(xy_cross, yy, count, 0.f);
            } else if constexpr (Moments) {
                partial[2] = make_float4(color[2], xx, xy_cross, yy);
                partial[3].x = count;
            } else if constexpr (Abs) {
                partial[2] = make_float4(color[2], abs_x, abs_y, 0.f);
            } else {
                partial[2].x = color[2];
            }
            written[s.id] = 1;
#else
            float *xy = static_cast<float *>(a.din[XY]) + 2 * s.id;
            float *conic = static_cast<float *>(a.din[Conic]) + 3 * s.id;
            float *rgb = static_cast<float *>(a.din[Color]) + 3 * s.id;
            float sign = -s.opacity;
            if constexpr (Moments) {
                float *stats = static_cast<float *>(a.moments) + 6 * s.id;
                atomicAdd(xy, scalars[1]);
                atomicAdd(xy + 1, scalars[2]);
                atomicAdd(stats, scalars[1]);
                atomicAdd(stats + 1, scalars[2]);
                atomicAdd(stats + 2, xx);
                atomicAdd(stats + 3, xy_cross);
                atomicAdd(stats + 4, yy);
                atomicAdd(stats + 5, count);
            } else {
                atomicAdd(xy, sign * (s.q.x * scalars[1] + s.q.y * scalars[2]));
                atomicAdd(xy + 1, sign * (s.q.y * scalars[1] + s.q.z * scalars[2]));
            }
            atomicAdd(conic, .5f * sign * scalars[3]);
            atomicAdd(conic + 1, sign * scalars[4]);
            atomicAdd(conic + 2, .5f * sign * scalars[5]);
            atomicAdd(static_cast<float *>(a.din[Opacity]) + s.id, scalars[0]);
#pragma unroll
            for (int c = 0; c < 3; ++c)
                atomicAdd(rgb + c, color[c]);
            if constexpr (Abs) {
                atomicAdd(static_cast<float *>(a.absgrad) + 2 * s.id, abs_x);
                atomicAdd(static_cast<float *>(a.absgrad) + 2 * s.id + 1, abs_y);
            }
#endif
        }
    }
};

#include "chunk_maps.cuh"

template <typename Replay, bool Ordered = false>
__device__ __forceinline__ void backward_tile(Args a
#ifdef LITE_RASTER_REPRODUCIBLE
                                             , Reduction reduction
#endif
                                             , const int* order = nullptr
) {
    camera_images<CHANNELS>(a);
    __shared__ Tile<typename Replay::Pixels> tile;
    int lane = threadIdx.x, warp = threadIdx.y;
    int x0 = blockIdx.x * TileWidth, y0 = blockIdx.y * TileHeight;
    int tile_index = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    if constexpr (Ordered) {
        const int tw = (a.width - 1) / TileWidth + 1;
        tile_index = order[blockIdx.x];
        x0 = (tile_index % tw) * TileWidth;
        y0 = (tile_index / tw) * TileHeight;
    }
    int begin = static_cast<const int *>(a.in[Offsets])[tile_index];
    for (int chunk = warp; chunk < Chunks; chunk += Warps) {
        int slot = chunk * 32 + lane;
        int x = x0 + (chunk % ChunksAcross) * 8 + lane % 8, y = y0 + (chunk / ChunksAcross) * 4 + lane / 8;
        int last = -1;
        if (x < a.width && y < a.height) {
            last = Replay::initialize(a, tile.pixels, slot, x, y);
        }
        tile.last[slot] = last;
        for (int shift = 16; shift > 0; shift >>= 1)
            last = max(last, __shfl_down_sync(All, last, shift));
        if (lane == 0)
            tile.last_chunk[chunk] = last;
    }
    __syncthreads();
    int end = -1;
#pragma unroll
    for (int chunk = 0; chunk < Chunks; ++chunk)
        end = max(end, tile.last_chunk[chunk]);
    for (int start = end; start >= begin; start -= Batch) {
        if (warp == 0 && start - lane >= begin) {
            int g = static_cast<const int *>(a.in[Ids])[start - lane];
            SplatData &s = tile.splats[lane];
#ifdef LITE_RASTER_REPRODUCIBLE
            // RGB staging only needs the projected row while loading geometry.
            s.id = reduction.slots[start - lane];
#else
            s.id = g;
#endif
            s.xy = static_cast<const float2 *>(a.in[XY])[g];
            s.q = static_cast<const float3 *>(a.in[Conic])[g];
            s.opacity = static_cast<const float *>(a.in[Opacity])[g];
            if constexpr (CHANNELS == 3)
                s.rgb = static_cast<const float3 *>(a.in[Color])[g];
        }
        __syncthreads();
        for (int chunk = warp; chunk < Chunks; chunk += Warps) {
            bool hit = start - lane >= begin && start - lane <= tile.last_chunk[chunk];
            if (hit) {
                const SplatData &s = tile.splats[lane];
                // Hard blending ignores the learned opacity.
                const float opacity_bound = Replay::hard ? fmaxf(1.f, s.opacity) : s.opacity;
                hit = intersects(s, opacity_bound, x0 + .5f + (chunk % ChunksAcross) * 8,
                                 y0 + .5f + (chunk / ChunksAcross) * 4);
            }
            unsigned hits = __ballot_sync(All, hit);
            if (lane == 0) {
                tile.hits[chunk] = hits;
                tile.ticket[chunk] = 0;
            }
        }
        __syncthreads();
        for (int i = warp; i < min(Batch, start - begin + 1); i += Warps) {
            SplatData s = tile.splats[i];
            Replay replay{};
            bool visited = false;
            for (int chunk = 0; chunk < Chunks; ++chunk) {
                unsigned hits = tile.hits[chunk];
                if (!(hits & (1u << i)))
                    continue;
                visited = true;
                // Earlier set bits refer to earlier splats in reverse replay.
                // Release/acquire plus the warp barriers publish all 32 pixels.
                int predecessor = 32 - __clz(hits & ((1u << i) - 1));
                cuda::atomic_ref<int, cuda::thread_scope_block> ticket(tile.ticket[chunk]);
                if (lane == 0)
                    while (ticket.load(cuda::memory_order_acquire) != predecessor) {
                    }
                __syncwarp();
                int k = 32 * chunk + lane;
                if (start - i <= tile.last[k]) {
                    float dx = s.xy.x - (x0 + (chunk % ChunksAcross) * 8 + lane % 8 + .5f);
                    float dy = s.xy.y - (y0 + (chunk / ChunksAcross) * 4 + lane / 8 + .5f);
                    replay.visit(a, tile.pixels, s, k, start - i, dx, dy);
                }
                __syncwarp();
                if (lane == 0)
                    ticket.store(i + 1, cuda::memory_order_release);
            }
            if (!visited)
                continue;
            replay.flush(a, tile.pixels, s
#ifdef LITE_RASTER_REPRODUCIBLE
                         , reduction.partials, reduction.written
#endif
            );
        }
        __syncthreads();
    }
}

template <typename Replay>
__global__ void backward(Args a
#ifdef LITE_RASTER_REPRODUCIBLE
                         , Reduction reduction
#endif
) {
    backward_tile<Replay>(a
#ifdef LITE_RASTER_REPRODUCIBLE
                          , reduction
#endif
    );
}

#if CHANNELS == 3 && FLAGS == 0 && LR_TILE_W == 16 && LR_TILE_H == 16 && !defined(LITE_RASTER_REPRODUCIBLE)
template<bool Abs>
__global__ void backward_ordered(Args args, const int* order) {
    backward_tile<RgbReplay<Abs, false, false, false>, true>(args, order);
}
#endif

#ifdef LITE_RASTER_CHUNK_MOMENT_MIN_BLOCKS
template <typename Replay> constexpr bool moment_launch_bounds = false;
template <bool Abs, bool Moments, bool MaxT, bool Weight>
constexpr bool moment_launch_bounds<RgbReplay<Abs, Moments, MaxT, Weight>> = Moments && !MaxT && !Weight;

template <typename Replay>
__global__ __launch_bounds__(128, LITE_RASTER_CHUNK_MOMENT_MIN_BLOCKS) void backward_moments(Args a
#ifdef LITE_RASTER_REPRODUCIBLE
                                                                           , Reduction reduction
#endif
) {
    backward_tile<Replay>(a
#ifdef LITE_RASTER_REPRODUCIBLE
                          , reduction
#endif
    );
}
#endif

template <typename Replay>
void launch_backward(const Args &a, dim3 grid, cudaStream_t stream
#ifdef LITE_RASTER_REPRODUCIBLE
                     , Reduction reduction
#endif
) {
#ifdef LITE_RASTER_CHUNK_MOMENT_MIN_BLOCKS
    // The tighter register budget accelerates moment replay only.
    if constexpr (moment_launch_bounds<Replay>) {
        backward_moments<Replay><<<grid, dim3(32, Warps), 0, stream>>>(a
#ifdef LITE_RASTER_REPRODUCIBLE
                                                                      , reduction
#endif
        );
    } else
#endif
    {
        backward<Replay><<<grid, dim3(32, Warps), 0, stream>>>(a
#ifdef LITE_RASTER_REPRODUCIBLE
                                                              , reduction
#endif
        );
    }
}

#ifdef LITE_RASTER_REPRODUCIBLE
template <bool Abs, bool Moments>
__global__ void reduce_rows(Args a, Reduction reduction) {
    int row = blockIdx.x * (blockDim.x / 16) + threadIdx.x / 16;
    int field = threadIdx.x % 16;
    if (row >= reduction.rows || field >= 9 + 2 * Abs + 4 * Moments)
        return;
    int begin = row ? int(reduction.ends[row - 1]) : 0;
    int end = int(reduction.ends[row]);
    if (end == begin)
        return;
    float sum = 0.f;
    // Keep the old FP32 addition order, including positive zero for unwritten slots.
    for (int slot = begin; slot < end; ++slot)
        sum = __fadd_rn(sum, reduction.written[slot]
            ? reduction.partials[size_t(slot) * partial_stride<Moments> + field] : 0.f);
    if (field < 2) {
        static_cast<float *>(a.din[XY])[2 * row + field] = sum;
        if constexpr (Moments)
            static_cast<float *>(a.moments)[6 * row + field] = sum;
    } else if (field < 5) {
        static_cast<float *>(a.din[Conic])[3 * row + field - 2] = sum;
    } else if (field == 5) {
        static_cast<float *>(a.din[Opacity])[row] = sum;
    } else if (field < 9) {
        static_cast<float *>(a.din[Color])[3 * row + field - 6] = sum;
    } else if (Abs && field < 11) {
        static_cast<float *>(a.absgrad)[2 * row + field - 9] = sum;
    } else if constexpr (Moments) {
        static_cast<float *>(a.moments)[6 * row + field - (9 + 2 * Abs) + 2] = sum;
    }
}

template <bool Abs, bool Moments>
void launch_reduction(const Args &a, Reduction reduction, cudaStream_t stream) {
    dim3 grid((a.width + TileWidth - 1) / TileWidth, (a.height + TileHeight - 1) / TileHeight, a.cameras);
    launch_backward<RgbReplay<Abs, Moments, false, false>>(a, grid, stream, reduction);
    reduce_rows<Abs, Moments><<<(reduction.rows + 15) / 16, 256, 0, stream>>>(a, reduction);
}
} // namespace

extern "C" int launch_reproducible(const Args *a, const int *slots, const int64_t *ends, float *partials,
                                   int rows, cudaStream_t stream) {
    if (!rows || !a->count)
        return cudaSuccess;
    const size_t elements = size_t(a->count) * (a->moments ? partial_stride<true> : partial_stride<false>);
    // Each lane-zero writer owns its slot. Stream order publishes the flag and value to reduce_rows.
    auto *written = reinterpret_cast<uint8_t *>(partials + elements);
    cudaError_t error = cudaMemsetAsync(written, 0, a->count, stream);
    if (error != cudaSuccess)
        return error;
    Reduction reduction{slots, ends, partials, rows, written};
    if (a->moments) {
        if (a->absgrad)
            launch_reduction<true, true>(*a, reduction, stream);
        else
            launch_reduction<false, true>(*a, reduction, stream);
    } else if (a->absgrad) {
        launch_reduction<true, false>(*a, reduction, stream);
    } else {
        launch_reduction<false, false>(*a, reduction, stream);
    }
    return cudaGetLastError();
}
#else
template <bool Abs, bool Moments, bool MaxT = (FLAGS & MaxTransmittance) != 0,
          bool Weight = (FLAGS & BlendWeight) != 0>
using Replay = std::conditional_t<CHANNELS == 3 && ImageFlags == 0, RgbReplay<Abs, Moments, MaxT, Weight>,
                                  MapReplay<CHANNELS, ImageFlags, Abs, Moments, MaxT, Weight, TileArea>>;

template <bool Moments> void launch_chunks(const Args *a, cudaStream_t stream) {
    dim3 grid((a->width + TileWidth - 1) / TileWidth, (a->height + TileHeight - 1) / TileHeight, a->cameras);
    if (a->absgrad)
        launch_backward<Replay<true, Moments>>(*a, grid, stream);
    else
        launch_backward<Replay<false, Moments>>(*a, grid, stream);
}
// The background sees the final transmittance, even on empty tiles.
__global__ void background_backward(Args a) {
    camera_images<CHANNELS>(a);
    const int area = a.width * a.height, c = blockIdx.y;
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    float grad = pixel < area ? static_cast<const float *>(a.cache[Trans])[pixel] *
                                static_cast<const float *>(a.dout[RGB])[c * area + pixel] : 0.f;
    grad = warp_sum(grad);
    if ((threadIdx.x & 31) == 0)
        atomicAdd(static_cast<float *>(a.din[Background]) + c, grad);
}
} // namespace

extern "C" int launch(const Args *a, cudaStream_t stream, bool backward_pass) {
    if (!backward_pass)
        return cudaErrorInvalidValue;
    if (a->moments)
        launch_chunks<true>(a, stream);
    else
        launch_chunks<false>(a, stream);
    if constexpr (CHANNELS > 0) {
        if (a->din[Background]) {
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess)
                return err;
            const int blocks = (a->width * a->height + 255) / 256;
            background_backward<<<dim3(blocks, CHANNELS, a->cameras), 256, 0, stream>>>(*a);
        }
    }
    return cudaGetLastError();
}

#if CHANNELS == 3 && FLAGS == 0 && LR_TILE_W == 16 && LR_TILE_H == 16
extern "C" int chunk_rgb_ordered(const Args* args, const int* order, int tiles, cudaStream_t stream) {
    const dim3 threads(32, Warps);
    if (args->absgrad)
        backward_ordered<true><<<tiles, threads, 0, stream>>>(*args, order);
    else
        backward_ordered<false><<<tiles, threads, 0, stream>>>(*args, order);
    return cudaGetLastError();
}
#endif
#endif
