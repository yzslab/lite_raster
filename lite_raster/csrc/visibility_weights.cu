#include <cuda_runtime.h>
#include <cstdint>

#ifndef LR_TILE_W
#define LR_TILE_W 16
#endif
#ifndef LR_TILE_H
#define LR_TILE_H 16
#endif

namespace {
constexpr unsigned Warp = 0xffffffffu;
constexpr int Threads = LR_TILE_W * LR_TILE_H;

struct Row {
    float2 center;
    float3 conic;
    float opacity;
    int id;
};

__device__ __forceinline__ float sum_warp(float value) {
    for (int offset = 16; offset; offset /= 2) {
        value += __shfl_down_sync(Warp, value, offset);
    }
    return value;
}

template<bool CountHits, bool SharedOpacity>
__global__ void accumulate(const float2 *__restrict__ centers, const float3 *__restrict__ conics,
                           const float *__restrict__ opacity, const int *__restrict__ offsets,
                           const int *__restrict__ ids, const float *__restrict__ pixel_weights,
                           const bool *__restrict__ masks, float *__restrict__ result, int *__restrict__ hits,
                           int width, int height, int rows, int tile_cols, int intersections) {
    const int view = blockIdx.y;
    const int tile = blockIdx.x;
    const int offset = view * gridDim.x + tile;
    if (masks && !masks[offset]) return;
    const int first = offsets[offset];
    const int last = offset + 1 == gridDim.x * gridDim.y ? intersections : offsets[offset + 1];
    if (first == last) return;

    const int thread = threadIdx.x;
    const int x = (tile % tile_cols) * LR_TILE_W + thread % LR_TILE_W;
    const int y = (tile / tile_cols) * LR_TILE_H + thread / LR_TILE_W;
    const float px = x + .5f;
    const float py = y + .5f;
    bool active = x < width && y < height;
    float weight = 0.f;
    if (active) weight = pixel_weights[(int64_t(view) * height + y) * width + x];
    if constexpr (!CountHits) active &= weight != 0.f;
    float transmittance = 1.f;

    __shared__ Row splats[Threads];
    for (int start = first; start < last;) {
        if (__syncthreads_count(active) == 0) return;
        const int count = min(Threads, last - start);
        if (thread < count) {
            const int id = ids[start + thread];
            splats[thread] = {centers[id], conics[id], opacity[SharedOpacity ? id - view * rows : id], id};
        }
        __syncthreads();

        for (int j = 0; j < count; ++j) {
            const Row splat = splats[j];
            float weighted = 0.f;
            bool hit = false;
            if (active) {
                const float dx = splat.center.x - px;
                const float dy = splat.center.y - py;
                const float sigma = .5f * (splat.conic.x * dx * dx + splat.conic.z * dy * dy)
                                    + splat.conic.y * dx * dy;
                const float alpha = fminf(.999f, splat.opacity * __expf(-sigma));
                if (sigma >= 0.f && alpha >= 1.f / 255.f) {
                    const float next = transmittance * (1.f - alpha);
                    active = next > 1.e-4f;
                    if (active) {
                        weighted = weight * (alpha * transmittance);
                        hit = true;
                        transmittance = next;
                    }
                }
            }

            if (__all_sync(Warp, !active)) break;
            const unsigned contributors = __ballot_sync(Warp, hit);
            if (contributors) {
                const float sum = sum_warp(weighted);
                if ((thread & 31) == 0) {
                    atomicAdd(result + splat.id, sum);
                    if constexpr (CountHits) atomicAdd(hits + splat.id, __popc(contributors));
                }
            }
        }
        start += count;
    }
}
}

extern "C" int visibility_weights(const float2 *centers, const float3 *conics, const float *opacity,
                                   const int *offsets, const int *ids, const float *pixel_weights,
                                   const bool *masks, float *result, int *hits, int width, int height,
                                   int rows, int cameras, int tile_cols, int intersections,
                                   bool shared_opacity, cudaStream_t stream) {
    const dim3 grid(tile_cols * ((height - 1) / LR_TILE_H + 1), cameras);
    const auto kernel = hits ? (shared_opacity ? accumulate<true, true> : accumulate<true, false>)
                             : (shared_opacity ? accumulate<false, true> : accumulate<false, false>);
    kernel<<<grid, Threads, 0, stream>>>(centers, conics, opacity, offsets, ids, pixel_weights, masks,
                                       result, hits, width, height, rows, tile_cols, intersections);
    return cudaGetLastError();
}
