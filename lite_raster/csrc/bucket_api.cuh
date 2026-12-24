#pragma once
#ifndef LITE_RASTER_ALPHA_CAP
#define LITE_RASTER_ALPHA_CAP .999f
#endif
#ifndef BUCKET_FORWARD_STRIPS
#define BUCKET_FORWARD_STRIPS 1
#endif
#include <cstdint>
#include "raster_args.cuh"

constexpr int BucketForwardStrips = BUCKET_FORWARD_STRIPS;
static_assert(BucketForwardStrips == 1 || BucketForwardStrips == 4);
static_assert(BucketForwardStrips == 1 || (TileWidth == 16 && TileHeight == 16));

// A checkpoint stores the state after an internal bucket boundary. The task
// table has one slot per possible bucket. Each backward uses its own counter.
struct BucketArgs {
    Args raster;
    void *states;
    int *tasks;
    void *packed;
    int rows;
    int *order;
    int8_t *state_exponents;
    int *counter;
    float *wide_suffix;
};

#ifdef __CUDACC__
template<int D>
__device__ __forceinline__ void bucket_camera_images(Args &a, int camera) {
    const long long base = static_cast<long long>(camera) * a.width * a.height;
    #pragma unroll
    for (int k = 0; k < NOutputs; ++k) {
        const long long offset = base * (k == RGB ? D : k == Nrm ? 3 : 1);
        if (a.out[k]) a.out[k] = static_cast<float *>(a.out[k]) + offset;
        if (a.dout[k]) a.dout[k] = static_cast<float *>(a.dout[k]) + offset;
    }
    #pragma unroll
    for (int k = 0; k < Hit; ++k)
        if (a.cache[k]) a.cache[k] = static_cast<char *>(a.cache[k]) + 4 * base;
    if (a.in[K]) a.in[K] = static_cast<float *>(a.in[K]) + 9 * camera;
    if (a.in[Background]) a.in[Background] = static_cast<float *>(a.in[Background]) + D * camera;
    if (a.din[Background]) a.din[Background] = static_cast<float *>(a.din[Background]) + D * camera;
}
#endif
