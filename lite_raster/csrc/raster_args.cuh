#pragma once

#ifndef LR_TILE_W
#define LR_TILE_W 16
#endif
#ifndef LR_TILE_H
#define LR_TILE_H 16
#endif

constexpr int TileWidth = LR_TILE_W, TileHeight = LR_TILE_H;
constexpr int TileArea = TileWidth * TileHeight;

enum Feature {
    Inverse = 1, Hard = 2, Expected = 4, Median = 8, Normal = 16, Rade = 32, HardDepth = 64,
    ReturnAlpha = 128, ReturnHardAlpha = 256, ReturnHit = 512, RawNormal = 1024
};
enum ChunkStatistic { MaxTransmittance = 1 << 11, BlendWeight = 1 << 12 };
enum Input { XY, Conic, Opacity, Color, CenterZ, Plane, Normals, Background, K, Offsets, Ids, NInputs };
enum Output { RGB, Alpha, InvZ, HardInvZ, HardAlpha, ExpZ, MedZ, Nrm, HardZ, NOutputs };
enum Cache { Last, LastHard, MedId, NormLength, Trans, HardTrans, Hit, NCache };
struct Args {
    void *in[NInputs], *out[NOutputs], *cache[NCache], *dout[NOutputs], *din[8], *absgrad, *moments;
    const bool *absgrad_candidates;
    int width, height, count;
    float *max_transmittance, *blend_weight;
    int cameras;
};

#ifdef __CUDACC__
// Images are [camera, channel, y, x]. Tile lists and Gaussian IDs already
// index the whole batch, including HIT, candidate masks and statistics.
template<int D>
__device__ __forceinline__ void camera_images(Args &a) {
    if (gridDim.z == 1) return;
    const long long base = static_cast<long long>(blockIdx.z) * a.width * a.height;
    #pragma unroll
    for (int k = 0; k < NOutputs; ++k) {
        const long long offset = base * (k == RGB ? D : k == Nrm ? 3 : 1);
        if (a.out[k]) a.out[k] = static_cast<float *>(a.out[k]) + offset;
        if (a.dout[k]) a.dout[k] = static_cast<float *>(a.dout[k]) + offset;
    }
    #pragma unroll
    for (int k = 0; k < Hit; ++k) {
        // All per-pixel cache entries have four-byte elements.
        if (a.cache[k]) a.cache[k] = static_cast<char *>(a.cache[k]) + 4 * base;
    }
    if (a.in[K]) a.in[K] = static_cast<float *>(a.in[K]) + 9 * blockIdx.z;
    if (a.in[Background]) a.in[Background] = static_cast<float *>(a.in[Background]) + D * blockIdx.z;
    if (a.din[Background]) a.din[Background] = static_cast<float *>(a.din[Background]) + D * blockIdx.z;
}

__device__ inline float3 read_normal(const void *data, int pixel, int area) {
    const float *p = static_cast<const float *>(data) + pixel;
    return {p[0], p[area], p[2 * area]};
}

__device__ inline void write_normal(void *data, int pixel, int area, float3 normal) {
    float *p = static_cast<float *>(data) + pixel;
    p[0] = normal.x;
    p[area] = normal.y;
    p[2 * area] = normal.z;
}

// Match the original FP32 forward's rounding when two plane terms nearly
// cancel. Reversing which product is fused can change inverse-depth gradients.
__device__ __forceinline__ float pixel_depth(float3 plane, float dx, float dy, float ray_z) {
    float slope = __fmaf_rn(plane.x, dx, __fmul_rn(plane.y, dy));
    return __fmul_rn(__fadd_rn(slope, plane.z), ray_z);
}
#endif
