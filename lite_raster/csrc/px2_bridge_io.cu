#include "px2_bridge.h"

namespace lite_raster::px2 {
namespace {

constexpr int Threads = 256;

__global__ void make_ranges(const int* offsets, uint2* ranges, int cameras, int tw, int th, int source_th,
                            int source_tile_height, int length) {
    const int tile = blockIdx.x * blockDim.x + threadIdx.x;
    if (tile >= cameras * tw * th) return;
    const int camera = tile / (tw * th);
    const int row = tile / tw % th;
    const int source = (camera * source_th + row / (source_tile_height / kTileH)) * tw + tile % tw;
    ranges[tile] = make_uint2(offsets[source], source + 1 == cameras * tw * source_th ? length : offsets[source + 1]);
}

__global__ void pack(const float* rgb, const float* alpha, const float* maximum, __half2* rgb_packed,
                     __half2* alpha_packed, float* inverse_scale, int cameras, int w, int h) {
    const int plane = w * px2_rows(h);
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= cameras * plane) return;
    const float peak = *maximum;
    const int exponent = peak > 0.f && isfinite(peak) ? max(-64, min(64, -ilogbf(peak) - 2)) : 0;
    const float scale = scalbnf(1.f, exponent);
    if (pixel == 0) *inverse_scale = scalbnf(1.f, -exponent);
    const int cam = pixel / plane, pair = pixel % plane;
    const int y = 2 * (pair / w), p0 = y * w + pair % w, area = w * h;
    const bool odd = y + 1 < h;
    for (int c = 0; c < 3; ++c) {
        const float* src = rgb ? rgb + (cam * 3 + c) * area + p0 : nullptr;
        rgb_packed[(cam * 3 + c) * plane + pair] =
            src ? __floats2half2_rn(src[0] * scale, odd ? src[w] * scale : 0.f) : __float2half2_rn(0.f);
    }
    if (alpha) {
        const float* src = alpha + cam * area + p0;
        alpha_packed[pixel] = __floats2half2_rn(src[0] * scale, odd ? src[w] * scale : 0.f);
    }
}

}  // namespace

int offsets_to_ranges(const int* offsets, uint2* ranges, int cameras, int tw, int th, int source_th,
                      int source_tile_height, int length, cudaStream_t stream) {
    const int blocks = (cameras * tw * th - 1) / Threads + 1;
    make_ranges<<<blocks, Threads, 0, stream>>>(offsets, ranges, cameras, tw, th, source_th, source_tile_height, length);
    return cudaGetLastError();
}

int pack_adjoint(const float* rgb, const float* alpha, const float* maximum, __half2* rgb_packed,
                 __half2* alpha_packed, float* inverse_scale, int cameras, int width, int height, cudaStream_t stream) {
    const int blocks = (cameras * width * px2_rows(height) - 1) / Threads + 1;
    pack<<<blocks, Threads, 0, stream>>>(rgb, alpha, maximum, rgb_packed, alpha_packed,
                                        inverse_scale, cameras, width, height);
    return cudaGetLastError();
}

}  // namespace lite_raster::px2
