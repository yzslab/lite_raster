#include <cuda_runtime.h>
#include "raster_args.cuh"

__global__ void rgb_removal_kernel(const float2* centers, const float3* conics, const float* opacities,
                                  const float3* colors, const int* offsets, const int* ids,
                                  const float* image, const long long* rows, float* scores,
                                  int width, int height, int pairs, int phase, int n) {
    const int x = 4 * (blockIdx.x * blockDim.x + threadIdx.x) + (phase & 3);
    const int y = 4 * (blockIdx.y * blockDim.y + threadIdx.y) + (phase >> 2);
    if (x >= width || y >= height)
        return;

    const int tiles_x = (width + TileWidth - 1) / TileWidth;
    const int tiles = tiles_x * ((height + TileHeight - 1) / TileHeight);
    const int tile = blockIdx.z * tiles + (y / TileHeight) * tiles_x + x / TileWidth;
    image += static_cast<long long>(blockIdx.z) * 3 * width * height;
    const int end = tile + 1 == gridDim.z * tiles ? pairs : offsets[tile + 1];
    const int pixel = y * width + x;
    const int area = width * height;
    float3 remaining{image[pixel], image[pixel + area], image[pixel + 2 * area]};
    float transmission = 1;
    for (int i = offsets[tile]; i < end; ++i) {
        const int g = ids[i];
        const float dx = centers[g].x - (x + .5f);
        const float dy = centers[g].y - (y + .5f);
        const float3 conic = conics[g];
        const float sigma = .5f * (conic.x * dx * dx + conic.z * dy * dy) + conic.y * dx * dy;
        if (sigma < 0)
            continue;
        const float alpha = fminf(.999f, opacities[g] * __expf(-sigma));
        if (alpha < 1.f / 255)
            continue;
        const float next = transmission * (1 - alpha);
        if (next <= 1e-4f)
            break;

        // Remove this Gaussian and composite the remaining layers through its former opacity.
        const float3 rgb = colors[g];
        const float factor = alpha / (1 - alpha);
        const float3 delta{factor * (transmission * rgb.x - remaining.x),
                           factor * (transmission * rgb.y - remaining.y),
                           factor * (transmission * rgb.z - remaining.z)};
        const float energy = delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
        // Reserve score zero for Gaussians that did not contribute to any sampled pixel.
        const int row = g - blockIdx.z * n;
        atomicAdd(scores + (rows ? rows[row] : row), fmaxf(energy, 1e-12f));
        const float weight = alpha * transmission;
        remaining.x -= weight * rgb.x;
        remaining.y -= weight * rgb.y;
        remaining.z -= weight * rgb.z;
        transmission = next;
    }
}

extern "C" int rgb_removal(const float2* centers, const float3* conics, const float* opacities,
                           const float3* colors, const int* offsets, const int* ids, const float* image,
                           const long long* rows, float* scores, int width, int height, int pairs,
                           int phase, int cameras, int n, cudaStream_t stream) {
    const dim3 block(8, 8), grid((width + 31) / 32, (height + 31) / 32, cameras);
    rgb_removal_kernel<<<grid, block, 0, stream>>>(centers, conics, opacities, colors, offsets, ids, image,
                                                 rows, scores, width, height, pairs, phase, n);
    return cudaGetLastError();
}
