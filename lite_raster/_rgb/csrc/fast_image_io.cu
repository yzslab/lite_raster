#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

namespace {

constexpr int threads = 256;

template <bool unpack>
__global__ void transfer_rgb(const __half2* packed_rgb, float* rgb, const float* rgb_grad,
                             __half2* packed_grad, int planes, int width, int height, float scale) {
    const int packed_plane = width * ((height + 1) / 2);
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= planes * packed_plane) return;

    const int plane = pair / packed_plane;
    const int pixel_pair = pair % packed_plane;
    const int row = 2 * (pixel_pair / width);
    const int pixel = (plane * height + row) * width + pixel_pair % width;
    if constexpr (unpack) {
        const float2 values = __half22float2(packed_rgb[pair]);
        rgb[pixel] = values.x;
        if (row + 1 < height) rgb[pixel + width] = values.y;
    } else {
        packed_grad[pair] = __floats2half2_rn(rgb_grad[pixel] * scale,
            row + 1 < height ? rgb_grad[pixel + width] * scale : 0.f);
    }
}

int grid(int batch, int width, int height) {
    return (batch * 3 * width * ((height + 1) / 2) + threads - 1) / threads;
}

}  // namespace

extern "C" int instant_unpack_rgb(const __half2* input, float* output, int batch, int width, int height,
                                  cudaStream_t stream) {
    transfer_rgb<true><<<grid(batch, width, height), threads, 0, stream>>>(
        input, output, nullptr, nullptr, 3 * batch, width, height, 1.f);
    return cudaGetLastError();
}

extern "C" int instant_pack_grad(const float* input, __half2* output, int batch, int width, int height,
                                  float scale, cudaStream_t stream) {
    transfer_rgb<false><<<grid(batch, width, height), threads, 0, stream>>>(
        nullptr, nullptr, input, output, 3 * batch, width, height, scale);
    return cudaGetLastError();
}
