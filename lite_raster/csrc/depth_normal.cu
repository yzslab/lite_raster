#include <cuda_runtime.h>

namespace {

constexpr int block_size = 256;
constexpr float normal_eps = 1e-12f;

__device__ float3 scale(float3 v, float k) {
    return make_float3(v.x * k, v.y * k, v.z * k);
}

__device__ float3 subtract(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ float dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ float3 cross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

struct CameraRays {
    float inverse_fx, inverse_fy, x_offset, y_offset;

    __device__ explicit CameraRays(const float* K) {
        inverse_fx = 1.f / K[0];
        inverse_fy = 1.f / K[4];
        x_offset = -K[2] * inverse_fx;
        y_offset = -K[5] * inverse_fy;
    }

    __device__ float3 at(int x, int y) const {
        return make_float3(x * inverse_fx + x_offset, y * inverse_fy + y_offset, 1.f);
    }
};

struct Stencil {
    float3 vertical, horizontal, normal;
    float length, inverse_denominator;
};

__device__ Stencil read_stencil(const float* depth, CameraRays camera, int width, int x, int y) {
    const int index = y * width + x;
    const float3 up = scale(camera.at(x, y - 1), depth[index - width]);
    const float3 down = scale(camera.at(x, y + 1), depth[index + width]);
    const float3 left = scale(camera.at(x - 1, y), depth[index - 1]);
    const float3 right = scale(camera.at(x + 1, y), depth[index + 1]);
    const float3 vertical = subtract(down, up), horizontal = subtract(right, left);
    const float3 area = cross(vertical, horizontal);
    const float length = sqrtf(dot(area, area));
    // Match clamp_min, including propagation of invalid depths through a stencil.
    const float inverse_denominator = 1.f / (length < normal_eps ? normal_eps : length);
    return {vertical, horizontal, scale(area, inverse_denominator), length, inverse_denominator};
}

__device__ bool interior(int x, int y, int width, int height) {
    return x > 0 && y > 0 && x < width - 1 && y < height - 1;
}

__global__ void depth_normal_forward(const float* depth, const float* K, int width, int height, float3* normals) {
    const int index = blockIdx.x * block_size + threadIdx.x;
    if (index >= width * height) return;
    const int x = index % width, y = index / width;
    const long long base = static_cast<long long>(blockIdx.y) * width * height;
    depth += base;
    K += blockIdx.y * 9;
    normals += base;
    normals[index] = interior(x, y, width, height)
        ? read_stencil(depth, CameraRays(K), width, x, y).normal : float3{};
}

__global__ void depth_normal_backward(const float* depth, const float* K, const float3* gradient,
                                      int width, int height, float* depth_gradient) {
    const int index = blockIdx.x * block_size + threadIdx.x;
    if (index >= width * height) return;
    const int x = index % width, y = index / width;
    const long long base = static_cast<long long>(blockIdx.y) * width * height;
    depth += base;
    gradient += base;
    depth_gradient += base;
    const CameraRays camera(K + blockIdx.y * 9);
    const float3 ray = camera.at(x, y);
    float result = 0.f;
    // This depth is the up, down, left, or right point in one of four adjacent stencils.
    for (int side = 0; side < 4; ++side) {
        const int nx = x + (side == 2) - (side == 3);
        const int ny = y + (side == 0) - (side == 1);
        if (!interior(nx, ny, width, height)) continue;
        const Stencil stencil = read_stencil(depth, camera, width, nx, ny);
        float3 upstream = gradient[ny * width + nx];
        if (stencil.length >= normal_eps) {
            upstream = subtract(upstream, scale(stencil.normal, dot(upstream, stencil.normal)));
        }
        const float3 area_gradient = scale(upstream, stencil.inverse_denominator);
        const float3 point_gradient = side < 2 ? cross(stencil.horizontal, area_gradient)
                                               : cross(area_gradient, stencil.vertical);
        const float signed_gradient = dot(point_gradient, ray);
        result += (side & 1) ? signed_gradient : -signed_gradient;
    }
    depth_gradient[index] = result;
}

}  // namespace

extern "C" int launch_depth_normal(const float* depth, const float* K, const float3* gradient,
                                   int width, int height, float* output, int cameras, cudaStream_t stream) {
    const int blocks = (width * height - 1) / block_size + 1;
    if (gradient) {
        depth_normal_backward<<<dim3(blocks, cameras), block_size, 0, stream>>>(depth, K, gradient, width, height, output);
    } else {
        depth_normal_forward<<<dim3(blocks, cameras), block_size, 0, stream>>>(depth, K, width, height, reinterpret_cast<float3*>(output));
    }
    return cudaGetLastError();
}
