// 11-tap Gaussian and SSIM derivatives adapted from LiteGS/fused-ssim (LICENSE-fused-ssim).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "rgb_error.cuh"

namespace {
#ifdef LITE_RASTER_SSIM3
constexpr int Radius = 1;
__constant__ float gaussian[3] = {.307801329123f, .384397341753f, .307801329123f};
#else
constexpr int Radius = 5;
__constant__ float gaussian[11] = {
    .001028380123898387f, .0075987582094967365f, .036000773310661316f, .10936068743467331f,
    .21300552785396576f, .26601171493530273f, .21300552785396576f, .10936068743467331f,
    .036000773310661316f, .0075987582094967365f, .001028380123898387f
};
#endif
constexpr int Tile = 16;
#ifdef LITE_RASTER_SSIM3
constexpr int TilesPerBlock = 1;
#else
constexpr int TilesPerBlock = 2;
#endif
constexpr int Height = TilesPerBlock * Tile;
constexpr int HaloWidth = Tile + 2 * Radius;
constexpr int HaloHeight = Height + 2 * Radius;
constexpr int Threads = Tile * Tile;

// Adjacent vertical tiles share input and derivative halos. The output
// reduction for each 16-by-16 tile keeps its original thread layout.
__device__ float target_value(float value) { return value; }
__device__ float target_value(unsigned char byte) {
    // Match double(byte) / 255 rounded once to float, for all 256 values.
    const float value = byte;
    return __fmaf_rn(value, 0x1.010102p-8f, __fmul_rn(value, -0x1.fdfdfep-33f));
}

template<int N, typename Target>
__device__ float tile_value(const float *const (&src)[N], int j, int index, const Target *target) {
    if constexpr (N == 2) {
        if (j == 1) return target_value(target[index]);
    }
    return src[j][index];
}

template <int N, typename Target = float>
__device__ void load_tile(float (&tile)[HaloHeight][HaloWidth][N], const float *const (&src)[N],
                          int h, int w, float scale = 1.f, const Target *target = nullptr) {
    if constexpr (TilesPerBlock == 1) {
        for (int y = threadIdx.y; y < HaloHeight; y += Tile) {
            const int gy = int(blockIdx.y) * Tile + y - Radius;
            for (int x = threadIdx.x; x < HaloWidth; x += Tile) {
                const int gx = int(blockIdx.x) * Tile + x - Radius;
                const int index = (blockIdx.z * h + gy) * w + gx;
                const bool inside = gx >= 0 && gx < w && gy >= 0 && gy < h;
#pragma unroll
                for (int j = 0; j < N; ++j)
                    tile[y][x][j] = inside ? tile_value(src, j, index, target) * scale : 0.f;
            }
        }
    } else {
        const int tid = threadIdx.y * Tile + threadIdx.x;
        for (int i = tid; i < HaloHeight * HaloWidth; i += Threads) {
            const int y = i / HaloWidth, x = i % HaloWidth;
            const int gy = int(blockIdx.y) * Height + y - Radius;
            const int gx = int(blockIdx.x) * Tile + x - Radius;
            const bool inside = unsigned(gx) < unsigned(w) && unsigned(gy) < unsigned(h);
            const int index = (blockIdx.z * h + gy) * w + gx;
#pragma unroll
            for (int j = 0; j < N; ++j)
                tile[y][x][j] = inside ? tile_value(src, j, index, target) * scale : 0.f;
        }
    }
    __syncthreads();
}

template <int N>
__device__ void vertical(const float (&rows)[HaloHeight][Tile][N], int y, float (&result)[N]) {
    y += Radius;
#pragma unroll
    for (int d = 1; d <= Radius; ++d) {
#pragma unroll
        for (int j = 0; j < N; ++j)
            result[j] += (rows[y-d][threadIdx.x][j] + rows[y+d][threadIdx.x][j]) * gaussian[Radius-d];
    }
#pragma unroll
    for (int j = 0; j < N; ++j)
        result[j] += rows[y][threadIdx.x][j] * gaussian[Radius];
}

__device__ float2 block_sum(float2 value, int tid) {
    __shared__ float2 warps[8];
    int lane = tid % 32, warp = tid / 32;
#pragma unroll
    for (int d = 16; d; d /= 2) {
        value.x += __shfl_down_sync(0xffffffff, value.x, d);
        value.y += __shfl_down_sync(0xffffffff, value.y, d);
    }
    if (lane == 0) warps[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = lane < 8 ? warps[lane] : make_float2(0, 0);
#pragma unroll
        for (int d = 4; d; d /= 2) {
            value.x += __shfl_down_sync(0xffffffff, value.x, d);
            value.y += __shfl_down_sync(0xffffffff, value.y, d);
        }
    }
    return value;
}

__device__ float4 ssim_derivative(const float (&v)[5]) {
    const float a = v[0], b = v[2];
    const float A = __fmaf_rn(a, a, __fmul_rn(b, b)) + .0001f;
#ifdef LITE_RASTER_SSIM3
    const float B = __fmaf_rn(-a, a, v[1]) + __fmaf_rn(-b, b, v[3]) + .0009f;
#else
    // Preserve the backward convention of the installed fused-ssim.
    const float B = fmaxf(0.f, __fmaf_rn(-a, a, v[1])) + fmaxf(0.f, __fmaf_rn(-b, b, v[3])) + .0009f;
#endif
    const float C = 2.f*a*b + .0001f;
    const float D = 2.f*(v[4] - a*b) + .0009f;
    const float raw = (C * D) / (A * B);
#ifdef LITE_RASTER_SSIM3
    const float local = raw;
#else
    const float local = fmaxf(-1.f, fminf(1.f, raw));
    if (raw < -1.f || raw > 1.f) return make_float4(0.f,0.f,0.f,local);
#endif
    return make_float4((2.f*b*D) / (A*B) - (2.f*b*C) / (A*B)
                       - (2.f*a*C*D) / (A*A*B) + (2.f*a*C*D) / (A*B*B),
                       -(C*D) / (A*B*B), (2.f*C) / (A*B), local);
}

template<typename Target>
__global__ void image_statistics(const float *image, const Target *target, int h, int w,
                                  float *d_mean, float *d_square, float *d_product, float2 *sums, float *errors,
                                  float lambda_l2) {
    __shared__ float tile[HaloHeight][HaloWidth][2];
    __shared__ float rows[HaloHeight][Tile][5];
    const float *const images[] = {image, nullptr};
    load_tile(tile, images, h, w, 1.f, target);
    for (int y = threadIdx.y; y < HaloHeight; y += Tile) {
        float horizontal[5] = {};
#pragma unroll
        for (int d = 1; d <= Radius; ++d) {
            const float *left = tile[y][threadIdx.x + Radius - d];
            const float *right = tile[y][threadIdx.x + Radius + d];
            const float a = left[0], b = left[1], x = right[0], z = right[1];
            const float pair[] = {a+x, a*a+x*x, b+z, b*b+z*z, a*b+x*z};
#pragma unroll
            for (int j = 0; j < 5; ++j) horizontal[j] += pair[j] * gaussian[Radius-d];
        }
        const float a = tile[y][threadIdx.x + Radius][0], b = tile[y][threadIdx.x + Radius][1];
        const float center[] = {a, a*a, b, b*b, a*b};
#pragma unroll
        for (int j = 0; j < 5; ++j) rows[y][threadIdx.x][j] = horizontal[j] + center[j] * gaussian[Radius];
    }
    __syncthreads();
    const int x = blockIdx.x * Tile + threadIdx.x;
    const int tid = threadIdx.y * Tile + threadIdx.x;
    const int tiles_y = (h + Tile - 1) / Tile;
#pragma unroll
    for (int half = 0; half < TilesPerBlock; ++half) {
        const int local_y = threadIdx.y + half * Tile;
        const int y = blockIdx.y * Height + local_y;
        float2 stats = {};
        if (x < w && y < h) {
            float v[5] = {};
            vertical(rows, local_y, v);
            const auto local = ssim_derivative(v);
            const int index = (blockIdx.z * h + y) * w + x;
            stats = {pixel_error<rgb_loss>(image[index], target_value(target[index]), lambda_l2), local.w};
            if (errors) errors[index] = stats.x;
            d_mean[index] = local.x;
            d_square[index] = local.y;
            d_product[index] = local.z;
        }
        stats = block_sum(stats, tid);
        const int tile_y = blockIdx.y * TilesPerBlock + half;
        if (tid == 0 && tile_y < tiles_y)
            sums[(blockIdx.z * tiles_y + tile_y) * gridDim.x + blockIdx.x] = stats;
        if (half + 1 < TilesPerBlock) __syncthreads();  // Finish reading the reduction scratch.
    }
}

__global__ void finish_mean(const float2 *sums, int count, int pixels, float weight,
                             float *loss, float *rgb_diff, float *ssim) {
    float2 total = {};
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        total.x += sums[i].x;
        total.y += sums[i].y;
    }
    total = block_sum(total, threadIdx.x);
    if (threadIdx.x == 0) {
        *rgb_diff = total.x / pixels;
        *ssim = total.y / pixels;
        *loss = (1.f - weight) * *rgb_diff + weight * (1.f - *ssim);
    }
}

template<bool Packed, typename Target>
__global__ void image_gradient(const float *image, const Target *target, int h, int w,
                               const float *d_mean, const float *d_square, const float *d_product,
                               const float *g_loss, const float *g_rgb, const float *g_ssim,
                               float weight, float lambda_l2, float *gradient, const float *g_errors,
                               float grad_scale = 1.f, float *inverse_scale = nullptr) {
    __shared__ float tile[HaloHeight][HaloWidth][3];
    __shared__ float rows[HaloHeight][Tile][3];
    const float *const derivatives[] = {d_mean, d_square, d_product};
    const float chain = g_loss ? *g_loss : 0.f;
    const int count = gridDim.z * h * w;
    const float wl = ((1.f - weight) * chain + (g_rgb ? *g_rgb : 0.f)) / count;
    const float ws = (-weight * chain + (g_ssim ? *g_ssim : 0.f)) / count;
    load_tile(tile, derivatives, h, w, ws);
    for (int y = threadIdx.y; y < HaloHeight; y += Tile) {
        float horizontal[3] = {};
#pragma unroll
        for (int d = 1; d <= Radius; ++d) {
            const int x = threadIdx.x + Radius;
#pragma unroll
            for (int j = 0; j < 3; ++j)
                horizontal[j] += (tile[y][x-d][j] + tile[y][x+d][j]) * gaussian[Radius-d];
        }
#pragma unroll
        for (int j = 0; j < 3; ++j)
            rows[y][threadIdx.x][j] = horizontal[j] + tile[y][threadIdx.x + Radius][j] * gaussian[Radius];
    }
    __syncthreads();
    const int x = blockIdx.x * Tile + threadIdx.x;
#pragma unroll
    for (int half = 0; half < TilesPerBlock; ++half) {
        const int local_y = threadIdx.y + half * Tile;
        const int y = blockIdx.y * Height + local_y;
        float value = 0.f;
        if (x < w && y < h) {
            float deriv[3] = {};
            vertical(rows, local_y, deriv);
            const int i = (blockIdx.z * h + y) * w + x;
            const float a = image[i], b = target_value(target[i]);
            const float rgb_grad = pixel_error_grad<rgb_loss>(a, b, lambda_l2);
            const float weighted = (deriv[0] + 2.f*a*deriv[1] + b*deriv[2]) + wl * rgb_grad;
            if constexpr (TilesPerBlock == 2) {
                // Match the rounding of the original 11x11 error-map adjoint.
                value = __fadd_rn(weighted, g_errors ? __fmul_rn(g_errors[i], rgb_grad) : 0.f);
            } else {
                value = weighted + (g_errors ? g_errors[i] * rgb_grad : 0.f);
            }
            if constexpr (!Packed) gradient[i] = value;
        }
        if constexpr (Packed) {
            // A warp spans two 16-pixel rows. The upper row packs both values.
            static_assert(Tile == 16);
            const float second = __shfl_down_sync(0xffffffff, value, Tile);
            if (x < w && y < h && !(y & 1)) {
                const int pair = (blockIdx.z * ((h + 1) / 2) + y / 2) * w + x;
                reinterpret_cast<__half2*>(gradient)[pair] = __floats2half2_rn(value * grad_scale, second * grad_scale);
            }
        }
    }
    if constexpr (Packed) {
        if (!blockIdx.x && !blockIdx.y && !blockIdx.z && !threadIdx.x && !threadIdx.y)
            *inverse_scale = 1.f / grad_scale;
    }
}
#ifdef LITE_RASTER_SSIM3
// Retain the one-pixel derivative halo in shared memory. The input's
// two-pixel halo covers both the forward and adjoint Gaussian filters.
__global__ void image_loss_px2(const float *image, const float *target, int h, int w,
                               float weight, float lambda_l2, float upstream, float scale,
                               __half2 *packed, float *inverse, float2 *stats) {
    constexpr int Grad = Tile + 2, Pixels = Tile + 4;
    __shared__ float2 pixels[Pixels][Pixels];
    __shared__ float moment_rows[Pixels][Grad][5];
    __shared__ float derivatives[Grad][Grad][3];
    const int x0 = blockIdx.x * Tile, y0 = blockIdx.y * Tile;
    const int t = threadIdx.y * Tile + threadIdx.x;
    const int ch = blockIdx.z;
    for (int i = t; i < Pixels * Pixels; i += Tile * Tile) {
        const int x = x0 + i % Pixels - 2, y = y0 + i / Pixels - 2;
        const bool valid = unsigned(x) < unsigned(w) && unsigned(y) < unsigned(h);
        const int pos = (ch * h + y) * w + x;
        pixels[i / Pixels][i % Pixels] = valid ? make_float2(image[pos],target[pos]) : float2{};
    }
    __syncthreads();
    for (int i = t; i < Pixels * Grad; i += Tile * Tile) {
        const int y = i / Grad, x = i % Grad;
        const float2 l = pixels[y][x], c = pixels[y][x+1], r = pixels[y][x+2];
        const float ends[] = {l.x+r.x,l.x*l.x+r.x*r.x,l.y+r.y,l.y*l.y+r.y*r.y,l.x*l.y+r.x*r.y};
        const float mid[] = {c.x,c.x*c.x,c.y,c.y*c.y,c.x*c.y};
        #pragma unroll
        for (int j=0;j<5;++j)
            moment_rows[y][x][j] = ends[j] * gaussian[0] + mid[j] * gaussian[1];
    }
    __syncthreads();
    const int count = gridDim.z * h * w;
    const float ws = -weight * upstream / count;
    float2 partial{};
    for (int i = t; i < Grad * Grad; i += Tile * Tile) {
        const int y = i / Grad, x = i % Grad;
        const bool valid = unsigned(x0+x-1) < unsigned(w) && unsigned(y0+y-1) < unsigned(h);
        float4 d{};
        if (valid) {
            float local[5];
            #pragma unroll
            for (int j=0;j<5;++j)
                local[j]=(moment_rows[y][x][j]+moment_rows[y+2][x][j])*gaussian[0]
                         +moment_rows[y+1][x][j]*gaussian[1];
            d=ssim_derivative(local);
            if (x > 0 && x <= Tile && y > 0 && y <= Tile) {
                const auto c=pixels[y+1][x+1];
                partial.x+=pixel_error<rgb_loss>(c.x,c.y,lambda_l2);
                partial.y+=d.w;
            }
        }
        derivatives[y][x][0]=d.x*ws;
        derivatives[y][x][1]=d.y*ws;
        derivatives[y][x][2]=d.z*ws;
    }
    __syncthreads();
    const int x = threadIdx.x, y = threadIdx.y;
    const bool valid = x0+x<w && y0+y<h;
    float adjoint=0.f;
    if (valid) {
        float d[3];
        #pragma unroll
        for (int j=0;j<3;++j) {
            float filtered[3];
            #pragma unroll
            for (int row=0;row<3;++row)
                filtered[row]=(derivatives[y+row][x][j]+derivatives[y+row][x+2][j])*gaussian[0]
                             +derivatives[y+row][x+1][j]*gaussian[1];
            d[j]=(filtered[0]+filtered[2])*gaussian[0]+filtered[1]*gaussian[1];
        }
        const auto c=pixels[y+2][x+2];
        const float wl=(1.f-weight)*upstream/count;
        adjoint = (d[0]+2.f*c.x*d[1]+c.y*d[2]) + wl*pixel_error_grad<rgb_loss>(c.x,c.y,lambda_l2);
    }
    const float bottom=__shfl_down_sync(0xffffffff,adjoint,Tile);
    if (valid && !(y&1)) {
        const int row=(y0+y)/2;
        packed[(ch*((h+1)/2)+row)*w+x0+x]=__floats2half2_rn(adjoint*scale,bottom*scale);
    }
    if (!x0 && !y0 && !ch && !t) *inverse=1.f/scale;
    partial=block_sum(partial,t);
    if (!t) stats[(ch*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x]=partial;
}
#endif

}

template<typename Target>
static int loss_impl(float **p, int h, int w, int channels, float weight, float lambda_l2,
                          bool backward, cudaStream_t stream) {
    const dim3 block(Tile, Tile), grid((w + Tile - 1) / Tile, (h + Height - 1) / Height, channels);
    if (backward) {
        image_gradient<false><<<grid, block, 0, stream>>>(p[0], reinterpret_cast<Target*>(p[1]), h, w, p[2], p[3], p[4], p[5], p[6], p[7],
                                                    weight, lambda_l2, p[8], p[9]);
    } else {
        auto *tiles = reinterpret_cast<float2 *>(p[5]);
        image_statistics<<<grid, block, 0, stream>>>(p[0], reinterpret_cast<Target*>(p[1]), h, w, p[2], p[3], p[4], tiles, p[9], lambda_l2);
        if (auto err = cudaGetLastError()) return err;
        const int count = grid.x * ((h + Tile - 1) / Tile) * channels;
        finish_mean<<<1, Threads, 0, stream>>>(tiles, count, h*w*channels, weight, p[6], p[7], p[8]);
    }
    return cudaGetLastError();
}


template<typename Target>
static int adjoint_impl(float **p, int h, int w, int channels, float weight, float lambda_l2,
                                      float grad_scale, cudaStream_t stream) {
    const dim3 block(Tile,Tile), grid((w + Tile - 1) / Tile, (h + Height - 1) / Height, channels);
    image_gradient<true><<<grid,block,0,stream>>>(p[0],reinterpret_cast<Target*>(p[1]),h,w,p[2],p[3],p[4],p[5],nullptr,nullptr,
                                                  weight,lambda_l2,p[6],nullptr,grad_scale,p[7]);
    return cudaGetLastError();
}


extern "C" int joint_loss(float **p, int h, int w, int c, float weight, float lambda,
                                           bool backward, cudaStream_t stream) {
    return loss_impl<float>(p, h, w, c, weight, lambda, backward, stream);
}

extern "C" int joint_loss_px2_adjoint(float **p, int h, int w, int c, float weight, float lambda,
                                           float scale, cudaStream_t stream) {
    return adjoint_impl<float>(p, h, w, c, weight, lambda, scale, stream);
}

extern "C" int joint_loss_u8(float **p, int h, int w, int c, float weight, float lambda,
                                           bool backward, cudaStream_t stream) {
    return loss_impl<unsigned char>(p, h, w, c, weight, lambda, backward, stream);
}

extern "C" int joint_loss_px2_adjoint_u8(float **p, int h, int w, int c, float weight, float lambda,
                                           float scale, cudaStream_t stream) {
    return adjoint_impl<unsigned char>(p, h, w, c, weight, lambda, scale, stream);
}

#ifdef LITE_RASTER_SSIM3
extern "C" int joint_loss_px2(float **p, int h, int w, int channels, float weight, float lambda_l2,
                              float upstream, float grad_scale, cudaStream_t stream) {
    const dim3 block(Tile,Tile), grid((w+Tile-1)/Tile,(h+Tile-1)/Tile,channels);
    auto *stats=reinterpret_cast<float2*>(p[4]);
    image_loss_px2<<<grid,block,0,stream>>>(p[0],p[1],h,w,weight,lambda_l2,upstream,grad_scale,
                                           reinterpret_cast<__half2*>(p[2]),p[3],stats);
    if (auto err=cudaGetLastError()) return err;
    finish_mean<<<1,256,0,stream>>>(stats,grid.x*grid.y*channels,h*w*channels,weight,p[5],p[6],p[7]);
    return cudaGetLastError();
}
#endif
