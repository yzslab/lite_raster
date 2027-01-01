// Tiled masked detail enhancement. The loss needs a gradient only for the prediction.
// No dense BCHW convolution buffers or joint render+target backward.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

namespace {
constexpr int W = 32;
constexpr int H = 8;
constexpr int R = 4;
constexpr int P = W + 2 * R;
constexpr int Q = H + 2 * R;
constexpr int Threads = W * H;

template <typename T> __device__ float rgb(T value) { return value; }
template <> __device__ float rgb<unsigned char>(unsigned char value) {
    // Match torch.div(byte, 255., out=fp32), used by Handhold.
    return __fmul_rn(float(value), 1.f / 255.f);
}

__device__ bool inside(int x, int y, int w, int h) {
    return unsigned(x) < unsigned(w) && unsigned(y) < unsigned(h);
}

template <typename T, bool Detail, bool Mask>
__global__ void enhance(const float* __restrict__ render, const T* __restrict__ target,
                        const unsigned char* __restrict__ mask, const float* __restrict__ strength,
                        const float* __restrict__ kernel, float* __restrict__ image_out,
                        float* __restrict__ target_out, float* __restrict__ norm, int w, int h,
                        int sb, int sc, int sy, int sx) {
    const int t = threadIdx.x, dx = t % W, dy = t / W;
    const int x0 = blockIdx.x * W, y0 = blockIdx.y * H, x = x0 + dx, y = y0 + dy;
    const int b = blockIdx.z / 3, c = blockIdx.z % 3;
    const int plane = w * h, idx = b * plane + y * w + x, offset = blockIdx.z * plane + y * w + x;
    const int base = b * sb + c * sc;
    const bool valid = inside(x, y, w, h) && (!Mask || mask[idx]);
    const float a = Detail && valid ? strength[idx] : 0.f;
    if (!Detail || !__syncthreads_or(a != 0.f)) {
        if (inside(x, y, w, h)) {
            image_out[offset] = valid ? render[base + y * sy + x * sx] : 0.f;
            target_out[offset] = valid ? rgb(target[offset]) : 0.f;
        }
        return;
    }

    if constexpr (Detail) {
        __shared__ float3 tile[Q][P], first[Q][W];
        for (int j = t; j < Q * P; j += Threads) {
            const int u = x0 + j % P - R, v = y0 + j / P - R;
            const int k = v * w + u;
            const bool active = inside(u, v, w, h) && (!Mask || mask[b * plane + k]);
            tile[j/P][j%P] = active ?
                make_float3(render[base + v * sy + u * sx], rgb(target[blockIdx.z * plane + k]), 1.f)
                : make_float3(0.f, 0.f, 0.f);
        }
        __syncthreads();
        for (int row = dy; row < Q; row += H) {
            float3 sum = make_float3(0.f, 0.f, 0.f);
            #pragma unroll
            for (int j = 0; j <= 2 * R; ++j) {
                const float3 pixel = tile[row][dx+j];
                sum.x = __fmaf_rn(pixel.x, kernel[j], sum.x);
                sum.y = __fmaf_rn(pixel.y, kernel[j], sum.y);
                sum.z = __fmaf_rn(pixel.z, kernel[j], sum.z);
            }
            first[row][dx] = sum;
        }
        __syncthreads();
        if (!inside(x, y, w, h)) return;
        const float3 center = tile[dy+R][dx+R];
        float pred = center.x, val = center.y;
        if (a != 0.f) {
            float3 sum = make_float3(0.f, 0.f, 0.f);
            #pragma unroll
            for (int j = 0; j <= 2 * R; ++j) {
                const float3 pixel = first[dy+j][dx];
                sum.x = __fmaf_rn(pixel.x, kernel[j], sum.x);
                sum.y = __fmaf_rn(pixel.y, kernel[j], sum.y);
                sum.z = __fmaf_rn(pixel.z, kernel[j], sum.z);
            }
            const float denom = fmaxf(sum.z, 1.e-6f);
            if (!c) norm[idx] = denom;
            pred = __fadd_rn(pred, __fmul_rn(a, __fsub_rn(pred, sum.x / denom)));
            val = __fadd_rn(val, __fmul_rn(a, __fsub_rn(val, sum.y / denom)));
        }
        image_out[offset] = pred;
        target_out[offset] = val;
    }
}

// The transpose propagates a nonzero gain into its entire 9x9 neighborhood.
// A zero-gain center can still have a nonzero contribution from neighbors.
template <bool Detail, bool Mask>
__global__ void adjoint(const float* __restrict__ grad, const unsigned char* __restrict__ mask,
                        const float* __restrict__ strength, const float* __restrict__ kernel,
                        const float* __restrict__ norm, float* __restrict__ result, int w, int h) {
    const int t = threadIdx.x, dx = t % W, dy = t / W;
    const int x0 = blockIdx.x * W, y0 = blockIdx.y * H, x = x0 + dx, y = y0 + dy;
    const int plane = w*h, b = blockIdx.z / 3, idx = b*plane + y*w + x;
    const int offset = blockIdx.z*plane + y*w + x;
    const bool valid = inside(x,y,w,h) && (!Mask || mask[idx]);
    const float direct = valid ? grad[offset] : 0.f;
    if (!Detail) {
        if (inside(x,y,w,h)) result[offset] = direct;
        return;
    }
    if constexpr (Detail) {
        __shared__ float tile[Q][P], vertical[H][P];
        bool contributes = false;
        for (int j = t; j < Q*P; j += Threads) {
            const int u = x0 + j % P - R, v = y0 + j / P - R;
            const int k = v*w+u, i = b*plane + k;
            const float a = inside(u,v,w,h) && (!Mask || mask[i]) ? strength[i] : 0.f;
            // norm is written only at valid, nonzero-gain pixels.
            tile[j/P][j%P] = a == 0.f ? 0.f : __fmul_rn(grad[blockIdx.z*plane+k], a) / norm[i];
            contributes |= a != 0.f;
        }
        if (!__syncthreads_or(contributes)) {
            if (inside(x,y,w,h)) result[offset] = direct;
            return;
        }
        for (int j = t; j < H*P; j += Threads) {
            float sum = 0.f;
            #pragma unroll
            for (int i = 0; i <= 2*R; ++i) sum = __fmaf_rn(tile[j/P+i][j%P], kernel[2*R-i], sum);
            vertical[j/P][j%P] = sum;
        }
        __syncthreads();
        if (inside(x,y,w,h)) {
            float sum = 0.f;
            #pragma unroll
            for (int j = 0; j <= 2*R; ++j) sum = __fmaf_rn(vertical[dy][dx+j], kernel[2*R-j], sum);
            result[offset] = valid ? __fsub_rn(__fadd_rn(direct, __fmul_rn(direct, strength[idx])), sum) : 0.f;
        }
    }
}

// Replaces channel max + 3x3 max pool + clamp + exp. Evaluating the monotone
// maxima together is exact for finite errors. No per-pixel int64 index buffer.
__global__ void weights(const float* __restrict__ e, float* __restrict__ out, int w, int h, float decay) {
    const int x = blockIdx.x * W + threadIdx.x % W, y = blockIdx.y * H + threadIdx.x / W;
    if (x >= w || y >= h) return;
    const int n = w*h, p = blockIdx.z*n;
    float high = -CUDART_INF_F;
    #pragma unroll
    for (int i = -1; i <= 1; ++i) {
        #pragma unroll
        for (int j = -1; j <= 1; ++j) {
            if (inside(x+j,y+i,w,h)) {
                const int k = 3*p+(y+i)*w+x+j;
                high = fmaxf(high, fmaxf(e[k], fmaxf(e[k+n], e[k+2*n])));
            }
        }
    }
    out[p+y*w+x] = expf(-fminf(high, 1.f)*decay);
}
}

extern "C" int apply_detail(void** p, int b, int h, int w, int sb, int sc, int sy, int sx,
                            int bytes, int backward, cudaStream_t stream) {
    const dim3 grid((w+W-1)/W, (h+H-1)/H, 3*b);
    if (backward) {
        #define BACK(D,M) adjoint<D,M><<<grid,Threads,0,stream>>>((float*)p[0],(unsigned char*)p[2], \
            (float*)p[3],(float*)p[4],(float*)p[7],(float*)p[5],w,h)
        if (p[2]) {
            if (p[3]) BACK(true,true); else BACK(false,true);
        } else {
            if (p[3]) BACK(true,false); else BACK(false,false);
        }
        #undef BACK
    } else {
        #define FWD(T,D,M) enhance<T,D,M><<<grid,Threads,0,stream>>>((float*)p[0],(T*)p[1],(unsigned char*)p[2], \
            (float*)p[3],(float*)p[4],(float*)p[5],(float*)p[6],(float*)p[7],w,h,sb,sc,sy,sx)
        #define DISPATCH(T) do { \
            if (p[2]) { \
                if (p[3]) FWD(T,true,true); else FWD(T,false,true); \
            } else { \
                if (p[3]) FWD(T,true,false); else FWD(T,false,false); \
            } \
        } while (0)
        if (bytes) DISPATCH(unsigned char); else DISPATCH(float);
        #undef DISPATCH
        #undef FWD
    }
    return cudaGetLastError();
}

extern "C" int pixel_weights(float* errors, float* out, int b, int h, int w, float decay,
                             cudaStream_t stream) {
    const dim3 grid((w+W-1)/W, (h+H-1)/H, b);
    weights<<<grid,Threads,0,stream>>>(errors,out,w,h,decay);
    return cudaGetLastError();
}
