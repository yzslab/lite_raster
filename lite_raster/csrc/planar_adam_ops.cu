#include <cuda_runtime.h>
#include <cstdint>

#include "planar_adam.cuh"
#include "rounding.cuh"

namespace {

using namespace lite_raster::planar_adam;
constexpr int threads = 128;

struct MomentPlanes {
    uint16_t* words;
    uint16_t* exponents;
    int rows;
    int channels;
};

struct ConstMomentPlanes {
    const uint16_t* words;
    const uint16_t* exponents;
    int rows;
    int channels;
};

struct WarpLocation {
    int channel;
    int row;
    int block;
    int blocks;
};

__device__ __forceinline__ int groups(int rows) {
    return (rows - 1) / kBlockSize + 1;
}

__device__ __forceinline__ WarpLocation warp_location(int rows) {
    const int warp = (int(blockIdx.x) * threads + threadIdx.x) / kBlockSize;
    const int blocks = groups(rows);
    return {warp / blocks, (warp % blocks) * kBlockSize + int(threadIdx.x % kBlockSize), warp % blocks, blocks};
}

__device__ __forceinline__ float2 decode(ConstMomentPlanes moments, int channel, int row) {
    const auto word = moments.words[int64_t(channel) * moments.rows + row];
    const auto exponent = moments.exponents[int64_t(channel) * groups(moments.rows) + row / kBlockSize];
    const auto em = static_cast<int8_t>(exponent & 0xff);
    const auto ev = static_cast<int8_t>(exponent >> 8);
    return make_float2(float(static_cast<int8_t>(word & 0xff)) * block_scale<7>(em),
                       float(word >> 8) * block_scale<8>(ev));
}

template<bool BFloat16, bool Aligned = false>
__global__ void adam_update(void* parameters, const void* grads, const bool* active_rows,
                            const int32_t* compact_rows, const int64_t* aligned_rows, int selection_count,
                            int grad_count, MomentPlanes moments,
                            float lr, float beta1, float beta2, float inv_root_b2, float epsilon, uint32_t step) {
    auto warp = warp_location(Aligned ? selection_count : moments.rows);
    if (warp.channel >= moments.channels) return;
    const int selected_row = warp.row;
    if constexpr (Aligned) {
        const int lane = threadIdx.x % kBlockSize;
        const int first = lane == 0 ? int(aligned_rows[selected_row]) : 0;
        warp.row = __shfl_sync(kFullMask, first, 0) + lane;
        warp.block = warp.row / kBlockSize;
        warp.blocks = groups(moments.rows);
    }
    const bool valid = warp.row < moments.rows;
    const int grad_row = Aligned ? (selection_count == grad_count ? selected_row : warp.row) :
                         valid ? (compact_rows ? compact_rows[warp.row] : warp.row) : -1;
    const bool active = valid && grad_row >= 0 && grad_row < grad_count &&
                        (Aligned ? selected_row < selection_count : (!active_rows || active_rows[warp.row]));
    if (!__any_sync(kFullMask, active)) return;
    const int64_t offset = int64_t(warp.row) * moments.channels + warp.channel;
    auto* exponent = moments.exponents + int64_t(warp.channel) * warp.blocks + warp.block;
    auto* words = moments.words + int64_t(warp.channel) * moments.rows;
    float gradient = 0.f;
    if (active) {
        const int64_t grad_offset = int64_t(grad_row) * moments.channels + warp.channel;
        if constexpr (BFloat16) gradient = __bfloat162float(static_cast<const __nv_bfloat16*>(grads)[grad_offset]);
        else gradient = static_cast<const float*>(grads)[grad_offset];
    }
    uint16_t new_exp;
    const float delta = geom_adam_step_warp_reg(
        words, *exponent, new_exp, warp.row, moments.rows, active, gradient,
        lr, beta1, beta2, inv_root_b2, epsilon, step, uint32_t(warp.channel)
    );
    if (active) {
        if constexpr (BFloat16) {
            auto& parameter = static_cast<__nv_bfloat16*>(parameters)[offset];
            const unsigned random = mix32(static_cast<unsigned>(offset) ^ mix32(step));
            parameter = stochastic(__bfloat162float(parameter) + delta, random);
        } else {
            static_cast<float*>(parameters)[offset] += delta;
        }
    }
    if (threadIdx.x % kBlockSize == 0) *exponent = new_exp;
}

template<bool BFloat16, int TileChannels = 8, bool Aligned = false>
__global__ void adam_update_tiled(void* parameters, const void* grads, const bool* active_rows,
                                  const int32_t* compact_rows, const int64_t* aligned_rows, int selection_count,
                                  int grad_count, MomentPlanes moments,
                                  float lr, float beta1, float beta2, float inv_root_b2, float epsilon, uint32_t step) {
    __shared__ float gradients[kBlockSize][TileChannels + 1];
    const int channel_tiles = (moments.channels + TileChannels - 1) / TileChannels;
    const int selected_base = (blockIdx.x / channel_tiles) * kBlockSize;
    const int tile_channel = (blockIdx.x % channel_tiles) * TileChannels;
    const int base = Aligned ? int(aligned_rows[selected_base]) : selected_base;
    const int row_block = base / kBlockSize;
    const int local_row = threadIdx.x / TileChannels;
    const int local_channel = threadIdx.x % TileChannels;
    const int row = base + local_row;
    const int channel = tile_channel + local_channel;
    const int grad_row = Aligned ? (selection_count == grad_count ? selected_base + local_row : row) :
                         row < moments.rows ? (compact_rows ? compact_rows[row] : row) : -1;
    const bool active = row < moments.rows && grad_row >= 0 && grad_row < grad_count && channel < moments.channels &&
                        (Aligned ? selected_base + local_row < selection_count : (!active_rows || active_rows[row]));
    float value = 0.f;
    const int64_t offset = int64_t(row) * moments.channels + channel;
    if (active) {
        const int64_t grad_offset = int64_t(grad_row) * moments.channels + channel;
        if constexpr (BFloat16) {
            gradients[local_row][local_channel] = __bfloat162float(static_cast<const __nv_bfloat16*>(grads)[grad_offset]);
            value = __bfloat162float(static_cast<const __nv_bfloat16*>(parameters)[offset]);
        } else {
            gradients[local_row][local_channel] = static_cast<const float*>(grads)[grad_offset];
            value = static_cast<const float*>(parameters)[offset];
        }
    } else {
        gradients[local_row][local_channel] = 0.f;
    }
    if constexpr (Aligned) __syncthreads();
    else if (!__syncthreads_or(active)) return;

    const int lane = threadIdx.x % kBlockSize;
    const int warp = threadIdx.x / kBlockSize;
    const int warp_row = base + lane;
    const int warp_channel = tile_channel + warp;
    const int warp_grad_row = Aligned ? (selection_count == grad_count ? selected_base + lane : warp_row) :
                              warp_row < moments.rows ? (compact_rows ? compact_rows[warp_row] : warp_row) : -1;
    const bool update = warp_row < moments.rows && warp_grad_row >= 0 && warp_grad_row < grad_count &&
                        (Aligned ? selected_base + lane < selection_count : (!active_rows || active_rows[warp_row]));
    float delta = 0.f;
    if (warp_channel < moments.channels && __any_sync(kFullMask, update)) {
        auto* exponent = moments.exponents + int64_t(warp_channel) * groups(moments.rows) + row_block;
        auto* words = moments.words + int64_t(warp_channel) * moments.rows;
        uint16_t new_exp;
        delta = geom_adam_step_warp_reg(words, *exponent, new_exp, warp_row, moments.rows, update,
                                       gradients[lane][warp], lr, beta1, beta2, inv_root_b2, epsilon, step,
                                       uint32_t(warp_channel));
        if (lane == 0) *exponent = new_exp;
    }
    gradients[lane][warp] = delta;
    __syncthreads();
    if (active) {
        value += gradients[local_row][local_channel];
        if constexpr (BFloat16) {
            const unsigned random = mix32(static_cast<unsigned>(offset) ^ mix32(step));
            static_cast<__nv_bfloat16*>(parameters)[offset] = stochastic(value, random);
        } else {
            static_cast<float*>(parameters)[offset] = value;
        }
    }
}

__global__ void unpack(ConstMomentPlanes moments, float* first, float* second) {
    const int64_t offset = int64_t(blockIdx.x) * threads + threadIdx.x;
    if (offset >= int64_t(moments.rows) * moments.channels) return;
    const auto value = decode(moments, offset % moments.channels, offset / moments.channels);
    first[offset] = value.x;
    second[offset] = value.y * value.y;
}

template<bool Remap>
__global__ void pack(MomentPlanes destination, ConstMomentPlanes source, const int64_t* source_rows,
                     const float* first, const float* second, uint32_t step) {
    const auto warp = warp_location(destination.rows);
    if (warp.channel >= destination.channels) return;
    const bool valid = warp.row < destination.rows;
    float2 value = make_float2(0.f, 0.f);
    if constexpr (Remap) {
        const int64_t old_row = valid ? source_rows[warp.row] : -1;
        if (old_row >= 0 && old_row < source.rows) value = decode(source, warp.channel, old_row);
    } else {
        if (valid) {
            const int64_t offset = int64_t(warp.row) * destination.channels + warp.channel;
            value = make_float2(first[offset], sqrtf(fmaxf(0.f, second[offset])));
        }
    }
    const int8_t em = block_exponent_from_max(warp_max_nonneg(fabsf(value.x)));
    const int8_t ev = block_exponent_from_max(warp_max_nonneg(value.y));
    if (valid) {
        const float noise = sr_noise(step, uint32_t(warp.row), uint32_t(warp.channel));
        const int8_t m = quantize_i8_sr(value.x, block_inverse_scale<7>(em), noise);
        uint8_t v = quantize_u8_sr(value.y, block_inverse_scale<8>(ev), -noise);
        if (value.y > 0.f && v == 0) v = 1;
        destination.words[int64_t(warp.channel) * destination.rows + warp.row] = pack_rg(m, static_cast<int8_t>(v));
    }
    if (threadIdx.x % kBlockSize == 0)
        destination.exponents[int64_t(warp.channel) * warp.blocks + warp.block] = pack_exp_pair(em, ev);
}

int warp_grid(int rows, int channels) {
    const int64_t warps = ((int64_t(rows) + kBlockSize - 1) / kBlockSize) * channels;
    return int((warps + threads / kBlockSize - 1) / (threads / kBlockSize));
}

}  // namespace

extern "C" int planar_adam_update(void* parameters, const void* grads, const bool* active_rows,
                                 const int32_t* compact_rows,
                                 uint16_t* words, uint16_t* exponents, int rows, int channels, int grad_count,
                                 float lr, float beta1, float beta2, float inv_root_b2, float epsilon,
                                 uint32_t step, bool bfloat16, cudaStream_t stream) {
    if (!rows || !channels) return cudaSuccess;
    const MomentPlanes moments{words, exponents, rows, channels};
    const int blocks = warp_grid(rows, channels);
    if (channels >= 8 && int64_t(grad_count) * 4 >= rows) {
        const int tiled_blocks = int(((int64_t(rows) + kBlockSize - 1) / kBlockSize) * ((channels + 7) / 8));
        if (bfloat16) {
            adam_update_tiled<true><<<tiled_blocks, 256, 0, stream>>>(parameters, grads, active_rows, compact_rows,
                nullptr, 0, grad_count, moments, lr, beta1, beta2, inv_root_b2, epsilon, step);
        } else {
            adam_update_tiled<false><<<tiled_blocks, 256, 0, stream>>>(parameters, grads, active_rows, compact_rows,
                nullptr, 0, grad_count, moments, lr, beta1, beta2, inv_root_b2, epsilon, step);
        }
    } else if (bfloat16) {
        adam_update<true><<<blocks, threads, 0, stream>>>(
            parameters, grads, active_rows, compact_rows, nullptr, 0, grad_count, moments, lr, beta1, beta2, inv_root_b2, epsilon, step);
    } else {
        adam_update<false><<<blocks, threads, 0, stream>>>(
            parameters, grads, active_rows, compact_rows, nullptr, 0, grad_count, moments, lr, beta1, beta2, inv_root_b2, epsilon, step);
    }
    return cudaGetLastError();
}

template<bool BFloat16>
static void update_aligned(void* parameters, const void* grads, const int64_t* selected, int selection_count,
                           int grad_count, MomentPlanes moments, float lr, float beta1, float beta2,
                           float inv_root_b2, float epsilon, uint32_t step, cudaStream_t stream) {
    if (moments.channels == 9) {
        adam_update_tiled<BFloat16, 9, true><<<(selection_count - 1) / kBlockSize + 1, 9 * kBlockSize, 0, stream>>>(
            parameters, grads, nullptr, nullptr, selected, selection_count, grad_count, moments,
            lr, beta1, beta2, inv_root_b2, epsilon, step);
    } else {
        adam_update<BFloat16, true><<<warp_grid(selection_count, moments.channels), threads, 0, stream>>>(
            parameters, grads, nullptr, nullptr, selected, selection_count, grad_count, moments,
            lr, beta1, beta2, inv_root_b2, epsilon, step);
    }
}

extern "C" int planar_adam_update_aligned(void* parameters, const void* grads, const int64_t* selected,
                                         uint16_t* words, uint16_t* exponents, int rows, int channels,
                                         int selection_count, int grad_count, float lr, float beta1, float beta2,
                                         float inv_root_b2, float epsilon, uint32_t step, bool bfloat16,
                                         cudaStream_t stream) {
    if (!selection_count || !channels) return cudaSuccess;
    const MomentPlanes moments{words, exponents, rows, channels};
    const auto launch = bfloat16 ? update_aligned<true> : update_aligned<false>;
    launch(parameters, grads, selected, selection_count, grad_count, moments, lr, beta1, beta2,
           inv_root_b2, epsilon, step, stream);
    return cudaGetLastError();
}

extern "C" int planar_adam_unpack(const uint16_t* words, const uint16_t* exponents, float* first, float* second,
                                 int rows, int channels, cudaStream_t stream) {
    if (!rows || !channels) return cudaSuccess;
    const int64_t count = int64_t(rows) * channels;
    unpack<<<int((count + threads - 1) / threads), threads, 0, stream>>>(
        {words, exponents, rows, channels}, first, second);
    return cudaGetLastError();
}

extern "C" int planar_adam_pack(const float* first, const float* second, uint16_t* words, uint16_t* exponents,
                               int rows, int channels, uint32_t step, cudaStream_t stream) {
    if (!rows || !channels) return cudaSuccess;
    pack<false><<<warp_grid(rows, channels), threads, 0, stream>>>(
        {words, exponents, rows, channels}, {}, nullptr, first, second, step);
    return cudaGetLastError();
}

extern "C" int planar_adam_remap(const uint16_t* words, const uint16_t* exponents, int old_rows,
                                uint16_t* output_words, uint16_t* output_exponents, int new_rows, int channels,
                                const int64_t* source_rows, uint32_t step, cudaStream_t stream) {
    if (!new_rows || !channels) return cudaSuccess;
    pack<true><<<warp_grid(new_rows, channels), threads, 0, stream>>>(
        {output_words, output_exponents, new_rows, channels}, {words, exponents, old_rows, channels},
        source_rows, nullptr, nullptr, step);
    return cudaGetLastError();
}
