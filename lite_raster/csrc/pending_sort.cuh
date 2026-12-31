#pragma once

// Stable short-key sorting restores full depth order within every coarse-key group.
#include <cub/device/device_radix_sort.cuh>
#include <type_traits>
#include "projection_api.h"
#include "tile_intersections.cuh"

namespace lite_raster::pending_sort {
namespace {
constexpr uint32_t depth_base = 0x3c23d70a; // FP32 0.01f
constexpr int threads = 256;

struct PairWriter {
    uint32_t* keys;
    uint32_t* ids;
    uint32_t depth, row;
    int width, position, depth_bits;

    __device__ __forceinline__ void span(int u, int first, int last, bool along_y) {
        for (int v = first; v < last; ++v) {
            const auto tile = uint32_t(along_y ? u * width + v : v * width + u);
            keys[position] = (tile << depth_bits) | depth;
            ids[position] = row;
            ++position;
        }
    }
};

struct DepthPacking {
    uint32_t bottom_bins, middle_bins, bottom_scale, middle_scale, top_scale;
    int depth_bits;
};
constexpr uint32_t focus_low = 0x3d800000u - depth_base; // .0625f
constexpr uint32_t focus_high = 0x42800000u - depth_base; // 64.f

__device__ __forceinline__ uint32_t narrow_depth(uint32_t depth, DepthPacking packing) {
    if (packing.depth_bits == 29) return depth;
    if (depth < focus_low) return __umulhi(depth, packing.bottom_scale);
    if (depth < focus_high)
        return packing.bottom_bins + __umulhi(depth - focus_low, packing.middle_scale);
    return packing.bottom_bins + packing.middle_bins + __umulhi(depth - focus_high, packing.top_scale);
}

DepthPacking depth_packing(int bits) {
    // Fixed piecewise monotone integer map. Preserve coarse bands outside the main depth range.
    if (bits == 29) return {0, 0, 0, 0, 0, bits};
    const uint32_t bins = 1u << bits;
    const uint32_t edge = bins / 16u;
    const auto scale = [](uint32_t count, uint32_t span) {
        return uint32_t((uint64_t(count) << 32) / span);
    };
    return {edge, bins - 2u * edge, scale(edge, focus_low), scale(bins - 2u * edge, focus_high - focus_low),
            scale(edge, (1u << 29) - focus_high), bits};
}

__device__ __forceinline__ uint64_t exact_key(const float* depth, uint32_t row) {
    return (uint64_t(__float_as_uint(depth[row])) << 32) | row;
}

__device__ __forceinline__ void sift(uint32_t* rows, int root, int length, const float* depth) {
    const uint32_t row = rows[root];
    const uint64_t key = exact_key(depth, row);
    while (root < length / 2) {
        int child = 2 * root + 1;
        uint32_t next = rows[child];
        uint64_t next_key = exact_key(depth, next);
        if (child + 1 < length) {
            const uint32_t right = rows[child + 1];
            const uint64_t right_key = exact_key(depth, right);
            if (next_key < right_key) {
                ++child;
                next = right;
                next_key = right_key;
            }
        }
        if (key >= next_key) break;
        rows[root] = next;
        root = child;
    }
    rows[root] = row;
}

__device__ void repair(uint32_t* rows, int length, const float* depth) {
    if (length <= 16) {
        for (int j = 1; j < length; ++j) {
            const uint32_t row = rows[j];
            const uint64_t key = exact_key(depth, row);
            int dst = j;
            for (; dst && key < exact_key(depth, rows[dst - 1]); --dst)
                rows[dst] = rows[dst - 1];
            if (dst != j) rows[dst] = row;
        }
        return;
    }
    auto previous = exact_key(depth, rows[0]);
    int ordered = 1;
    for (; ordered < length; ++ordered) {
        const auto key = exact_key(depth, rows[ordered]);
        if (previous > key) break;
        previous = key;
    }
    if (ordered == length) return;
    for (int i = length / 2; i-- > 0;) sift(rows, i, length, depth);
    for (int i = length - 1; i > 0; --i) {
        const uint32_t top = rows[0];
        rows[0] = rows[i];
        rows[i] = top;
        sift(rows, 0, i, depth);
    }
}

__global__ void finish_pairs(const uint32_t* keys, uint32_t* rows, const float* depth, int pairs,
                         int* offsets, int tiles, int depth_bits) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const uint32_t key = keys[i];
    const uint32_t previous = i ? keys[i - 1] : 0;
    const int tile = key >> depth_bits;
    const int tile_before = i ? int(previous >> depth_bits) : -1;
    for (int t = tile_before + 1; t <= tile; ++t) offsets[t] = i;
    if (i == pairs - 1)
        for (int t = tile + 1; t < tiles; ++t) offsets[t] = pairs;
    if (depth_bits < 29) {
        if ((i && previous == key) || i == pairs - 1 || keys[i + 1] != key) return;
        int end = i + 2;
        while (end < pairs && keys[end] == key) ++end;
        repair(rows + i, end - i, depth);
    }
}

struct WarpPairWriter {
    PairWriter pair;
    int lane;

    __device__ __forceinline__ void span(int u, int first, int last, bool along_y) {
        for (int v = first + lane; v < last; v += 32) {
            const auto tile = uint32_t(along_y ? u * pair.width + v : v * pair.width + u);
            const int position = pair.position + (v - first);
            pair.keys[position] = (tile << pair.depth_bits) | pair.depth;
            pair.ids[position] = pair.row;
        }
        pair.position += max(0, last - first);
    }
};

template<class Writer>
__device__ __forceinline__ void write_row(
    int row, TilePairs pairs, const float2* xy, const float* z, const float* conic,
    const int* starts, const int64_t* prefix, uint32_t* keys, uint32_t* ids,
    DepthPacking packing, int lane) {
    const int block = row / PendingProjectionThreads;
    const int first = (block ? prefix[block - 1] : 0) + starts[row];
    const uint32_t depth = narrow_depth(__float_as_uint(z[row]) - depth_base, packing);
    const PairWriter pair{keys, ids, depth, uint32_t(row), pairs.width, first, packing.depth_bits};
    Writer writer;
    if constexpr (std::is_same_v<Writer, PairWriter>) writer = pair;
    else writer = WarpPairWriter{pair, lane};
    const int64_t k = int64_t(row) * 3;
    lite_raster::precise_tiles(xy[row], conic[k], conic[k + 1], conic[k + 2], pairs.opacity[row],
                               pairs.tile_width_px, pairs.tile_height_px, pairs.width, pairs.height,
                               writer, pairs.compact_box_mult);
}

template<bool Overlap, bool Cooperate>
__global__ void emit_pairs(int rows, TilePairs pairs, const float2* xy, const float* z,
                            const float* conic, const int* starts, const int64_t* prefix,
                            uint32_t* keys, uint32_t* ids, DepthPacking packing,
                            const int64_t* meta, int pair_capacity, int threshold) {
    if constexpr (Overlap) {
        const int64_t actual_rows = meta[0], total = meta[1];
        // A failed capacity check must skip the entire emission.
        if (actual_rows < 0 || actual_rows > rows || total <= 0 || total > pair_capacity) return;
        rows = int(actual_rows);
    }
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = row < rows ? pairs.counts[row] : 0;
    if constexpr (Cooperate) {
        const int lane = threadIdx.x & 31;
        const bool long_row = count >= threshold;
        unsigned long_rows = __ballot_sync(0xffffffffu, long_row);
        if (count && !long_row)
            write_row<PairWriter>(row, pairs, xy, z, conic, starts, prefix, keys, ids, packing, lane);
        // All lanes reuse their own warp to write its long rows in the original intervals.
        const int first_row = row - lane;
        while (long_rows) {
            const int selected = __ffs(long_rows) - 1;
            write_row<WarpPairWriter>(first_row + selected, pairs, xy, z, conic, starts, prefix,
                                      keys, ids, packing, lane);
            long_rows &= long_rows - 1;
        }
    } else if (count) {
        write_row<PairWriter>(row, pairs, xy, z, conic, starts, prefix, keys, ids, packing, 0);
    }
}
} // namespace
} // namespace lite_raster::pending_sort

extern "C" int pending_emit_pairs(int rows, const lite_raster::TilePairs* pairs, const float2* xy, const float* z,
                                  const float* conic, const int* starts, const int64_t* prefix,
                                  uint32_t* keys, uint32_t* ids, int depth_bits,
                                  const int64_t* meta, int pair_capacity, int threshold,
                                  cudaStream_t stream) {
    using namespace lite_raster::pending_sort;
    if (!rows) return cudaSuccess;
    const int blocks = (rows - 1) / threads + 1;
    const auto packing = depth_packing(depth_bits);
    if (meta && threshold)
        emit_pairs<true, true><<<blocks, threads, 0, stream>>>(
            rows, *pairs, xy, z, conic, starts, prefix, keys, ids, packing, meta, pair_capacity, threshold);
    else if (meta)
        emit_pairs<true, false><<<blocks, threads, 0, stream>>>(
            rows, *pairs, xy, z, conic, starts, prefix, keys, ids, packing, meta, pair_capacity, threshold);
    else if (threshold)
        emit_pairs<false, true><<<blocks, threads, 0, stream>>>(
            rows, *pairs, xy, z, conic, starts, prefix, keys, ids, packing, meta, pair_capacity, threshold);
    else
        emit_pairs<false, false><<<blocks, threads, 0, stream>>>(
            rows, *pairs, xy, z, conic, starts, prefix, keys, ids, packing, meta, pair_capacity, threshold);
    return cudaGetLastError();
}

extern "C" int pending_sort_pairs(void* scratch, size_t* bytes, uint32_t* keys0, uint32_t* keys1,
                                  uint32_t* ids0, uint32_t* ids1, int pairs, int key_bits,
                                  int* selector, cudaStream_t stream) {
    cub::DoubleBuffer<uint32_t> keys(keys0, keys1), ids(ids0, ids1);
    auto error = cub::DeviceRadixSort::SortPairs(scratch, *bytes, keys, ids, pairs, 0, key_bits, stream);
    *selector = keys.selector;
    return error;
}

extern "C" int pending_finish_pairs(const uint32_t* keys, uint32_t* ids, const float* depth, int pairs,
                                   int* offsets, int tiles, int depth_bits, cudaStream_t stream) {
    using namespace lite_raster::pending_sort;
    if (!pairs) return cudaSuccess;
    const int blocks = (pairs - 1) / threads + 1;
    finish_pairs<<<blocks, threads, 0, stream>>>(keys, ids, depth, pairs, offsets, tiles, depth_bits);
    return cudaGetLastError();
}
