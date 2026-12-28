#pragma once

#include "radix_agents.cuh"
#include <cstdint>
#include <utility>

namespace lite_raster::stable_tiles {

constexpr int Threads = 256;
constexpr int Items = 16;
constexpr int Bins = 256;
template<class Tile> using Agent = radix::StableOnesweep<Tile, int, Threads, Items>;

template<class Tile>
__global__ void histogram(const Tile* tiles, int length, int* counts, int bits) {
    using Histogram = radix::Histogram<Tile, Threads, Items>;
    __shared__ typename Histogram::TempStorage storage;
    Histogram(storage, counts, tiles, length, 0, bits).Process();
}

__global__ void offsets(int* counts) {
    using Scan = cub::BlockScan<int, Threads>;
    __shared__ Scan::TempStorage storage;
    int& count = counts[blockIdx.x * Bins + threadIdx.x];
    int offset;
    Scan(storage).ExclusiveSum(count, offset);
    count = offset;
}

template<class Tile> __global__ __launch_bounds__(Threads)
void scatter(const Tile* keys, const int* rows, Tile* sorted_keys, int* sorted_rows, const int* counts,
             int* state, int* next, int length, int begin_bit, int bits) {
    __shared__ typename Agent<Tile>::TempStorage storage;
    Agent<Tile> agent(storage, state, next, nullptr, counts, sorted_keys, keys, sorted_rows, rows,
                      length, begin_bit, bits);
    agent.Process();
}

template<class Tile>
inline int sort(void* temp, size_t* bytes, Tile* k0, Tile* k1, int* r0, int* r1,
                int length, int bits, int* selected, cudaStream_t stream) {
    if (length == 0 || bits == 0) {
        *bytes = 0;
        *selected = 0;
        return cudaSuccess;
    }
    const int digits = (bits + 7) / 8;
    const int blocks = (length - 1) / Agent<Tile>::TILE_ITEMS + 1;
    const size_t stride = size_t(blocks) * Bins;
    const size_t required = digits * (Bins + 1 + stride) * sizeof(int);
    if (!temp) {
        *bytes = required;
        return cudaSuccess;
    }
    if (*bytes < required) return cudaErrorInvalidValue;
    auto status = cudaMemsetAsync(temp, 0, required, stream);
    if (status != cudaSuccess) return status;

    auto counts = static_cast<int*>(temp);
    auto next = counts + digits * Bins;
    auto state = next + digits;
    histogram<Tile><<<min(blocks, 128), Threads, 0, stream>>>(k0, length, counts, bits);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    offsets<<<digits, Threads, 0, stream>>>(counts);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;

    // Process may short-circuit homogeneous digits and exit its CTA. Launch
    // one CTA per agent tile so that each tile is covered in every digit.
    for (int digit = 0; digit < digits; ++digit) {
        scatter<Tile><<<blocks, Threads, 0, stream>>>(k0, r0, k1, r1, counts + digit * Bins, state + digit * stride,
                                                     next + digit, length, digit * 8, min(8, bits - digit * 8));
        status = cudaGetLastError();
        if (status != cudaSuccess) return status;
        std::swap(k0, k1);
        std::swap(r0, r1);
    }
    *selected = digits & 1;
    return cudaSuccess;
}

}  // namespace lite_raster::stable_tiles
