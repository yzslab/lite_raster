#pragma once

// The four blocks write disjoint pixel states. Reduce their last contributors
// once per tile to build the same task table as the one-block forward.
template<int BucketSize, bool Hard>
__global__ void write_bucket_strip_tasks(BucketArgs data, int tw, int th) {
    const Args &a = data.raster;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int tiles = tw * th * a.cameras;
    if (tile >= tiles) return;
    const int camera = tile / (tw * th), tx = tile % tw, ty = (tile / tw) % th;
    const auto base = static_cast<int64_t>(camera) * a.width * a.height;
    const auto *last = static_cast<const int *>(a.cache[Last]) + base;
    const auto *hard_last = Hard ? static_cast<const int *>(a.cache[LastHard]) + base : nullptr;
    int maximum = -1;
    #pragma unroll
    for (int local = lane; local < TileArea; local += 32) {
        const int x = tx * TileWidth + local % TileWidth, y = ty * TileHeight + local / TileWidth;
        if (x >= a.width || y >= a.height) continue;
        const int pixel = y * a.width + x;
        maximum = max(maximum, last[pixel]);
        if constexpr (Hard) maximum = max(maximum, hard_last[pixel]);
    }
#if __CUDA_ARCH__ >= 800
    maximum = __reduce_max_sync(0xffffffffu, maximum);
#else
    #pragma unroll
    for (int shift = 16; shift; shift >>= 1)
        maximum = max(maximum, __shfl_xor_sync(0xffffffffu, maximum, shift));
#endif
    const auto *offsets = static_cast<const int *>(a.in[Offsets]);
#ifdef LITE_RASTER_FIXED_PAIRS
    const int begin = offsets[tile], end = offsets[tile + 1];
#else
    const int begin = offsets[tile], end = tile + 1 == tiles ? a.count : offsets[tile + 1];
#endif
    const int first = tile + begin / BucketSize, stop = tile + 1 + end / BucketSize;
    for (int i = first + lane; i < stop; i += 32)
        data.tasks[i] = int64_t(begin) + int64_t(i - first) * BucketSize <= maximum ? tile : -1;
}

template<int BucketSize, bool Hard>
int launch_bucket_strip_tasks(const BucketArgs &data, int tw, int th, cudaStream_t stream) {
    const int tiles = tw * th * data.raster.cameras;
    write_bucket_strip_tasks<BucketSize, Hard><<<1 + (tiles - 1) / 4, 128, 0, stream>>>(data, tw, th);
    return cudaGetLastError();
}
