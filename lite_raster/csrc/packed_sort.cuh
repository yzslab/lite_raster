#pragma once
// Reuse the native exact tile enumeration and count pass, adding a key-only emit path.


namespace {
constexpr unsigned DepthBase = 0x3c23d70a; // FP32 0.01f
struct PackedWriter {
    TilePairs pairs;
    uint64_t prefix, row;
    int tile_base, slot, row_bits, depth_bits;

    __device__ void span(int u, int start, int end, bool along_y) {
        for (int v = start; v < end; ++v) {
            const uint64_t tile = tile_base + (along_y ? u * pairs.width + v : v * pairs.width + u);
            reinterpret_cast<uint64_t *>(pairs.keys)[slot++] =
                (tile << (depth_bits + row_bits)) | prefix | row;
        }
    }
};

template<bool Precise>
__global__ void emit_packed(int n, TilePairs pairs, const float2 *means, const int *radii,
                            const float *depths, const float *conics, const int64_t *ends,
                            int row_bits, int depth_bits) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || pairs.counts[i] == 0)
        return;
    const int camera = i / pairs.points_per_camera;
    const unsigned depth = __float_as_uint(depths[i]) - DepthBase;
    PackedWriter writer{pairs, uint64_t(depth) << row_bits, uint64_t(i % pairs.points_per_camera),
                        camera * pairs.width * pairs.height, i ? static_cast<int>(ends[i - 1]) : 0,
                        row_bits, depth_bits};
    enumerate<Precise>(pairs, i, means[i], radii[i], conics, writer);
}

__global__ void unpack(const uint64_t *packed, int64_t *keys, int *ids, int n, int row_bits,
                       int depth_bits, int rows, int tiles_per_camera) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const uint64_t key = packed[i];
    const uint64_t tile = key >> (row_bits + depth_bits);
    const unsigned depth = static_cast<unsigned>((key >> row_bits) & ((1u << depth_bits) - 1)) + DepthBase;
    keys[i] = (tile << 32) | depth;
    ids[i] = static_cast<int>(tile / tiles_per_camera) * rows +
             static_cast<int>(key & ((uint64_t(1) << row_bits) - 1));
}

__global__ void unpack_single(const uint64_t *packed, int *ids, int *offsets,
                              int n, int row_bits, int depth_bits, int tiles) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint64_t key = packed[i];
    const int shift = row_bits + depth_bits;
    const int tile = key >> shift;
    const int previous = i ? int(packed[i-1] >> shift) : -1;
    ids[i] = int(key & ((uint64_t(1) << row_bits) - 1));
    for (int t = previous+1; t <= tile; ++t) offsets[t] = i;
    if (i == n-1)
        for (int t = tile+1; t < tiles; ++t) offsets[t] = n;
}

template<bool Precise, bool HaveCounts>
__global__ void count_fit(int n, TilePairs pairs, const float2 *means, const int *radii,
                          const float *depths, const float *conics, int depth_bits, int *overflow) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int count;
    if constexpr (HaveCounts) count = pairs.counts[i];
    else {
        CountSpans counter;
        count = radii[i] > 0 ? enumerate<Precise>(pairs, i, means[i], radii[i], conics, counter) : 0;
        pairs.counts[i] = count;
    }
    if (count && __float_as_uint(depths[i]) - DepthBase >= (1u << depth_bits))
        atomicExch(overflow, 1);
}

__global__ void read_meta(const int64_t *ends, int n, const int *overflow, int64_t *meta) {
    meta[0] = ends[n - 1];
    meta[1] = *overflow;
}
} // namespace

extern "C" int intersect_packed(const lite_raster::TilePairs *p, int n, const float2 *means, const int *radii,
                                const float *depths, const float *conics, const int64_t *ends,
                                int row_bits, int depth_bits, cudaStream_t stream) {
    if (!n)
        return cudaSuccess;
    const int blocks = (n - 1) / 256 + 1;
    if (conics)
        emit_packed<true><<<blocks, 256, 0, stream>>>(n, *p, means, radii, depths, conics, ends, row_bits, depth_bits);
    else
        emit_packed<false><<<blocks, 256, 0, stream>>>(n, *p, means, radii, depths, conics, ends, row_bits, depth_bits);
    return cudaGetLastError();
}

extern "C" int sort_packed(void *scratch, size_t *bytes, uint64_t *k0, uint64_t *k1,
                           int n, int begin_bit, int end_bit, int *selected, cudaStream_t stream) {
    cub::DoubleBuffer<uint64_t> keys(k0, k1);
    auto err = cub::DeviceRadixSort::SortKeys(scratch, *bytes, keys, n, begin_bit, end_bit, stream);
    *selected = keys.selector;
    return err;
}

extern "C" int unpack_packed(const uint64_t *packed, int64_t *keys, int *ids, int n, int row_bits,
                             int depth_bits, int rows, int tiles_per_camera, cudaStream_t stream) {
    if (n)
        unpack<<<(n - 1) / 256 + 1, 256, 0, stream>>>(packed, keys, ids, n, row_bits, depth_bits, rows, tiles_per_camera);
    return cudaGetLastError();
}

extern "C" int unpack_single_offsets(const uint64_t *packed, int *ids, int *offsets,
                                      int n, int row_bits, int depth_bits, int tiles, cudaStream_t stream) {
    if (n)
        unpack_single<<<(n-1)/256+1,256,0,stream>>>(packed,ids,offsets,n,row_bits,depth_bits,tiles);
    return cudaGetLastError();
}

extern "C" int intersect_count_fit(const lite_raster::TilePairs *p, int n, const float2 *means, const int *radii,
                                   const float *depths, const float *conics, int depth_bits, int *overflow, bool have_counts,
                                   cudaStream_t stream) {
    if (!n)
        return cudaSuccess;
    if (have_counts)
        count_fit<false,true><<<(n - 1) / 256 + 1, 256, 0, stream>>>(n, *p, means, radii, depths, conics, depth_bits, overflow);
    else if (conics)
        count_fit<true,false><<<(n - 1) / 256 + 1, 256, 0, stream>>>(n, *p, means, radii, depths, conics, depth_bits, overflow);
    else
        count_fit<false,false><<<(n - 1) / 256 + 1, 256, 0, stream>>>(n, *p, means, radii, depths, conics, depth_bits, overflow);
    return cudaGetLastError();
}

extern "C" int read_packed_meta(const int64_t *ends, int n, const int *overflow, int64_t *meta, cudaStream_t stream) {
    read_meta<<<1, 1, 0, stream>>>(ends, n, overflow, meta);
    return cudaGetLastError();
}
