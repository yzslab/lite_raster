#pragma once
// Stable depth-first, tile-second binning using the native precise intersection test.
#include <thrust/iterator/transform_iterator.h>
#if CUB_VERSION >= 200300 && defined(LITE_RASTER_STABLE_TILE_SORT)
#include "stable_tile_sort.cuh"
#endif


namespace {
constexpr int Threads = 256;
struct Totals {
    int64_t pairs, visible;
};
struct SumTotals {
    __host__ __device__ Totals operator()(Totals a, Totals b) const {
        return {a.pairs + b.pairs, a.visible + b.visible};
    }
};

template<bool Precise, bool HaveCounts>
__global__ void count_blocks(int n, TilePairs p, const float2* xy, const int* radii,
                             const float* conics, Totals* totals) {
    using Reduce = cub::BlockReduce<Totals, Threads>;
    __shared__ typename Reduce::TempStorage temporary;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    int count = 0;
    if (i < n) {
        if constexpr (HaveCounts) count = p.counts[i];
        else {
            CountSpans counter;
            count = radii[i] > 0 ? enumerate<Precise>(p, i, xy[i], radii[i], conics, counter) : 0;
            p.counts[i] = count;
        }
    }
    const Totals total = Reduce(temporary).Reduce({count, count > 0}, SumTotals{});
    if (threadIdx.x == 0) {
        totals[blockIdx.x] = total;
        if (blockIdx.x == 0) totals[gridDim.x] = {0, 0};
    }
}

__global__ void compact_rows(int n, const int* counts, const float* depths, const uint32_t* custom,
                             const Totals* prefix, uint32_t* keys, int* rows) {
    using Scan = cub::BlockScan<int, Threads>;
    __shared__ typename Scan::TempStorage temporary;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool active = i < n && counts[i] > 0;
    int offset;
    Scan(temporary).ExclusiveSum(int(active), offset);
    if (active) {
        const int j = static_cast<int>(prefix[blockIdx.x].visible) + offset;
        keys[j] = custom ? custom[i] : __float_as_uint(depths[i]);
        rows[j] = i;
    }
}

struct GetCount {
    const int* counts;
    __host__ __device__ int operator()(int row) const { return counts[row]; }
};

template<class Key>
struct TileWriter {
    TilePairs p;
    Key* tiles;
    int* ids;
    int row, base, slot;
    __device__ void span(int u, int start, int end, bool along_y) {
        for (int v = start; v < end; ++v) {
            const int tile = base + (along_y ? u * p.width + v : v * p.width + u);
            tiles[slot] = static_cast<Key>(tile);
            ids[slot++] = row;
        }
    }
};

template<bool Precise, class Key>
__global__ void emit_tiles(int n, TilePairs p, const float2* xy, const int* radii, const float* conics,
                           const int* rows, const int* offsets, Key* tiles, int* ids) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int row = rows[i];
    TileWriter<Key> writer{p, tiles, ids, row, (row / p.points_per_camera) * p.width * p.height, offsets[i]};
    enumerate<Precise>(p, row, xy[row], radii[row], conics, writer);
}

template<class Key>
__global__ void encode_sorted_offsets(const Key* keys, int n, int* offsets, int tiles) {
    const int tile = blockIdx.x * blockDim.x + threadIdx.x;
    if (tile >= tiles) return;
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = lo + (hi-lo)/2;
        if (static_cast<int>(keys[mid]) < tile) lo = mid+1;
        else hi = mid;
    }
    offsets[tile] = lo;
}

template<class Key>
__global__ void restore_keys(const Key* tiles, const int* ids, const float* depths, const uint32_t* custom,
                             int n, int64_t* keys) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int row = ids[i];
    const uint32_t depth = custom ? custom[row] : __float_as_uint(depths[row]);
    keys[i] = (static_cast<int64_t>(tiles[i]) << 32) | depth;
}

template<class Key>
int sort_tiles(void* temp, size_t* bytes, void* k0, void* k1, int* r0, int* r1, int n, int bits,
               int* selected, cudaStream_t stream) {
    cub::DoubleBuffer<Key> keys(static_cast<Key*>(k0), static_cast<Key*>(k1));
    cub::DoubleBuffer<int> rows(r0,r1);
    auto status = cub::DeviceRadixSort::SortPairs(temp,*bytes,keys,rows,n,0,bits,stream);
    *selected = keys.selector;
    return status;
}
} // namespace

extern "C" int two_stage_count(const TilePairs* p, int n, const float2* xy, const int* radii,
                                const float* conics, void* totals, bool have_counts, cudaStream_t stream) {
    const int blocks = (n-1)/Threads+1;
    if (have_counts)
        count_blocks<false,true><<<blocks,Threads,0,stream>>>(n,*p,xy,radii,conics,static_cast<Totals*>(totals));
    else if (conics)
        count_blocks<true,false><<<blocks,Threads,0,stream>>>(n,*p,xy,radii,conics,static_cast<Totals*>(totals));
    else
        count_blocks<false,false><<<blocks,Threads,0,stream>>>(n,*p,xy,radii,conics,static_cast<Totals*>(totals));
    return cudaGetLastError();
}

extern "C" int two_stage_scan_blocks(void* temp, size_t* bytes, const void* totals, void* prefix, int n,
                                     cudaStream_t stream) {
    return cub::DeviceScan::ExclusiveScan(temp,*bytes,static_cast<const Totals*>(totals),static_cast<Totals*>(prefix),
                                          SumTotals{},Totals{0,0},n,stream);
}

extern "C" int two_stage_compact(int n, const int* counts, const float* depths, const uint32_t* custom,
                                 const void* prefix, uint32_t* keys, int* rows, cudaStream_t stream) {
    compact_rows<<<(n-1)/Threads+1,Threads,0,stream>>>(n,counts,depths,custom,static_cast<const Totals*>(prefix),keys,rows);
    return cudaGetLastError();
}

extern "C" int two_stage_depth_sort(void* temp, size_t* bytes, uint32_t* k0, uint32_t* k1, int* r0, int* r1,
                                    int n, int* selected, cudaStream_t stream) {
    return sort_tiles<uint32_t>(temp,bytes,k0,k1,r0,r1,n,32,selected,stream);
}

extern "C" int two_stage_scan_rows(void* temp, size_t* bytes, const int* counts, const int* rows, int* offsets,
                                   int n, cudaStream_t stream) {
    auto input = thrust::make_transform_iterator(rows, GetCount{counts});
    return cub::DeviceScan::ExclusiveSum(temp,*bytes,input,offsets,n,stream);
}

extern "C" int two_stage_emit(const TilePairs* p, int n, const float2* xy, const int* radii, const float* conics,
                              const int* rows, const int* offsets, void* tiles, int* ids, bool narrow,
                              cudaStream_t stream) {
    const int blocks = (n-1)/Threads+1;
    #define EMIT(Precise, Key) emit_tiles<Precise,Key><<<blocks,Threads,0,stream>>>(n,*p,xy,radii,conics,rows,offsets,static_cast<Key*>(tiles),ids)
    if (narrow) {
        if (conics) { EMIT(true,uint16_t); } else { EMIT(false,uint16_t); }
    } else {
        if (conics) { EMIT(true,uint32_t); } else { EMIT(false,uint32_t); }
    }
    #undef EMIT
    return cudaGetLastError();
}

extern "C" int two_stage_tile_sort(void* temp, size_t* bytes, void* k0, void* k1, int* r0, int* r1,
                                   int n, int bits, int* selected, bool narrow, cudaStream_t stream) {
    if (bits == 0) { *selected = 0; return cudaSuccess; }
    return narrow ? sort_tiles<uint16_t>(temp,bytes,k0,k1,r0,r1,n,bits,selected,stream) :
                    sort_tiles<uint32_t>(temp,bytes,k0,k1,r0,r1,n,bits,selected,stream);
}

#ifdef LITE_RASTER_STABLE_TILE_SORT
extern "C" int two_stage_tile_onesweep(void* temp, size_t* bytes, void* k0, void* k1, int* r0, int* r1,
                                       int n, int bits, int* selected, bool narrow, cudaStream_t stream) {
#if CUB_VERSION >= 200300
    if (bits <= 20 && n <= (1 << 30) - lite_raster::stable_tiles::Threads * lite_raster::stable_tiles::Items) {
        using lite_raster::stable_tiles::sort;
        if (narrow)
            return sort(temp, bytes, static_cast<uint16_t*>(k0), static_cast<uint16_t*>(k1), r0, r1, n, bits, selected, stream);
        return sort(temp, bytes, static_cast<uint32_t*>(k0), static_cast<uint32_t*>(k1), r0, r1, n, bits, selected, stream);
    }
#endif
    return two_stage_tile_sort(temp, bytes, k0, k1, r0, r1, n, bits, selected, narrow, stream);
}
#endif

extern "C" int two_stage_offsets(const void* keys, int n, int* offsets, int tiles, bool narrow, cudaStream_t stream) {
    if (narrow)
        encode_sorted_offsets<<<(tiles-1)/Threads+1,Threads,0,stream>>>(static_cast<const uint16_t*>(keys),n,offsets,tiles);
    else
        encode_sorted_offsets<<<(tiles-1)/Threads+1,Threads,0,stream>>>(static_cast<const uint32_t*>(keys),n,offsets,tiles);
    return cudaGetLastError();
}

extern "C" int two_stage_restore(const void* tiles, const int* ids, const float* depths, const uint32_t* custom,
                                 int n, int64_t* keys, bool narrow, cudaStream_t stream) {
    if (narrow)
        restore_keys<<<(n-1)/Threads+1,Threads,0,stream>>>(static_cast<const uint16_t*>(tiles),ids,depths,custom,n,keys);
    else
        restore_keys<<<(n-1)/Threads+1,Threads,0,stream>>>(static_cast<const uint32_t*>(tiles),ids,depths,custom,n,keys);
    return cudaGetLastError();
}
