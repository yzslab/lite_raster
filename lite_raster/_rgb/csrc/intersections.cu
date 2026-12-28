#define LITE_RASTER_RGB_SPECIALIZED_PROJECTION
#include "../../csrc/intersections_exact.cuh"

// Both exact alternatives share native ellipse enumeration and the default pair sort.
#include "../../csrc/packed_sort.cuh"
#include "../../csrc/two_stage_sort.cuh"
#include "../../csrc/quantized_sort.cuh"

extern "C" int quantized_sort_warmup() {
    using namespace lite_raster::qsort_detail;
    const void* kernels[] = {
        reinterpret_cast<const void*>(clear_sort_prologue_kernel),
        reinterpret_cast<const void*>(histogram_3pass_kernel),
        reinterpret_cast<const void*>(order_free_pass40_kernel),
        reinterpret_cast<const void*>(onesweep_pass_kernel<48>),
        reinterpret_cast<const void*>(onesweep_pass_kernel<56>),
#ifdef LITE_PARITY_SORT_EPOCH_STATES
        reinterpret_cast<const void*>(onesweep_pass_kernel<48, true>),
        reinterpret_cast<const void*>(onesweep_pass_kernel<56, true>),
#endif
        reinterpret_cast<const void*>(identify_ranges_and_rank_ties_kernel<true>),
#ifdef LITE_PARITY_RANK_STATIC_TILE_BITS
        reinterpret_cast<const void*>(identify_ranges_and_rank_ties_kernel<true, 17>),
        reinterpret_cast<const void*>(identify_ranges_and_rank_ties_kernel<true, 18>),
        reinterpret_cast<const void*>(identify_ranges_and_rank_ties_kernel<true, 19>),
        reinterpret_cast<const void*>(identify_ranges_and_rank_ties_kernel<true, 20>),
#endif
    };
    cudaFuncAttributes attributes{};
    for (const void* kernel : kernels) {
        const cudaError_t status = cudaFuncGetAttributes(&attributes, kernel);
        if (status != cudaSuccess) return status;
    }
    return cudaSuccess;
}

extern "C" int quantized_emit_keys(const lite_raster::TilePairs* p, int n, const float2* means,
                                   const int* radii, const float* depths, const float* conics,
                                   const int64_t* ends, uint64_t* keys_out, float extent,
                                   int depth_bits, cudaStream_t stream) {
    if (!n) return cudaSuccess;
    const int blocks = (n + 255) / 256;
    if (conics)
        lite_raster::qsort_detail::emit_quantized_keys_kernel<true><<<blocks, 256, 0, stream>>>(
            n, *p, means, radii, depths, conics, ends, keys_out, extent, depth_bits);
    else
        lite_raster::qsort_detail::emit_quantized_keys_kernel<false><<<blocks, 256, 0, stream>>>(
            n, *p, means, radii, depths, conics, ends, keys_out, extent, depth_bits);
    return cudaGetLastError();
}

extern "C" int quantized_sort_24bit(void* temp, size_t* temp_bytes, uint64_t* keys_in,
                                    uint64_t* keys_alt, const int* d_count, int capacity,
                                    cudaStream_t stream) {
    return lite_raster::launch_device_radix_sort_24bit(temp, temp_bytes, keys_in, keys_alt,
                                                       d_count, capacity, stream);
}

extern "C" int quantized_sort_24bit_and_clear_ranges(void* temp, size_t* temp_bytes,
                                                     uint64_t* keys_in, uint64_t* keys_alt,
                                                     const int* d_count, int capacity,
                                                     uint2* d_ranges, int total_tiles,
                                                     cudaStream_t stream) {
    return lite_raster::launch_device_radix_sort_24bit(temp, temp_bytes, keys_in, keys_alt,
                                                       d_count, capacity, stream, d_ranges, total_tiles);
}

extern "C" int quantized_ranges_and_rank(const uint64_t* sorted_keys, const int* d_count,
                                         int capacity, int total_tiles, int tiles_per_cam,
                                         int stride_rows, int depth_bits, int* offsets,
                                         int* ids, uint2* d_ranges, cudaStream_t stream) {
    return lite_raster::launch_identify_ranges_and_rank_ties(
        sorted_keys, d_count, capacity, total_tiles, tiles_per_cam, stride_rows, depth_bits,
        offsets, ids, d_ranges, stream, true);
}

extern "C" int quantized_ranges_and_rank_noclear(const uint64_t* sorted_keys, const int* d_count,
                                                 int capacity, int total_tiles, int tiles_per_cam,
                                                 int stride_rows, int depth_bits, int* offsets,
                                                 int* ids, uint2* d_ranges, cudaStream_t stream) {
    return lite_raster::launch_identify_ranges_and_rank_ties(
        sorted_keys, d_count, capacity, total_tiles, tiles_per_cam, stride_rows, depth_bits,
        offsets, ids, d_ranges, stream, false);
}
