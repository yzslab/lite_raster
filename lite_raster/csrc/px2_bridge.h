#pragma once

#include "px2_common.cuh"

namespace lite_raster::px2 {

int offsets_to_ranges(const int* offsets, uint2* ranges, int cameras, int tw, int th, int source_th,
                     int source_tile_height, int length, cudaStream_t stream);
int pack_adjoint(const float* rgb, const float* alpha, const float* maximum, __half2* rgb_packed,
                 __half2* alpha_packed, float* inverse_scale, int cameras, int width, int height, cudaStream_t stream);

}  // namespace lite_raster::px2

extern "C" int px2_sort_training_tiles(const uint2*, uint32_t*, int, cudaStream_t);
