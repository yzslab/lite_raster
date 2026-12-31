#pragma once

#include <ATen/core/Tensor.h>
#include <array>

namespace lite_raster {

struct ProjectionFrontInput {
    const std::array<at::Tensor, 4>& raw;
    const std::array<at::Tensor, 3>& camera;
    const std::array<at::Tensor, 6>& cached;
    const std::array<int, 2>& tile;
    int cluster, refresh_count, width, height;
    float epsilon, radius_clip, compact;
    bool dirty, onesweep;
    bool compensate = false;
    bool save_compensation = true;
    bool interleave = false;
};

} // namespace lite_raster
