#pragma once

#include <cstdint>

namespace lite_raster::fast {

constexpr int kShBlockSize = 32;
constexpr int kShRestCoefficients = 15;
constexpr int kShPlanes = kShRestCoefficients + 1; // DC, then the SH rest coefficients.

constexpr int sh_block_count(int rows) {
    return (rows + kShBlockSize - 1) / kShBlockSize;
}

struct ShRestCoefficient {
    uint16_t rg[kShBlockSize];
    int8_t blue[kShBlockSize];
};

struct alignas(128) ShRestBlock {
    ShRestCoefficient coefficients[kShRestCoefficients];
    // Wide enough for either one exponent or three packed exponents per coefficient.
    uint32_t exponent_storage[kShPlanes];
};

struct alignas(128) ShMomentBlock {
    uint32_t coefficients[kShPlanes][kShBlockSize];
};

static_assert(sizeof(ShRestCoefficient) == 96);
static_assert(sizeof(ShRestBlock) == 1536);
static_assert(sizeof(ShMomentBlock) == 2048);

} // namespace lite_raster::fast
