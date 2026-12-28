#pragma once

#include <cuda.h>
#include <cstddef>
#include <memory>

namespace lite_raster {

struct VmmAllocation {
    CUdeviceptr address = 0;
    CUmemGenericAllocationHandle handle = 0;
    size_t bytes = 0;
    bool handle_open = false;
    bool mapped = false;

    ~VmmAllocation();
};

// Return an empty allocation when the driver cannot provide compression.
std::unique_ptr<VmmAllocation> try_compressed_allocation(int device, size_t size, CUresult& status);

}  // namespace lite_raster
