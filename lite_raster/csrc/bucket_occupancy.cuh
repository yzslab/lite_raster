#pragma once

#include <cuda_runtime.h>
#include <new>
#include <vector>

namespace lite_raster {

template<auto Kernel, int BlockThreads>
cudaError_t bucket_resident_limit(int &limit) {
    int device;
    auto status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;

    // Cache each device per host launch thread and exact kernel instantiation.
    static thread_local std::vector<int> device_limits;
    if (size_t(device) >= device_limits.size()) {
        try {
            device_limits.resize(size_t(device) + 1);
        } catch (const std::bad_alloc&) {
            return cudaErrorMemoryAllocation;
        }
    }
    int &cached = device_limits[device];
    if (!cached) {
        int sms, residents;
        status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        if (status != cudaSuccess) return status;
        status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&residents, Kernel, BlockThreads, 0);
        if (status != cudaSuccess) return status;
        if (sms < 1 || residents < 1) return cudaErrorInvalidConfiguration;
        cached = sms * residents;
    }
    limit = cached;
    return cudaSuccess;
}

}  // namespace lite_raster
