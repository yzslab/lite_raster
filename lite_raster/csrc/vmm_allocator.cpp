#include "vmm_allocator.h"

#include <cuda_runtime_api.h>
#include <limits>
#include <mutex>
#include <unordered_map>

namespace {

bool unsupported(CUresult status) {
    return status == CUDA_ERROR_NOT_SUPPORTED || status == CUDA_ERROR_INVALID_VALUE ||
           status == CUDA_ERROR_NOT_PERMITTED;
}

CUresult optional(CUresult status) {
    return unsupported(status) ? CUDA_SUCCESS : status;
}

bool can_compress(int device, CUresult& status) {
    int vmm = 0, compression = 0;
    status = cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device);
    if (status != CUDA_SUCCESS) {
        status = optional(status);
        return false;
    }
    status = cuDeviceGetAttribute(&compression, CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED, device);
    if (status != CUDA_SUCCESS) {
        status = optional(status);
        return false;
    }
    return vmm && compression;
}

struct DeviceGuard {
    explicit DeviceGuard(int device) {
        valid = cudaGetDevice(&original) == cudaSuccess;
        if (valid && original != device) {
            changed = cudaSetDevice(device) == cudaSuccess;
            valid = changed;
        }
    }

    ~DeviceGuard() {
        if (changed) cudaSetDevice(original);
    }

    int original = -1;
    bool valid = false;
    bool changed = false;
};

struct Mappings {
    std::mutex mutex;
    std::unordered_map<void*, std::unique_ptr<lite_raster::VmmAllocation>> live;
};

Mappings& mappings() {
    static auto* state = new Mappings;
    return *state;
}

}  // namespace

namespace lite_raster {

VmmAllocation::~VmmAllocation() {
    if (mapped) cuMemUnmap(address, bytes);
    if (address) cuMemAddressFree(address, bytes);
    if (handle_open) cuMemRelease(handle);
}

std::unique_ptr<VmmAllocation> try_compressed_allocation(int device, size_t size, CUresult& status) {
    status = CUDA_SUCCESS;
    if (!size || !can_compress(device, status)) return {};

    CUmemAllocationProp properties{};
    properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    properties.location = {CU_MEM_LOCATION_TYPE_DEVICE, device};
    properties.allocFlags.compressionType = CU_MEM_ALLOCATION_COMP_GENERIC;
    size_t alignment = 0;
    status = cuMemGetAllocationGranularity(&alignment, &properties, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    if (status != CUDA_SUCCESS) {
        status = optional(status);
        return {};
    }
    if (!alignment || size > std::numeric_limits<size_t>::max() - (alignment - 1)) {
        status = CUDA_ERROR_OUT_OF_MEMORY;
        return {};
    }
    auto allocation = std::make_unique<VmmAllocation>();
    allocation->bytes = (size + alignment - 1) / alignment * alignment;
    status = cuMemCreate(&allocation->handle, allocation->bytes, &properties, 0);
    if (status != CUDA_SUCCESS) {
        status = optional(status);
        return {};
    }
    allocation->handle_open = true;

    CUmemAllocationProp actual{};
    status = cuMemGetAllocationPropertiesFromHandle(&actual, allocation->handle);
    if (status != CUDA_SUCCESS || actual.allocFlags.compressionType != CU_MEM_ALLOCATION_COMP_GENERIC) {
        status = optional(status);
        return {};
    }
    status = cuMemAddressReserve(&allocation->address, allocation->bytes, 0, 0, 0);
    if (status != CUDA_SUCCESS) {
        status = optional(status);
        return {};
    }
    status = cuMemMap(allocation->address, allocation->bytes, 0, allocation->handle, 0);
    if (status != CUDA_SUCCESS) {
        status = optional(status);
        return {};
    }
    allocation->mapped = true;
    const CUmemAccessDesc access{properties.location, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
    status = cuMemSetAccess(allocation->address, allocation->bytes, &access, 1);
    if (status != CUDA_SUCCESS) {
        status = optional(status);
        return {};
    }
    return allocation;
}

}  // namespace lite_raster

extern "C" int lite_raster_vmm_available(int device) {
    const DeviceGuard guard(device);
    if (!guard.valid) return false;
    CUresult status;
    return can_compress(device, status);
}

// The PyTorch caching pool owns stream events and calls free only once a segment is idle.
extern "C" void* lite_raster_vmm_allocate(size_t size, int device, cudaStream_t) {
    const DeviceGuard guard(device);
    if (!guard.valid || !size) return nullptr;
    try {
        CUresult status;
        auto allocation = lite_raster::try_compressed_allocation(device, size, status);
        if (allocation) {
            auto* ptr = reinterpret_cast<void*>(allocation->address);
            auto& state = mappings();
            std::lock_guard<std::mutex> lock(state.mutex);
            state.live.emplace(ptr, std::move(allocation));
            return ptr;
        }
        if (status != CUDA_SUCCESS) return nullptr;
        void* ptr = nullptr;
        return cudaMalloc(&ptr, size) == cudaSuccess ? ptr : nullptr;
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
}

extern "C" void lite_raster_vmm_free(void* ptr, size_t, int device, cudaStream_t) {
    if (!ptr) return;
    const DeviceGuard guard(device);
    if (!guard.valid) return;
    std::unique_ptr<lite_raster::VmmAllocation> allocation;
    auto& state = mappings();
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        const auto found = state.live.find(ptr);
        if (found != state.live.end()) {
            allocation = std::move(found->second);
            state.live.erase(found);
        }
    }
    if (!allocation) cudaFree(ptr);
}
