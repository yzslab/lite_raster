#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime_api.h>
#include <limits>
#include "vmm_allocator.h"

namespace {
struct WorkspaceMapping {
    std::unique_ptr<lite_raster::VmmAllocation> mapping;
    int device;
    cudaStream_t owner;

    ~WorkspaceMapping() {
        int previous=-1;
        if (cudaGetDevice(&previous)!=cudaSuccess || cudaSetDevice(device)!=cudaSuccess) {
            mapping.release();
            return;
        }
        if (cudaStreamSynchronize(owner)==cudaSuccess) mapping.reset();
        else mapping.release();  // The CUDA context will reclaim the mapping after shutdown.
        if (previous!=device) cudaSetDevice(previous);
    }
};

at::Tensor allocate(const at::Tensor &reference,int64_t elements,uintptr_t owner) {
    TORCH_CHECK(reference.is_cuda() && reference.scalar_type()==at::kFloat && elements>0 &&
                elements<=std::numeric_limits<int64_t>::max()/sizeof(float),"Invalid PX2 workspace capacity");
    const auto device=reference.get_device();
    const c10::cuda::CUDAGuard guard(reference.device());
    CUresult status;
    auto mapping=lite_raster::try_compressed_allocation(device,elements*sizeof(float),status);
    if (!mapping) {
        TORCH_CHECK(status==CUDA_SUCCESS || status==CUDA_ERROR_OUT_OF_MEMORY,
                    "CUDA error ",int(status)," allocating compressible PX2 memory");
        return {};
    }
    auto* address=reinterpret_cast<void*>(mapping->address);
    auto lifetime=std::shared_ptr<WorkspaceMapping>(new WorkspaceMapping{
        std::move(mapping),device,reinterpret_cast<cudaStream_t>(owner)});
    return at::from_blob(address,{elements},[lifetime](void*) {},reference.options());
}
}

PYBIND11_MODULE(_lite_raster_px2_workspace_cuda,m) {
    m.def("allocate",&allocate,pybind11::call_guard<pybind11::gil_scoped_release>());
}
