#pragma once
#include <array>
#include <cstdint>
#include <cuda_runtime.h>
#include <pybind11/stl.h>

// Borrowed from the single-consumer training loader for one forward/backward.
// The default all-zero descriptor leaves ordinary RGB training unchanged.
struct TargetPrefetch {
    using Args = std::array<uintptr_t, 4>;
    Args args{};
    int submit() const { return invoke(args[3]); }
    int release() const { return invoke(args[2]); }
    int wait(cudaStream_t stream) const {
        if (!args[0]) return cudaSuccess;
        auto event = reinterpret_cast<cudaEvent_t>(args[0]);
        const auto status = cudaEventQuery(event);
        return status == cudaErrorNotReady ? cudaStreamWaitEvent(stream, event, 0) : status;
    }
private:
    int invoke(uintptr_t fn) const {
        return fn ? reinterpret_cast<int (*)(void*)>(fn)(reinterpret_cast<void*>(args[1])) : cudaSuccess;
    }
};

extern "C" int joint_loss_u8(float**, int, int, int, float, float, bool, cudaStream_t);
extern "C" int joint_loss_px2_adjoint_u8(float**, int, int, int, float, float, float, cudaStream_t);
