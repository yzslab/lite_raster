#pragma once
// Persistent GPU TrainingWorkspace + 2-step deferred mapped-pinned pair counter.
// Eliminates per-step at::empty allocations, cudaMemsetAsync storms, and synchronous D2H stalls.

#include <ATen/ATen.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace lite_raster {

struct MappedPairSlots {
    static constexpr int kRingSize = 4;
    int* host_counts = nullptr;      // pinned + mapped host memory [kRingSize]
    int* dev_counts = nullptr;       // device pointer alias to host_counts
    uint32_t* host_flags = nullptr;  // overflow flag ring [kRingSize]
    uint32_t* dev_flags = nullptr;
    cudaEvent_t ready[kRingSize] = {};
    int pending_step[kRingSize] = {-1, -1, -1, -1};

    MappedPairSlots() = default;
    ~MappedPairSlots() { destroy(); }
    MappedPairSlots(const MappedPairSlots&) = delete;
    MappedPairSlots& operator=(const MappedPairSlots&) = delete;

    void init() {
        if (host_counts) return;
        cudaHostAlloc(reinterpret_cast<void**>(&host_counts), kRingSize * sizeof(int), cudaHostAllocMapped);
        cudaHostGetDevicePointer(reinterpret_cast<void**>(&dev_counts), host_counts, 0);
        cudaHostAlloc(reinterpret_cast<void**>(&host_flags), kRingSize * sizeof(uint32_t), cudaHostAllocMapped);
        cudaHostGetDevicePointer(reinterpret_cast<void**>(&dev_flags), host_flags, 0);
        for (int i = 0; i < kRingSize; ++i) {
            host_counts[i] = 0;
            host_flags[i] = 0;
            pending_step[i] = -1;
            cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming);
        }
    }

    void destroy() {
        if (!host_counts) return;
        for (int i = 0; i < kRingSize; ++i) {
            if (ready[i]) { cudaEventDestroy(ready[i]); ready[i] = nullptr; }
        }
        cudaFreeHost(host_counts);
        cudaFreeHost(host_flags);
        host_counts = nullptr;
        dev_counts = nullptr;
        host_flags = nullptr;
        dev_flags = nullptr;
    }

    int slot_for(int step_idx) const { return step_idx & (kRingSize - 1); }

    void mark_submitted(int step_idx, cudaStream_t stream) {
        int s = slot_for(step_idx);
        pending_step[s] = step_idx;
        cudaEventRecord(ready[s], stream);
    }

    // Check slot completed 2 steps ago (deferred readback, zero GPU stall in steady state).
    bool poll_deferred(int check_step, int& out_pairs, uint32_t& out_overflow, bool blocking = false) {
        if (check_step < 0) return false;
        int s = slot_for(check_step);
        if (pending_step[s] != check_step) return false;
        cudaError_t q = blocking ? cudaEventSynchronize(ready[s]) : cudaEventQuery(ready[s]);
        if (q == cudaErrorNotReady) return false;
        TORCH_CHECK(q == cudaSuccess, "Pair count event for step ", check_step, ": ", cudaGetErrorString(q));
        out_pairs = host_counts[s];
        out_overflow = host_flags[s];
        pending_step[s] = -1;
        return true;
    }
};

struct PersistentBinningWorkspace {
    at::Tensor keys_a;       // [pair_cap] int64 (uint64)
    at::Tensor keys_b;       // [pair_cap] int64 (uint64)
    at::Tensor pair_ids;     // [pair_cap] int32
    at::Tensor sort_temp;    // [sort_temp_bytes] uint8
    at::Tensor d_pair_count; // [1] int32
    at::Tensor d_overflow;   // [1] uint32
    at::Tensor offsets;      // [max_tiles] int32
    at::Tensor tile_ranges;  // [max_tiles * 2] uint32
    int pair_capacity = 0;
    int max_tiles = 0;

    void ensure(int need_pairs, int need_tiles, const at::TensorOptions& opts) {
        if (need_pairs > pair_capacity) {
            int cap = std::max(need_pairs, std::max(524288, int(pair_capacity * 1.5)));
            keys_a = at::empty({cap}, opts.dtype(at::kLong));
            keys_b = at::empty({cap}, opts.dtype(at::kLong));
            pair_ids = at::empty({cap}, opts.dtype(at::kInt));
            int max_blocks = (cap + 2047) / 2048 + 2;
            int64_t bytes = 4096 + int64_t(max_blocks) * 256 * sizeof(uint32_t);
            sort_temp = at::zeros({bytes}, opts.dtype(at::kByte));
            pair_capacity = cap;
        }
        if (need_tiles > max_tiles) {
            int tcap = std::max(need_tiles, 32768);
            offsets = at::empty({tcap}, opts.dtype(at::kInt));
            tile_ranges = at::empty({tcap * 2}, opts.dtype(at::kInt));
            max_tiles = tcap;
        }
        if (!d_pair_count.defined()) {
            d_pair_count = at::zeros({1}, opts.dtype(at::kInt));
            d_overflow = at::zeros({1}, opts.dtype(at::kInt));
        }
    }
};

}  // namespace lite_raster
