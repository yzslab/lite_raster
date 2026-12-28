#pragma once
// Unified 24-bit decoupled-lookback device-count radix sort + fused tile-range & tie ranking.
// Works directly on device-side pair counts (zero host sync) and supports both standard
// hyperbolic depth quantization and sort-perturbed camera keys (sort_direction / sort_keys).

#include <cuda_runtime.h>
#include "radix_agents.cuh"
#include <cstdint>
#include <type_traits>

namespace lite_raster {

constexpr int kRadixThreads = 256;
constexpr int kRadixItemsPerThread = 16;
constexpr int kRadixBlockItems = kRadixThreads * kRadixItemsPerThread;  // 4096 (matches CUB Onesweep!)
constexpr int kRadixBins = 256;

// Quantize positive depth (or perturbed monotonic sort key) into `depth_bits` unsigned bins.
__device__ __forceinline__ uint32_t quantize_depth_extent(float z, float extent, int depth_bits) {
    const float clamped = fmaxf(z, 0.f);
    const uint32_t max_bin = (1u << depth_bits) - 1u;
    const float ratio = __fdividef(clamped, clamped + extent);
    const uint32_t q = static_cast<uint32_t>(ratio * float(1u << depth_bits));
    return q < max_bin ? q : max_bin;
}

// Recover FP32 sort_z from the monotonic uint32 sort_key written by fused_projection.cu.
__device__ __forceinline__ float decode_sort_key_float(uint32_t key) {
    const uint32_t mask = (key & 0x80000000u) ? 0x80000000u : 0xffffffffu;
    return __uint_as_float(key ^ mask);
}

__device__ __forceinline__ uint32_t quantize_sort_depth(const float* depths, const uint32_t* sort_keys,
                                                        int idx, float extent, int depth_bits) {
    const float z = sort_keys ? decode_sort_key_float(sort_keys[idx]) : depths[idx];
    return quantize_depth_extent(z, extent, depth_bits);
}

// Pack 64-bit sort key: [tile_id (top tile_bits) | quantized_depth (depth_bits) | local_row (32)]
// where tile_bits + depth_bits == 32. Sorting bits [40..63] (24 bits, 3 passes) sorts all tile_bits
// plus the top (24 - tile_bits) bits of quantized_depth, leaving low 8 bits + local_row for tie rank.
__device__ __forceinline__ uint64_t pack_tile_depth_key(uint32_t tile_id, uint32_t q_depth,
                                                        uint32_t local_row, int depth_bits) {
    const uint64_t hi = (uint64_t(tile_id) << depth_bits) | uint64_t(q_depth);
    return (hi << 32) | uint64_t(local_row);
}

namespace qsort_detail {

constexpr uint32_t kLookbackEpoch = 1u << 29;
constexpr int kPreviousTileCount = 3;
constexpr int kTileEpoch = 4;

__device__ __forceinline__ void st_release_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

struct SortTempLayout {
    uint32_t* hist;          // 3 * 256 uint32
    uint32_t* block_counter; // 3 uint32 (one per pass)
    uint32_t* states;        // 3 * max_blocks * 256 uint32 (one contiguous buffer cleared ONCE!)
    int max_blocks;
};

__host__ __device__ __forceinline__ size_t sort_temp_bytes(int max_items) {
    const int max_blocks = (max_items + kRadixBlockItems - 1) / kRadixBlockItems + 1;
    const size_t header = 4096;
    const size_t states = size_t(3) * size_t(max_blocks) * kRadixBins * sizeof(uint32_t);
    return header + states;
}

__host__ __device__ __forceinline__ SortTempLayout bind_temp(void* temp, int max_items) {
    auto* base = static_cast<uint8_t*>(temp);
    SortTempLayout l{};
    l.hist = reinterpret_cast<uint32_t*>(base);
    l.block_counter = reinterpret_cast<uint32_t*>(base + 3072);
    l.states = reinterpret_cast<uint32_t*>(base + 4096);
    l.max_blocks = (max_items + kRadixBlockItems - 1) / kRadixBlockItems + 1;
    return l;
}

// Unified prologue clear: zeroes hist (3*256), block_counter (3), lookback states for passes 1 & 2,
// and optionally tile_ranges (eliminating a separate cudaMemsetAsync graph node!).
__global__ void clear_sort_prologue_kernel(uint32_t* __restrict__ hist,
                                           uint32_t* __restrict__ counters,
                                           uint32_t* __restrict__ states,
                                           const int* __restrict__ d_count,
                                           int capacity,
                                           int max_blocks,
                                           uint2* __restrict__ d_ranges,
                                           int total_tiles,
                                           bool epoch_states) {
    if (blockIdx.x == 0) {
        for (int i = threadIdx.x; i < 3 * kRadixBins; i += blockDim.x) hist[i] = 0u;
        if (threadIdx.x < 3) counters[threadIdx.x] = 0u;
    }
    const int raw_n = d_count ? *d_count : capacity;
    const int n = (raw_n > 0 && raw_n <= capacity) ? raw_n : 0;
    const int pass_blocks = (n + kRadixBlockItems - 1) / kRadixBlockItems;
    const int pass_u4 = (pass_blocks * kRadixBins) >> 2;
    const int stride_u4 = (max_blocks * kRadixBins) >> 2;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    uint4* s4 = reinterpret_cast<uint4*>(states);
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    // Pass 0 is order-free (never uses states), so only clear passes 1 & 2!
    const int previous_u4 = epoch_states ? int(counters[kPreviousTileCount]) * kRadixBins / 4 : 0;
    for (int i = previous_u4 + tid; i < pass_u4; i += stride) {
        s4[stride_u4 + i] = zero;
        s4[2 * stride_u4 + i] = zero;
    }
    if (d_ranges && total_tiles > 0) {
        const int r_u4 = total_tiles >> 1;
        uint4* r4 = reinterpret_cast<uint4*>(d_ranges);
        for (int i = tid; i < r_u4; i += stride) r4[i] = zero;
        if ((total_tiles & 1) && tid == 0) d_ranges[total_tiles - 1] = make_uint2(0u, 0u);
    }
}

// 4-way bank-replicated 3-pass histogram + fused last-block exclusive prefix scan!
__global__ __launch_bounds__(256)
void histogram_3pass_kernel(const uint64_t* __restrict__ keys,
                            const int* __restrict__ d_count,
                            int capacity,
                            uint32_t* __restrict__ global_hist,
                            uint32_t* __restrict__ d_done,
                            bool epoch_states) {
    __shared__ bool s_last_block;
    const int tid = threadIdx.x;
    const int raw_n = d_count ? *d_count : capacity;
    const int n = (raw_n > 0 && raw_n <= capacity) ? raw_n : 0;
#ifdef LITE_PARITY_SORT_EPOCH_STATES
    if (blockIdx.x == 0 && tid == 0) {
        d_done[kPreviousTileCount] = epoch_states ? (n + kRadixBlockItems - 1) / kRadixBlockItems : 0u;
        d_done[kTileEpoch] = epoch_states ? (d_done[kTileEpoch] ^ kLookbackEpoch) : 0u;
    }
#endif
#ifdef LITE_PARITY_TILED_SORT_HISTOGRAM
    using Histogram = radix::Histogram<uint64_t, 256, 16>;
    __shared__ typename Histogram::TempStorage storage;
    Histogram histogram(storage, reinterpret_cast<int*>(global_hist), keys, n, 40, 64);
#ifdef LITE_PARITY_PREFETCH_SORT_HISTOGRAM
    typename Histogram::bit_ordered_type current[Histogram::ITEMS_PER_THREAD];
    typename Histogram::bit_ordered_type following[Histogram::ITEMS_PER_THREAD];
    const int first = int(blockIdx.x) * Histogram::TILE_ITEMS;
    const int stride = int(gridDim.x) * Histogram::TILE_ITEMS;
    if (first < n) histogram.LoadTileKeys(first, current);
    histogram.Init();
    __syncthreads();
    for (int offset = first; offset < n; offset += stride) {
        const int next = offset + stride;
        if (next < n) histogram.LoadTileKeys(next, following);
        histogram.AccumulateSharedHistograms(offset, current);
        if (next < n) {
            #pragma unroll
            for (int item = 0; item < Histogram::ITEMS_PER_THREAD; ++item)
                current[item] = following[item];
        }
    }
    __syncthreads();
    histogram.AccumulateGlobalHistograms();
#else
    histogram.Process();
#endif
#else
    __shared__ uint32_t sh0[4][kRadixBins];
    __shared__ uint32_t sh1[4][kRadixBins];
    __shared__ uint32_t sh2[4][kRadixBins];
    const int bank = (tid >> 5) & 3;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        sh0[b][tid] = 0u;
        sh1[b][tid] = 0u;
        sh2[b][tid] = 0u;
    }
    __syncthreads();

    const int n2 = n >> 1;
    const ulonglong2* k2 = reinterpret_cast<const ulonglong2*>(keys);
    const int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + tid; idx < n2; idx += stride) {
        const ulonglong2 pair = k2[idx];
        const uint64_t a = pair.x;
        const uint64_t b = pair.y;
        atomicAdd(&sh0[bank][(a >> 40) & 255u], 1u);
        atomicAdd(&sh1[bank][(a >> 48) & 255u], 1u);
        atomicAdd(&sh2[bank][(a >> 56) & 255u], 1u);
        atomicAdd(&sh0[bank][(b >> 40) & 255u], 1u);
        atomicAdd(&sh1[bank][(b >> 48) & 255u], 1u);
        atomicAdd(&sh2[bank][(b >> 56) & 255u], 1u);
    }
    if ((n & 1) && blockIdx.x == 0 && tid == 0) {
        const uint64_t k = keys[n - 1];
        atomicAdd(&sh0[0][(k >> 40) & 255u], 1u);
        atomicAdd(&sh1[0][(k >> 48) & 255u], 1u);
        atomicAdd(&sh2[0][(k >> 56) & 255u], 1u);
    }
    __syncthreads();

    const uint32_t v0 = sh0[0][tid] + sh0[1][tid] + sh0[2][tid] + sh0[3][tid];
    const uint32_t v1 = sh1[0][tid] + sh1[1][tid] + sh1[2][tid] + sh1[3][tid];
    const uint32_t v2 = sh2[0][tid] + sh2[1][tid] + sh2[2][tid] + sh2[3][tid];
    if (v0) atomicAdd(&global_hist[0 * kRadixBins + tid], v0);
    if (v1) atomicAdd(&global_hist[1 * kRadixBins + tid], v1);
    if (v2) atomicAdd(&global_hist[2 * kRadixBins + tid], v2);
#endif

    __threadfence();
    __syncthreads();
    if (tid == 0) s_last_block = (atomicAdd(d_done, 1u) == static_cast<uint32_t>(gridDim.x - 1));
    __syncthreads();
    if (!s_last_block) return;
    __threadfence();

    // Warps 0, 1, 2 scan global_hist[0..2] in parallel (8 bins/lane via uint4 -> ZERO __syncthreads!)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (warp < 3) {
        uint4* lane_bins = reinterpret_cast<uint4*>(global_hist + warp * kRadixBins) + 2 * lane;
        const uint4 lo = __ldcg(lane_bins);
        const uint4 hi = __ldcg(lane_bins + 1);
        const uint32_t lane_tot = lo.x + lo.y + lo.z + lo.w + hi.x + hi.y + hi.z + hi.w;
        uint32_t inc = lane_tot;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, inc, d);
            if (lane >= d) inc += up;
        }
        uint32_t run = inc - lane_tot;
        uint4 olo, ohi;
        olo.x = run; run += lo.x; olo.y = run; run += lo.y; olo.z = run; run += lo.z; olo.w = run; run += lo.w;
        ohi.x = run; run += hi.x; ohi.y = run; run += hi.y; ohi.z = run; run += hi.z; ohi.w = run;
        lane_bins[0] = olo;
        lane_bins[1] = ohi;
    }
}

// Order-free Pass 0 (bits 40..47): 15 items/thread (3,840 keys/block) direct smem atomic scatter!
// Zero warp_hist, zero __match_any_sync, zero lookback spin-wait!
constexpr int kFirstPassItems = 15;
constexpr int kFirstPassTile = kFirstPassItems * kRadixThreads;  // 3840

__global__ __launch_bounds__(kRadixThreads)
void order_free_pass40_kernel(const uint64_t* __restrict__ keys_in,
                              uint64_t* __restrict__ keys_out,
                              const int* __restrict__ d_count,
                              int capacity,
                              uint32_t* __restrict__ global_hist_pass0) {
    const int raw_n = d_count ? *d_count : capacity;
    const int n = (raw_n > 0 && raw_n <= capacity) ? raw_n : 0;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ uint64_t smem_keys[kFirstPassTile];
    __shared__ uint32_t s_slots[kRadixBins];
    __shared__ int32_t s_shift[kRadixBins];
    __shared__ uint32_t scan_warp_sums[8];

    for (int tile = blockIdx.x; tile * kFirstPassTile < n; tile += gridDim.x) {
        const int block_start = tile * kFirstPassTile;
        const int valid_count = min(kFirstPassTile, n - block_start);

        uint64_t item_keys[kFirstPassItems];
        #pragma unroll
        for (int u = 0; u < kFirstPassItems; ++u) {
            const int at = u * kRadixThreads + tid;
            item_keys[u] = (at < valid_count) ? keys_in[block_start + at] : 0ull;
        }

        s_slots[tid] = 0u;
        __syncthreads();
        #pragma unroll
        for (int u = 0; u < kFirstPassItems; ++u) {
            if (u * kRadixThreads + tid < valid_count) {
                atomicAdd(&s_slots[(item_keys[u] >> 40) & 255u], 1u);
            }
        }
        __syncthreads();

        const uint32_t mine = s_slots[tid];
        const uint32_t first_out = mine ? atomicAdd(&global_hist_pass0[tid], mine) : 0u;

        uint32_t v = mine;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, v, d);
            if (lane >= d) v += up;
        }
        if (lane == 31) scan_warp_sums[warp] = v;
        __syncthreads();
#ifdef LITE_PARITY_RESIDENT_ORDER_FREE_PASS
        const uint32_t warp_count = lane < 8 ? scan_warp_sums[lane] : 0u;
        uint32_t through = warp_count;
        #pragma unroll
        for (int offset = 1; offset < 8; offset <<= 1) {
            const uint32_t other = __shfl_up_sync(0xffffffffu, through, offset);
            if (lane >= offset) through += other;
        }
        const uint32_t first_local = __shfl_sync(0xffffffffu, through - warp_count, warp) + v - mine;
#else
        if (warp == 0) {
            uint32_t ws = (lane < 8) ? scan_warp_sums[lane] : 0u;
            #pragma unroll
            for (int d = 1; d < 8; d <<= 1) {
                const uint32_t up = __shfl_up_sync(0xffffffffu, ws, d);
                if (lane >= d) ws += up;
            }
            if (lane < 8) scan_warp_sums[lane] = ws;
        }
        __syncthreads();
        const uint32_t first_local = (warp > 0 ? scan_warp_sums[warp - 1] : 0u) + v - mine;
#endif
        s_slots[tid] = first_local;
        s_shift[tid] = static_cast<int32_t>(first_out) - static_cast<int32_t>(first_local);
        __syncthreads();

        #pragma unroll
        for (int u = 0; u < kFirstPassItems; ++u) {
            if (u * kRadixThreads + tid < valid_count) {
                const uint32_t pos = atomicAdd(&s_slots[(item_keys[u] >> 40) & 255u], 1u);
                smem_keys[pos] = item_keys[u];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int u = 0; u < kFirstPassItems; ++u) {
            const int at = u * kRadixThreads + tid;
            if (at < valid_count) {
                const uint64_t key = smem_keys[at];
                keys_out[at + s_shift[(key >> 40) & 255u]] = key;
            }
        }
        __syncthreads();
    }
}

// Convert the 3 histograms to exclusive prefix sums in-place.
__global__ void scan_3hist_kernel(uint32_t* __restrict__ global_hist) {
    const int pass = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ uint32_t warp_sums[8];
    uint32_t val = global_hist[pass * kRadixBins + tid];
    const uint32_t orig = val;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, val, d);
        if (lane >= d) val += up;
    }
    if (lane == 31) warp_sums[warp] = val;
    __syncthreads();
    if (warp == 0) {
        uint32_t ws = (lane < 8) ? warp_sums[lane] : 0u;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, ws, d);
            if (lane >= d) ws += up;
        }
        if (lane < 8) warp_sums[lane] = ws;
    }
    __syncthreads();
    const uint32_t prefix = (warp > 0 ? warp_sums[warp - 1] : 0u) + val - orig;
    global_hist[pass * kRadixBins + tid] = prefix;
}

__global__ void clear_lookback_states_kernel(uint32_t* __restrict__ states,
                                             const int* __restrict__ d_count,
                                             int capacity) {
    const int raw_n = d_count ? *d_count : capacity;
    const int n = (raw_n > 0 && raw_n <= capacity) ? raw_n : 0;
    const int num_blocks = (n + kRadixBlockItems - 1) / kRadixBlockItems;
    const int total_u32 = num_blocks * kRadixBins;
    const int total_u4 = (total_u32 + 3) >> 2;
    auto* dst4 = reinterpret_cast<uint4*>(states);
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total_u4; i += stride) {
        dst4[i] = make_uint4(0u, 0u, 0u, 0u);
    }
}

// CUB AgentRadixSortOnesweep (256 threads x 16 items = 4096 keys/block, RADIX_RANK_MATCH_EARLY_COUNTS_ANY,
// BLOCK_SCAN_RAKING_MEMOIZE) for passes 1 and 2.
using OnesweepAgent = radix::StableOnesweep<uint64_t, cub::NullType, kRadixThreads, kRadixItemsPerThread>;
static_assert(OnesweepAgent::TILE_ITEMS == kRadixBlockItems, "CUB Onesweep tile size must match kRadixBlockItems");

#if defined(LITE_PARITY_SORT_LOOKBACK_WINDOW) || defined(LITE_PARITY_SORT_EPOCH_STATES)
template <bool EpochStates>
struct SortTileCounts {
    OnesweepAgent& agent;
    int (&counts)[1];
    uint32_t epoch;
    static constexpr bool EMPTY = false;

    __device__ __forceinline__ void operator()(int (&local)[1]) {
        counts[0] = local[0];
        auto* state = reinterpret_cast<uint32_t*>(agent.d_lookback);
        auto* word = state + agent.block_idx * kRadixBins + agent.ThreadBin(0);
        const uint32_t value = epoch | uint32_t(local[0]) | uint32_t(OnesweepAgent::LOOKBACK_PARTIAL_MASK);
        if constexpr (EpochStates)
            asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(word), "r"(value) : "memory");
        else
            st_release_u32(word, value);
    }
};

template <bool EpochStates>
__device__ __forceinline__ uint32_t load_lookback_word(const uint32_t* word) {
    if constexpr (EpochStates) {
        uint32_t state;
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(state) : "l"(word) : "memory");
        return state;
    }
    return ld_acquire_u32(word);
}

template <bool EpochStates>
__device__ __forceinline__ void process_lookback_window(OnesweepAgent& agent, uint32_t epoch) {
    static_assert(OnesweepAgent::BINS_PER_THREAD == 1);
    constexpr int window = 4;
    OnesweepAgent::bit_ordered_type keys[OnesweepAgent::ITEMS_PER_THREAD];
    int ranks[OnesweepAgent::ITEMS_PER_THREAD];
    int exclusive[1];
    int counts[1];
    agent.LoadKeys(agent.block_idx * kRadixBlockItems, keys);
    OnesweepAgent::BlockRadixRankT(agent.s.rank_temp_storage).RankKeys(
        keys, ranks, agent.digit_extractor(), exclusive, SortTileCounts<EpochStates>{agent, counts, epoch});
    __syncthreads();
    agent.ScatterKeysShared(keys, ranks);
    agent.LoadBinsToOffsetsGlobal(exclusive);

    const int bin = agent.ThreadBin(0);
    auto* states = reinterpret_cast<uint32_t*>(agent.d_lookback) + bin;
    uint32_t prior = 0;
    bool complete = agent.block_idx == 0;
    for (int tile = agent.block_idx - 1; !complete; tile -= window) {
        uint32_t adjacent[window];
        #pragma unroll
        for (int offset = 0; offset < window; ++offset) {
            const int index = tile - offset;
            adjacent[offset] = index >= 0 ? load_lookback_word<EpochStates>(states + index * kRadixBins) : 0u;
        }
        #pragma unroll
        for (int offset = 0; offset < window; ++offset) {
            if (complete) continue;
            const int index = tile - offset;
            uint32_t state = adjacent[offset];
            constexpr uint32_t kind = uint32_t(OnesweepAgent::LOOKBACK_KIND_MASK);
            while ((state & kind) == 0u || (EpochStates && (state & kLookbackEpoch) != epoch))
                state = load_lookback_word<EpochStates>(states + index * kRadixBins);
            constexpr uint32_t value_mask = uint32_t(OnesweepAgent::LOOKBACK_VALUE_MASK)
                & (EpochStates ? ~kLookbackEpoch : ~0u);
            prior += state & value_mask;
            complete = index == 0 || (state & uint32_t(OnesweepAgent::LOOKBACK_GLOBAL_MASK)) != 0u;
        }
    }
    auto* word = states + agent.block_idx * kRadixBins;
    const uint32_t next = epoch | (prior + uint32_t(counts[0])) | uint32_t(OnesweepAgent::LOOKBACK_GLOBAL_MASK);
    if constexpr (EpochStates)
        asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(word), "r"(next) : "memory");
    else
        st_release_u32(word, next);
    agent.s.global_offsets[bin] += prior;
    agent.UpdateBinsGlobal(counts, exclusive);
    __syncthreads();
    agent.ScatterKeysGlobal();
}
#endif

template <int SHIFT, bool EpochStates = false>
__global__ __launch_bounds__(kRadixThreads)
void onesweep_pass_kernel(const uint64_t* __restrict__ keys_in,
                          uint64_t* __restrict__ keys_out,
                          const int* __restrict__ d_count,
                          int capacity,
                          const uint32_t* __restrict__ global_hist_pass,
                          uint32_t* __restrict__ states,
                          uint32_t* __restrict__ block_counter,
                          const uint32_t* __restrict__ control) {
    const int raw_n = d_count ? *d_count : capacity;
    const int n = (raw_n > 0 && raw_n <= capacity) ? raw_n : 0;
    if (n <= 0) return;

    __shared__ typename OnesweepAgent::TempStorage temp_storage;
    for (;;) {
        OnesweepAgent agent(
            temp_storage,
            reinterpret_cast<int*>(states),
            reinterpret_cast<int*>(block_counter),
            nullptr,
            reinterpret_cast<const int*>(global_hist_pass),
            keys_out,
            keys_in,
            nullptr,
            nullptr,
            n,
            SHIFT,
            8);
        if (static_cast<int64_t>(agent.block_idx) * static_cast<int64_t>(kRadixBlockItems) >= static_cast<int64_t>(n)) {
            return;
        }
#ifdef LITE_PARITY_SORT_EPOCH_STATES
        if constexpr (EpochStates) {
            process_lookback_window<true>(agent, control[kTileEpoch]);
        } else
#endif
#ifdef LITE_PARITY_SORT_LOOKBACK_WINDOW
            process_lookback_window<false>(agent, 0u);
#else
            agent.Process();
#endif
#ifdef LITE_PARITY_PERSISTENT_SORT
        __syncthreads();
#else
        if constexpr (!EpochStates) return;
        __syncthreads();
#endif
    }
}

// O(1) warp-ballot 8-bit tie-depth comparison across 32 lanes (LSB -> MSB).
template <bool CompareEqual = true, bool Compact = false>
__device__ __forceinline__ void warp_cmp_u8(uint32_t lane_val, uint32_t my_val,
                                            const uint32_t (&target_masks)[8],
                                            uint32_t& out_lt, uint32_t& out_eq) {
    uint32_t lt = 0u;
    uint32_t eq = 0xffffffffu;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        uint32_t masked;
        asm("and.b32 %0, %1, %2;" : "=r"(masked) : "r"(lane_val), "r"(1u << b));
        const uint32_t ones = __ballot_sync(0xffffffffu, masked != 0u);
        if constexpr (Compact) {
            const uint32_t mask = target_masks[b];
            // Carry the lower-bit comparison when the current bits agree.
            asm("lop3.b32 %0, %1, %2, %3, 0xb2;" : "=r"(lt) : "r"(lt), "r"(ones), "r"(mask));
            if constexpr (CompareEqual) eq &= ~(mask ^ ones);
        } else {
            const uint32_t my_one = ((my_val >> b) & 1u) ? 0xffffffffu : 0u;
            const uint32_t same = ~(my_one ^ ones);
            lt = (my_one & ~ones) | (same & lt);
            if constexpr (CompareEqual) eq &= same;
        }
    }
    out_lt = lt;
    out_eq = eq;
}

__device__ __forceinline__ uint32_t warp_tie_gid_rank(uint32_t same_mask, uint32_t before_mask,
                                                      uint32_t lane_gid, uint32_t my_gid) {
    uint32_t rank = 0u;
    while (__any_sync(0xffffffffu, same_mask != 0u)) {
        const int src = same_mask ? (__ffs(same_mask) - 1) : 0;
        const uint32_t other = __shfl_sync(0xffffffffu, lane_gid, src);
        if (same_mask) {
            rank += (other < my_gid) || (other == my_gid && (((before_mask >> src) & 1u) != 0u));
            same_mask &= same_mask - 1u;
        }
    }
    return rank;
}

__device__ __forceinline__ void write_ranked_id(int* ids, int position, int row) {
#ifdef LITE_PARITY_CACHED_TIE_KEYS
    ids[position] = row;
#else
    __stcs(ids + position, row);
#endif
}

__device__ __forceinline__ void emit_dense_tile_offsets(
        int i, int n, uint32_t cur_tile, uint32_t prev_tile, int total_tiles, int* offsets, uint2* d_ranges) {
    if (i == 0) {
        for (uint32_t t = 0; t <= cur_tile && t < static_cast<uint32_t>(total_tiles); ++t) {
            if (offsets) offsets[t] = 0;
            if (d_ranges) {
                d_ranges[t].x = 0u;
                if (t < cur_tile) d_ranges[t].y = 0u;
            }
        }
    } else if (cur_tile != prev_tile) {
        if (d_ranges && prev_tile < static_cast<uint32_t>(total_tiles)) {
            d_ranges[prev_tile].y = static_cast<uint32_t>(i);
        }
        for (uint32_t t = prev_tile + 1u; t <= cur_tile && t < static_cast<uint32_t>(total_tiles); ++t) {
            if (offsets) offsets[t] = i;
            if (d_ranges) {
                d_ranges[t].x = static_cast<uint32_t>(i);
                if (t < cur_tile) d_ranges[t].y = static_cast<uint32_t>(i);
            }
        }
    }
    if (i == n - 1) {
        if (d_ranges && cur_tile < static_cast<uint32_t>(total_tiles)) {
            d_ranges[cur_tile].y = static_cast<uint32_t>(n);
        }
        for (uint32_t t = cur_tile + 1u; t < static_cast<uint32_t>(total_tiles); ++t) {
            if (offsets) offsets[t] = n;
            if (d_ranges) d_ranges[t] = make_uint2(static_cast<uint32_t>(n), static_cast<uint32_t>(n));
        }
    }
}

// Identify tile ranges and rank ties by their low 40 bits.
// Sessions use precleared ranges and camera-major Gaussian IDs.
template <bool GlobalIdsAndPreclearedRanges = false, int FixedDepthBits = 0>
#if defined(LITE_PARITY_RANK_COMPACT_WORKSPACE) && !defined(LITE_RASTER_RGB_PORTABLE_GPU)
__global__ __launch_bounds__(256, (GlobalIdsAndPreclearedRanges ? 5 : 1))
#else
__global__ __launch_bounds__(256)
#endif
void identify_ranges_and_rank_ties_kernel(const uint64_t* __restrict__ keys,
                                          const int* __restrict__ d_count,
                                          int capacity,
                                          int total_tiles,
                                          int tiles_per_cam,
                                          int stride_rows,
                                          int runtime_depth_bits,
                                          int* __restrict__ offsets,
                                          int* __restrict__ ids,
                                          uint2* __restrict__ d_ranges) {
    const int depth_bits = FixedDepthBits == 0 ? runtime_depth_bits : FixedDepthBits;
    const int raw_n = d_count ? *d_count : capacity;
    const int n = (raw_n > 0 && raw_n <= capacity) ? raw_n : 0;
#ifdef LITE_PARITY_RANK_COMPACT_WORKSPACE
    constexpr bool Compact = GlobalIdsAndPreclearedRanges;
#else
    constexpr bool Compact = false;
#endif
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    if (n == 0) {
        if (!GlobalIdsAndPreclearedRanges && offsets) {
            for (int t = blockIdx.x * 256 + threadIdx.x; t < total_tiles; t += gridDim.x * 256) {
                offsets[t] = 0;
                if (d_ranges) d_ranges[t] = make_uint2(0u, 0u);
            }
        }
        return;
    }

    const uint64_t kSentinel = ~0ull;
    const int stride = gridDim.x * 256;
    const int first = blockIdx.x * 256 + warp * 32;
    const uint32_t tile_mask = depth_bits == 32 ? 0u : ~0u << depth_bits;
    uint64_t ahead = kSentinel;
    if constexpr (GlobalIdsAndPreclearedRanges) {
#ifdef LITE_PARITY_CACHED_TIE_KEYS
        if (first + lane < n) ahead = keys[first + lane];
#else
        if (first + lane < n) ahead = __ldcs(keys + first + lane);
#endif
    }
    for (int base_w = first; base_w < n; base_w += stride) {
        const int i = base_w + lane;
        const bool valid = (i < n);
        const uint64_t cur = GlobalIdsAndPreclearedRanges ? ahead
            : (valid ? __ldcs(keys + i) : kSentinel);
        if constexpr (GlobalIdsAndPreclearedRanges) {
#ifdef LITE_PARITY_CACHED_TIE_KEYS
            ahead = i < n - stride ? keys[i + stride] : kSentinel;
#else
            ahead = i < n - stride ? __ldcs(keys + i + stride) : kSentinel;
#endif
        }
        const uint32_t top = static_cast<uint32_t>(cur >> 32);
#ifdef LITE_PARITY_CACHED_TIE_KEYS
        const uint32_t prev = valid && i > 0 ? uint32_t(keys[i - 1] >> 32) : top;
        const uint32_t next = valid && i + 1 < n ? uint32_t(keys[i + 1] >> 32) : 0xffffffffu;
#else
        const uint32_t up = __shfl_up_sync(0xffffffffu, top, 1);
        const uint32_t down = __shfl_down_sync(0xffffffffu, top, 1);
        const uint32_t prev = lane > 0 ? up : (base_w > 0 ? uint32_t(keys[base_w - 1] >> 32) : top);
        const uint32_t next = lane < 31 ? down : (i + 1 < n ? uint32_t(keys[i + 1] >> 32) : 0xffffffffu);
#endif

        const int shift = min(31, depth_bits);
        const uint32_t cur_tile = depth_bits == 32 ? 0u : top >> shift;
        const uint32_t prev_tile = i == 0 || depth_bits == 32 ? 0u : prev >> shift;
        const uint32_t next_tile = i + 1 < n ? (depth_bits == 32 ? 0u : next >> shift) : 0xffffffffu;

        bool tie_prev, tie_next;
#if defined(LITE_PARITY_FUSE_RANGE_TIE_TEST) || defined(LITE_PARITY_RANK_COMPACT_WORKSPACE)
        if constexpr (GlobalIdsAndPreclearedRanges) {
            const uint32_t before_delta = top ^ prev;
            const uint32_t after_delta = top ^ next;
            const bool starts = i == 0 || (Compact ? (before_delta & tile_mask) != 0u : cur_tile != prev_tile);
            const bool ends = i + 1 >= n || (Compact ? (after_delta & tile_mask) != 0u : cur_tile != next_tile);
            const bool active = valid && cur_tile < static_cast<uint32_t>(total_tiles);
            if (active && starts) d_ranges[cur_tile].x = static_cast<uint32_t>(i);
            if (active && ends) d_ranges[cur_tile].y = static_cast<uint32_t>(i + 1);
            if constexpr (FixedDepthBits >= 8) {
                // Equal high 24 bits also imply equal tiles at these depths.
                tie_prev = active && i > 0 && before_delta <= 0xffu;
                tie_next = active && i + 1 < n && after_delta <= 0xffu;
            } else {
                tie_prev = active && !starts && before_delta <= 0xffu;
                tie_next = active && !ends && after_delta <= 0xffu;
            }
        } else
#endif
        {
        // 1. Tile boundary emission
        if (valid) {
            if (GlobalIdsAndPreclearedRanges || (!offsets && d_ranges)) {
                if (cur_tile < static_cast<uint32_t>(total_tiles)) {
                    if (i == 0 || cur_tile != prev_tile) d_ranges[cur_tile].x = static_cast<uint32_t>(i);
                    if (i + 1 == n || cur_tile != next_tile) d_ranges[cur_tile].y = static_cast<uint32_t>(i + 1);
                }
            } else {
                emit_dense_tile_offsets(i, n, cur_tile, prev_tile, total_tiles, offsets, d_ranges);
            }
        }

        tie_prev = valid && (i > 0) && ((prev >> 8) == (top >> 8));
        tie_next = valid && (i + 1 < n) && ((next >> 8) == (top >> 8));
        }

        // 2. O(1) warp-ballot low-40-bit tie ranking within identical top-24-bit bucket (cur >> 40)
        const uint32_t hi24 = top >> 8;
        const uint32_t tie_d = top & 0xffu;
        const uint32_t gid_lo = static_cast<uint32_t>(cur & 0xffffffffu);
        const int row_id = (!GlobalIdsAndPreclearedRanges && tiles_per_cam > 0 && stride_rows > 0)
            ? (static_cast<int>(cur_tile / static_cast<uint32_t>(tiles_per_cam)) * stride_rows + static_cast<int>(gid_lo))
            : static_cast<int>(gid_lo);

        const bool tied = tie_prev || tie_next;

        int dst_slot = i;
        if (__any_sync(0xffffffffu, tied)) {
#ifdef LITE_PARITY_PAIR_TIE_RANK
            const uint32_t crosses_boundary = __shfl_sync(0xffffffffu, uint32_t(tie_prev), 0)
                                            | __shfl_sync(0xffffffffu, uint32_t(tie_next), 31);
            const bool has_long_run = __any_sync(0xffffffffu, tie_prev && tie_next);
            if (!crosses_boundary && !has_long_run) {
                const int neighbor = lane + int(tie_next) - int(tie_prev);
                const uint64_t other = __shfl_sync(0xffffffffu, static_cast<unsigned long long>(cur), neighbor);
                dst_slot += int(tie_next && cur > other) - int(tie_prev && cur < other);
                if (valid) write_ranked_id(ids, dst_slot, row_id);
                continue;
            }
#endif
            int head;
            uint32_t run_mask;
            bool crosses_left;
            if constexpr (GlobalIdsAndPreclearedRanges && FixedDepthBits >= 8) {
                // The radix pass groups identical high 24-bit keys. Keep tail
                // lanes out of the last valid group, including the max key.
                const uint32_t group = __match_any_sync(0xffffffffu, valid ? hi24 : 0x1000000u);
                head = __ffs(group) - 1;
                run_mask = tied ? group : 0u;
                crosses_left = __shfl_sync(0xffffffffu, int(tie_prev), 0);
            } else {
                const uint32_t starts_run = __ballot_sync(0xffffffffu, !tie_prev);
                const uint32_t heads = starts_run | 1u;
                const uint32_t upto = 0xffffffffu >> (31 - lane);
                head = 31 - __clz(static_cast<int>(heads & upto));
                const uint32_t later = heads & ~upto;
                run_mask = tied ? (((later & (0u - later)) - 1u) & (0u - (1u << head))) : 0u;
                crosses_left = (starts_run & 1u) == 0u;
            }
            const uint32_t self = 1u << lane;

            // The local and neighboring warps all compare with the same target depth.
            uint32_t target_masks[8];
            if constexpr (Compact) {
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const uint32_t msb = tie_d << (31 - b);
                    asm("shr.s32 %0, %1, 31;" : "=r"(target_masks[b]) : "r"(msb));
                }
            }

            uint32_t lt, eq;
#ifdef LITE_PARITY_MATCH_TIE_RANK
            warp_cmp_u8<false, Compact>(tie_d, tie_d, target_masks, lt, eq);
            eq = __match_any_sync(0xffffffffu, tie_d);
#else
            warp_cmp_u8<true, Compact>(tie_d, tie_d, target_masks, lt, eq);
#endif
            uint32_t rank = __popc(lt & run_mask)
                          + warp_tie_gid_rank(eq & run_mask & ~self, self - 1u, gid_lo, gid_lo);
            int start = base_w + head;
            const bool first_run = tied && (head == 0);
            const bool last_run = tied && ((run_mask >> 31) != 0u);

            if (crosses_left) {
                const uint32_t ref_hi = __shfl_sync(0xffffffffu, hi24, 0);
                for (int c = base_w; c > 0; ) {
                    c -= 32;
                    const uint64_t ok = keys[c + lane];
                    const uint32_t m = __ballot_sync(0xffffffffu, static_cast<uint32_t>(ok >> 40) == ref_hi);
                    const uint32_t part = first_run ? m : 0u;
                    warp_cmp_u8<true, Compact>(static_cast<uint32_t>((ok >> 32) & 0xffu), tie_d, target_masks, lt, eq);
                    rank += __popc(lt & part)
                          + warp_tie_gid_rank(eq & part, 0xffffffffu, static_cast<uint32_t>(ok & 0xffffffffu), gid_lo);
                    if (first_run) start = c + (32 - __popc(m));
                    if (m != 0xffffffffu) break;
                }
            }
            if (__shfl_sync(0xffffffffu, static_cast<int>(tie_next), 31)) {
                const uint32_t ref_hi = __shfl_sync(0xffffffffu, hi24, 31);
                for (int c = base_w + 32; c < n; c += 32) {
                    const int j = c + lane;
                    const uint64_t ok = (j < n) ? keys[j] : kSentinel;
                    const uint32_t m = __ballot_sync(0xffffffffu, (j < n) && (static_cast<uint32_t>(ok >> 40) == ref_hi));
                    const uint32_t part = last_run ? m : 0u;
                    warp_cmp_u8<true, Compact>(static_cast<uint32_t>((ok >> 32) & 0xffu), tie_d, target_masks, lt, eq);
                    rank += __popc(lt & part)
                          + warp_tie_gid_rank(eq & part, 0u, static_cast<uint32_t>(ok & 0xffffffffu), gid_lo);
                    if (m != 0xffffffffu) break;
                }
            }
            if (tied) dst_slot = start + static_cast<int>(rank);
        }
        if (valid) write_ranked_id(ids, dst_slot, row_id);
    }
}

#ifdef LITE_RASTER_RGB_PORTABLE_LEGACY_RANK
__global__ void portable_dense_range_rank(const uint64_t* keys, const int* count, int capacity,
                                           int tiles, int tiles_per_camera, int row_stride,
                                           int depth_bits, int* offsets, int* ids, uint2* ranges) {
    const int raw_count = count ? *count : capacity;
    const int n = raw_count >= 0 && raw_count <= capacity ? raw_count : 0;
    const int first = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    if (n == 0) {
        if (offsets) {
            for (int tile = first; tile < tiles; tile += stride) {
                offsets[tile] = 0;
                if (ranges) ranges[tile] = make_uint2(0u, 0u);
            }
        }
        return;
    }
    for (int i = first; i < n; i += stride) {
        const uint64_t key = keys[i];
        const uint64_t prefix = key >> 40;
        const uint32_t tile = depth_bits == 32 ? 0u : uint32_t(key >> (32 + depth_bits));
        const uint32_t prev_tile = i == 0 || depth_bits == 32 ? 0u : uint32_t(keys[i - 1] >> (32 + depth_bits));
        if (offsets || !ranges) {
            emit_dense_tile_offsets(i, n, tile, prev_tile, tiles, offsets, ranges);
        } else if (tile < uint32_t(tiles)) {
            if (i == 0 || tile != prev_tile) ranges[tile].x = i;
            if (i + 1 == n || (depth_bits < 32 && tile != uint32_t(keys[i + 1] >> (32 + depth_bits))))
                ranges[tile].y = i + 1;
        }
        int destination = i;
        if ((i > 0 && keys[i - 1] >> 40 == prefix) || (i + 1 < n && keys[i + 1] >> 40 == prefix)) {
            int first_tie = i;
            while (first_tie > 0 && keys[first_tie - 1] >> 40 == prefix) --first_tie;
            destination = first_tie;
            for (int j = first_tie; j < n && keys[j] >> 40 == prefix; ++j)
                destination += keys[j] < key || (keys[j] == key && j < i);
        }
        const int row = static_cast<int>(uint32_t(key));
        ids[destination] = tiles_per_camera > 0 && row_stride > 0
            ? static_cast<int>(tile / uint32_t(tiles_per_camera)) * row_stride + row : row;
    }
}
#endif

// Standalone quantized emitter (compatible with existing TilePairs / multi.project / sort_keys!)
struct QuantizedTileWriter {
    uint64_t* keys;
    uint32_t q_depth;
    uint32_t local_row;
    int tile_base;
    int tile_w;
    int depth_bits;
    int slot;

    __device__ __forceinline__ void span(int u, int start, int end, bool along_y) {
        for (int v = start; v < end; ++v) {
            const uint32_t tile = static_cast<uint32_t>(tile_base + (along_y ? u * tile_w + v : v * tile_w + u));
            keys[slot++] = pack_tile_depth_key(tile, q_depth, local_row, depth_bits);
        }
    }
};

template <bool Precise>
__global__ void emit_quantized_keys_kernel(int n, TilePairs pairs,
                                           const float2* __restrict__ means,
                                           const int* __restrict__ radii,
                                           const float* __restrict__ depths,
                                           const float* __restrict__ conics,
                                           const int64_t* __restrict__ ends,
                                           uint64_t* __restrict__ keys_out,
                                           float extent,
                                           int depth_bits) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || pairs.counts[i] == 0) return;
    const int cam = i / pairs.points_per_camera;
    const uint32_t local_row = static_cast<uint32_t>(i - cam * pairs.points_per_camera);
    const uint32_t q = quantize_sort_depth(depths, pairs.sort_keys, i, extent, depth_bits);
    const int start_slot = (i == 0) ? 0 : static_cast<int>(ends[i - 1]);
    QuantizedTileWriter writer{keys_out, q, local_row, cam * pairs.width * pairs.height,
                               pairs.width, depth_bits, start_slot};
    if constexpr (Precise) {
        precise_tiles(means[i], conics[3 * i], conics[3 * i + 1], conics[3 * i + 2],
                      pairs.opacity[i], pairs.tile_width_px, pairs.tile_height_px,
                      pairs.width, pairs.height, writer);
    } else {
        const float rx = float(radii[i]) / pairs.tile_width_px;
        const float ry = float(radii[i]) / pairs.tile_height_px;
        const float x = means[i].x / pairs.tile_width_px;
        const float y = means[i].y / pairs.tile_height_px;
        const int x0 = max(0, min(pairs.width, __float2int_rd(x - rx)));
        const int x1 = max(0, min(pairs.width, __float2int_ru(x + rx)));
        const int y0 = max(0, min(pairs.height, __float2int_rd(y - ry)));
        const int y1 = max(0, min(pairs.height, __float2int_ru(y + ry)));
        for (int row = y0; row < y1; ++row) writer.span(row, x0, x1, true);
    }
}

}  // namespace qsort_detail

// Host launcher: 3-pass 24-bit device-count radix sort (bits 40..63).
// Output is ALWAYS in `keys_alt` (since 3 passes swap in->alt->in->alt).
// Optionally zeroes `d_ranges[0..total_tiles)` inside clear_sort_prologue_kernel!
inline int launch_device_radix_sort_24bit(void* temp, size_t* temp_bytes,
                                          uint64_t* keys_in, uint64_t* keys_alt,
                                          const int* d_count, int capacity,
                                          cudaStream_t stream,
                                          uint2* d_ranges = nullptr,
                                          int total_tiles = 0) {
    const size_t need = qsort_detail::sort_temp_bytes(capacity);
    if (!temp) {
        *temp_bytes = need;
        return cudaSuccess;
    }
    if (*temp_bytes < need || capacity <= 0) return cudaErrorInvalidValue;
    auto lay = qsort_detail::bind_temp(temp, capacity);
    const int num_blocks = (capacity + kRadixBlockItems - 1) / kRadixBlockItems;
#ifdef LITE_PARITY_TILED_SORT_HISTOGRAM
    int device = 0, sms = 0;
    auto histogram_status = cudaGetDevice(&device);
    if (histogram_status != cudaSuccess) return histogram_status;
    histogram_status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (histogram_status != cudaSuccess) return histogram_status;
    const int hist_blocks = min(sms, (capacity + kRadixBlockItems - 1) / kRadixBlockItems);
#else
    const int hist_blocks = min(512, max(1, (capacity + 1023) / 1024));
#endif
    const int clear_blocks = min(512, max(1, (max(num_blocks * kRadixBins / 4, total_tiles / 2) + 255) / 256));
    const size_t pass_state_stride = size_t(lay.max_blocks) * kRadixBins;
    bool epoch_states = false;
#ifdef LITE_PARITY_SORT_EPOCH_STATES
    // This path owns zero-initialized temporary storage for the lifetime of the session.
    epoch_states = d_ranges && d_count && uint32_t(capacity) < qsort_detail::kLookbackEpoch;
#endif

    // 1 unified prologue clear (hist + counters + passes 1 & 2 lookback states + optional d_ranges!)
    qsort_detail::clear_sort_prologue_kernel<<<clear_blocks, 256, 0, stream>>>(
        lay.hist, lay.block_counter, lay.states, d_count, capacity, lay.max_blocks, d_ranges, total_tiles, epoch_states);
    // 4-bank histogram + fused last-block exclusive scan (uses lay.block_counter[0] as done counter!)
    qsort_detail::histogram_3pass_kernel<<<hist_blocks, 256, 0, stream>>>(
        keys_in, d_count, capacity, lay.hist, lay.block_counter, epoch_states);

    // Pass 0: order-free 15-item/thread direct smem atomic scatter (grid-stride, zero lookback!)
    int p0_limit = 512;
#ifdef LITE_PARITY_RESIDENT_ORDER_FREE_PASS
    int first_pass_device = 0, first_pass_sms = 0, first_pass_blocks_per_sm = 0;
    auto first_pass_status = cudaGetDevice(&first_pass_device);
    if (first_pass_status != cudaSuccess) return first_pass_status;
    first_pass_status = cudaDeviceGetAttribute(&first_pass_sms, cudaDevAttrMultiProcessorCount, first_pass_device);
    if (first_pass_status != cudaSuccess) return first_pass_status;
    first_pass_status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &first_pass_blocks_per_sm, qsort_detail::order_free_pass40_kernel, kRadixThreads, 0);
    if (first_pass_status != cudaSuccess) return first_pass_status;
    p0_limit = max(1, first_pass_sms * first_pass_blocks_per_sm);
#endif
    const int p0_blocks = min(p0_limit, (capacity + qsort_detail::kFirstPassTile - 1) / qsort_detail::kFirstPassTile);
    qsort_detail::order_free_pass40_kernel<<<p0_blocks, 256, 0, stream>>>(
        keys_in, keys_alt, d_count, capacity, lay.hist);
    // The persistent path keeps whole tiles assigned to resident blocks.
    int sweep_blocks = num_blocks;
#ifdef LITE_PARITY_SORT_EPOCH_STATES
    if (epoch_states) {
        int epoch_device = 0, epoch_sms = 0, residents = 0;
        auto status = cudaGetDevice(&epoch_device);
        if (status != cudaSuccess) return status;
        status = cudaDeviceGetAttribute(&epoch_sms, cudaDevAttrMultiProcessorCount, epoch_device);
        if (status != cudaSuccess) return status;
        status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &residents, qsort_detail::onesweep_pass_kernel<48, true>, kRadixThreads, 0);
        if (status != cudaSuccess) return status;
        const int epoch_blocks = min(num_blocks, max(1, epoch_sms * residents));
        qsort_detail::onesweep_pass_kernel<48, true><<<epoch_blocks, 256, 0, stream>>>(
            keys_alt, keys_in, d_count, capacity, lay.hist + kRadixBins,
            lay.states + pass_state_stride, lay.block_counter + 1, lay.block_counter);
        qsort_detail::onesweep_pass_kernel<56, true><<<epoch_blocks, 256, 0, stream>>>(
            keys_in, keys_alt, d_count, capacity, lay.hist + 2 * kRadixBins,
            lay.states + 2 * pass_state_stride, lay.block_counter + 2, lay.block_counter);
        return cudaGetLastError();
    }
#endif
#ifdef LITE_PARITY_PERSISTENT_SORT
    int device = 0, multiprocessors = 0, residents = 0;
    auto status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    status = cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device);
    if (status != cudaSuccess) return status;
    status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&residents, qsort_detail::onesweep_pass_kernel<48>,
                                                           kRadixThreads, 0);
    if (status != cudaSuccess) return status;
    sweep_blocks = min(num_blocks, max(1, multiprocessors * residents));
#endif
    qsort_detail::onesweep_pass_kernel<48><<<sweep_blocks, 256, 0, stream>>>(
        keys_alt, keys_in, d_count, capacity, lay.hist + kRadixBins, lay.states + pass_state_stride, lay.block_counter + 1,
        lay.block_counter);
    qsort_detail::onesweep_pass_kernel<56><<<sweep_blocks, 256, 0, stream>>>(
        keys_in, keys_alt, d_count, capacity, lay.hist + 2 * kRadixBins, lay.states + 2 * pass_state_stride, lay.block_counter + 2,
        lay.block_counter);

    return cudaGetLastError();
}

inline int launch_identify_ranges_and_rank_ties(const uint64_t* sorted_keys,
                                                const int* d_count, int capacity,
                                                int total_tiles, int tiles_per_cam,
                                                int stride_rows, int depth_bits,
                                                int* offsets, int* ids, uint2* d_ranges,
                                                cudaStream_t stream,
                                                bool clear_ranges = true) {
    const int n_work = max(capacity, total_tiles);
    if (n_work <= 0) return cudaSuccess;
    if (clear_ranges && !offsets && d_ranges && total_tiles > 0) {
        cudaMemsetAsync(d_ranges, 0, static_cast<size_t>(total_tiles) * sizeof(uint2), stream);
    }
    const int blocks = min(2048, (n_work + 255) / 256);
    if (!clear_ranges && !offsets && d_ranges && (tiles_per_cam <= 0 || stride_rows <= 0)) {
#ifdef LITE_PARITY_RANK_STATIC_TILE_BITS
        const auto launch = [&](auto depth) {
            qsort_detail::identify_ranges_and_rank_ties_kernel<true, decltype(depth)::value>
                <<<blocks, 256, 0, stream>>>(sorted_keys, d_count, capacity, total_tiles,
                                            tiles_per_cam, stride_rows, depth_bits, offsets, ids, d_ranges);
        };
        switch (depth_bits) {
            case 17: launch(std::integral_constant<int, 17>{}); break;
            case 18: launch(std::integral_constant<int, 18>{}); break;
            case 19: launch(std::integral_constant<int, 19>{}); break;
            case 20: launch(std::integral_constant<int, 20>{}); break;
            default: launch(std::integral_constant<int, 0>{}); break;
        }
#else
        qsort_detail::identify_ranges_and_rank_ties_kernel<true><<<blocks, 256, 0, stream>>>(
            sorted_keys, d_count, capacity, total_tiles, tiles_per_cam, stride_rows, depth_bits,
            offsets, ids, d_ranges);
#endif
    } else {
#ifdef LITE_RASTER_RGB_PORTABLE_LEGACY_RANK
        qsort_detail::portable_dense_range_rank<<<blocks, 256, 0, stream>>>(
            sorted_keys, d_count, capacity, total_tiles, tiles_per_cam, stride_rows, depth_bits,
            offsets, ids, d_ranges);
#else
        qsort_detail::identify_ranges_and_rank_ties_kernel<false><<<blocks, 256, 0, stream>>>(
            sorted_keys, d_count, capacity, total_tiles, tiles_per_cam, stride_rows, depth_bits,
            offsets, ids, d_ranges);
#endif
    }
    return cudaGetLastError();
}

}  // namespace lite_raster
