// Read survivor and child rows directly for Morton ordering and state migration.
#include <cuda_runtime.h>
#include <climits>
#include <cstdio>
#include <cstdint>

namespace {
constexpr unsigned warp_mask = 0xffffffffu;
constexpr int threads = 256;

struct Input {
    const float3* old;
    const int64_t* keep;
    const float3* child;
    int kept, rows;
};

__device__ __forceinline__ float3 point(Input a, int i) {
    if (i >= a.kept) return a.child[i - a.kept];
    return a.old[a.keep ? a.keep[i] : i];
}

__device__ __forceinline__ bool finite(float3 p) {
    return isfinite(p.x) && isfinite(p.y) && isfinite(p.z);
}

__device__ __forceinline__ uint32_t ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    return (bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u;
}

__device__ __forceinline__ float unordered(uint32_t value) {
    return __uint_as_float((value & 0x80000000u) ? value ^ 0x80000000u : ~value);
}

template<bool Maximum>
__device__ __forceinline__ unsigned reduce(unsigned value) {
#if __CUDA_ARCH__ >= 800
    if constexpr (Maximum) return __reduce_max_sync(warp_mask, value);
    return __reduce_min_sync(warp_mask, value);
#else
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const unsigned other = __shfl_xor_sync(warp_mask, value, d);
        value = Maximum ? max(value, other) : min(value, other);
    }
    return value;
#endif
}

__global__ void initialize_bounds(uint32_t* state) {
    const unsigned lane = threadIdx.x;
    if (lane < 6) state[lane] = lane < 3 ? 0xffffffffu : 0u;
    if (lane == 6) state[lane] = 0xffffffffu;
}

__global__ void selected_bounds(Input a, uint32_t* state) {
    __shared__ uint32_t partial[threads / 32][6];
    uint32_t lo[3] = {0xffffffffu, 0xffffffffu, 0xffffffffu};
    uint32_t hi[3] = {0u, 0u, 0u};
    uint32_t first_nonfinite = 0xffffffffu;
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < a.rows; i += gridDim.x * blockDim.x) {
        const float3 p = point(a, i);
        if (finite(p)) {
            const uint32_t values[3] = {ordered(p.x), ordered(p.y), ordered(p.z)};
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                lo[j] = min(lo[j], values[j]);
                hi[j] = max(hi[j], values[j]);
            }
        } else {
            first_nonfinite = min(first_nonfinite, uint32_t(i));
        }
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    first_nonfinite = reduce<false>(first_nonfinite);
    if (!lane && first_nonfinite != 0xffffffffu) atomicMin(state + 6, first_nonfinite);
    #pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
        const unsigned a = reduce<false>(lo[axis]), b = reduce<true>(hi[axis]);
        if (!lane) {
            partial[warp][axis] = a;
            partial[warp][axis + 3] = b;
        }
    }
    __syncthreads();
    if (!warp) {
        const bool has_partial = lane < threads / 32;
        #pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            const unsigned a = reduce<false>(has_partial ? partial[lane][axis] : 0xffffffffu);
            const unsigned b = reduce<true>(has_partial ? partial[lane][axis + 3] : 0u);
            if (!lane) {
                atomicMin(state + axis, a);
                atomicMax(state + axis + 3, b);
            }
        }
    }
}

__device__ __forceinline__ uint64_t spread(uint32_t position) {
    uint64_t bits = position & 0x1fffff;
    bits = (bits | bits << 32) & 0x1f00000000ffffull;
    bits = (bits | bits << 16) & 0x1f0000ff0000ffull;
    bits = (bits | bits << 8) & 0x100f00f00f00f00full;
    bits = (bits | bits << 4) & 0x10c30c30c30c30c3ull;
    return (bits | bits << 2) & 0x1249249249249249ull;
}

__global__ void selected_morton(Input a, const uint32_t* bbox, int64_t* keys) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.rows) return;
    const float3 p = point(a, i);
    if (!finite(p)) {
        if (uint32_t(i) == bbox[6]) {
            printf("LiteRaster Morton: non-finite XYZ at input row %d of %d (%g, %g, %g). "
                   "Non-finite rows are ordered last.\n", i, a.rows, p.x, p.y, p.z);
        }
        keys[i] = 0;
        return;
    }
    const float3 minimum{unordered(bbox[0]), unordered(bbox[1]), unordered(bbox[2])};
    const float cube = fmaxf(unordered(bbox[3]) - minimum.x,
                           fmaxf(unordered(bbox[4]) - minimum.y, unordered(bbox[5]) - minimum.z));
    const float inverse = 1.f / cube;
    const uint32_t x = uint32_t(__saturatef((p.x - minimum.x) * inverse) * 2097151.f);
    const uint32_t y = uint32_t(__saturatef((p.y - minimum.y) * inverse) * 2097151.f);
    const uint32_t z = uint32_t(__saturatef((p.z - minimum.z) * inverse) * 2097151.f);
    const uint64_t bits = spread(x) | spread(y) << 1 | spread(z) << 2;
    // Toggle the sign bit of each valid key. Its original integer order
    // is retained by signed sorting, including the largest 63-bit key.
    keys[i] = int64_t(bits ^ (1ull << 63));
}

__global__ void selected_parents(const int64_t* keep, const int64_t* child_ids, const int64_t* order,
                                 int kept, int rows, int64_t* parents, int64_t* slots) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    const int64_t slot = order[i] - kept;
    slots[i] = slot;
    parents[i] = (slot < 0) ? keep[order[i]] : child_ids[slot];
}
}  // namespace

extern "C" int density_morton_keys(const float3* means, const int64_t* keep, const float3* child,
                                   int kept, int rows, uint32_t* state, int64_t* keys, cudaStream_t stream) {
    if (rows <= 0 || kept < 0 || kept > rows || (kept < rows && !child)) return cudaErrorInvalidValue;
    const int blocks = (rows - 1) / threads + 1;
    const Input args{means, keep, child, kept, rows};
    initialize_bounds<<<1, 32, 0, stream>>>(state);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) return status;
    selected_bounds<<<blocks < 1024 ? blocks : 1024, threads, 0, stream>>>(args, state);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) return status;
    selected_morton<<<blocks, threads, 0, stream>>>(args, state, keys);
    return cudaGetLastError();
}

extern "C" int density_morton_parents(const int64_t* keep, const int64_t* children, const int64_t* order,
                                      int kept, int rows, int64_t* parents, int64_t* slots, cudaStream_t stream) {
    if (!rows) return cudaSuccess;
    selected_parents<<<(rows - 1) / threads + 1, threads, 0, stream>>>(keep, children, order, kept, rows, parents, slots);
    return cudaGetLastError();
}

struct Transfer {
    const void* old;
    const void* child;
    void* out;
    bool clear_children;
};

namespace {
constexpr int max_transfers = 8;

struct Transfers {
    Transfer items[max_transfers];
    int size;
};

template<typename Word, bool Single>
__global__ void gather_fields(const __grid_constant__ Transfers fields, const int64_t* parents, const int64_t* slots,
                              int elements, int width, int kept) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const int row = i / width, lane = i - row * width;
    const int64_t child = slots ? slots[row] : row - kept;
    const int64_t child_index = child * width + lane;
    for (int k = 0; k < (Single ? 1 : fields.size); ++k) {
        const auto field = fields.items[k];
        Word value = 0;
        if (child < 0 || !field.clear_children) {
            if (child >= 0 && field.child) value = static_cast<const Word*>(field.child)[child_index];
            else value = static_cast<const Word*>(field.old)[parents[row] * width + lane];
        }
        static_cast<Word*>(field.out)[i] = value;
    }
}

template<typename Word>
void launch_gather(const Transfers& fields, const int64_t* parents, const int64_t* slots,
                   int elements, int width, int kept, cudaStream_t stream) {
    const int blocks = (elements - 1) / threads + 1;
    if (fields.size == 1)
        gather_fields<Word, true><<<blocks, threads, 0, stream>>>(fields, parents, slots, elements, width, kept);
    else
        gather_fields<Word, false><<<blocks, threads, 0, stream>>>(fields, parents, slots, elements, width, kept);
}
}  // namespace

extern "C" int density_gather_fields(const Transfer* input, int size, const int64_t* parents, const int64_t* slots,
                                     int rows, int width, int bytes, int kept, cudaStream_t stream) {
    if (size <= 0 || size > max_transfers || width <= 0 || rows < 0 || rows > INT_MAX / width ||
        kept < 0 || kept > rows)
        return cudaErrorInvalidValue;
    if (!rows) return cudaSuccess;
    Transfers fields{};
    fields.size = size;
    for (int i = 0; i < size; ++i) fields.items[i] = input[i];
    const int elements = rows * width;
    if (bytes == 2)
        launch_gather<uint16_t>(fields, parents, slots, elements, width, kept, stream);
    else if (bytes == 4)
        launch_gather<uint32_t>(fields, parents, slots, elements, width, kept, stream);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
