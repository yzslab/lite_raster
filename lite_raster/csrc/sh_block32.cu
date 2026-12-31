// Optional SH and Adam storage, organized in records of 32 physical rows.
#include <cuda_fp8.h>
#include "adam.cuh"
#include "bucket_packed.cuh"
#include "px2_common.cuh"
#include "sh_color.cu"

namespace {
#include "sh_direction.cuh"

constexpr int group_size = 32;

struct ValuePlane {
    uint16_t rg[group_size];
    int8_t blue[group_size];
};
static_assert(sizeof(ValuePlane) == 96);

struct Records {
    uint8_t *values;
    uint32_t *moments;
    int capacity;
    int rows;

    // Each record begins at a 128-byte boundary. Exponents are at the end
    // after the coefficient rows, one word for each coefficient.
    __device__ uint8_t *value_group(int first_row) const {
        const int stride = (capacity * (sizeof(ValuePlane) + sizeof(uint32_t)) + 127) & ~127;
        return values + int64_t(first_row / group_size) * stride;
    }

    __device__ uint32_t *moment_group(int first_row) const {
        const int stride = (capacity * (group_size + 1) + group_size - 1) & ~(group_size - 1);
        return moments + int64_t(first_row / group_size) * stride;
    }

    __device__ ValuePlane &value_plane(uint8_t *group, int k) const {
        return reinterpret_cast<ValuePlane *>(group)[k];
    }

    __device__ uint32_t &value_exponent(uint8_t *group, int k) const {
        return reinterpret_cast<uint32_t *>(group + capacity * sizeof(ValuePlane))[k];
    }

    __device__ uint32_t &moment_exponent(uint32_t *group, int k) const {
        return group[capacity * group_size + k];
    }
};

__device__ float power_of_two(int exponent) {
    return __int_as_float((exponent + 127) << 23);
}

__device__ int exponent_at(uint32_t word, int c) {
    return static_cast<int8_t>(word >> (8 * c));
}

__device__ uint32_t byte_at(int value, int c) {
    return static_cast<uint32_t>(static_cast<uint8_t>(value)) << (8 * c);
}

__device__ float maximum_in_group(float value) {
    unsigned max_bits = __reduce_max_sync(warp, __float_as_uint(fabsf(value)));
    return __uint_as_float(max_bits);
}

__device__ int storage_exponent(float value, int shift, unsigned limit) {
    const unsigned bits = __float_as_uint(maximum_in_group(value));
    const int exponent = int(bits >> 23) - 127;
    return max(-110, exponent - shift + int((bits & 0x7fffff) > limit));
}

__device__ float uniform(unsigned seed, int row, int stream) {
    return (mix32(seed ^ (unsigned(row) * 0x9e3779b9u + unsigned(stream) * 0x85ebca6bu)) >> 8)
        * 0x1p-24f;
}

__device__ float3 load_values(const ValuePlane &plane, uint32_t exponents, int lane) {
    const uint16_t rg = plane.rg[lane];
    return {
        static_cast<int8_t>(rg) * power_of_two(exponent_at(exponents, 0)),
        static_cast<int8_t>(rg >> 8) * power_of_two(exponent_at(exponents, 1)),
        plane.blue[lane] * power_of_two(exponent_at(exponents, 2)),
    };
}

__device__ void store_values(ValuePlane &plane, uint32_t &exponents, float3 rgb, int row, int coefficient,
                             unsigned seed, bool valid, bool updated, uint32_t before) {
    const int lane = row % group_size;
    int r = storage_exponent(rgb.x, 6, 0x7e0000);
    int g = storage_exponent(rgb.y, 6, 0x7e0000);
    int b = storage_exponent(rgb.z, 6, 0x7e0000);
    const uint32_t scales = byte_at(r, 0) | byte_at(g, 1) | byte_at(b, 2);
    const bool write_row = valid && (updated || scales != before);
    if (lane == 0) exponents = scales;
    if (write_row) {
        const int stream = 3 * coefficient;
        const int q_r = __float2int_rd(__fmaf_rd(rgb.x, power_of_two(-r), uniform(seed, row, stream)));
        const int q_g = __float2int_rd(__fmaf_rd(rgb.y, power_of_two(-g), uniform(seed, row, stream + 1)));
        const int q_b = __float2int_rd(__fmaf_rd(rgb.z, power_of_two(-b), uniform(seed, row, stream + 2)));
        plane.rg[lane] = byte_at(max(-127, min(127, q_r)), 0) | byte_at(max(-127, min(127, q_g)), 1);
        plane.blue[lane] = max(-127, min(127, q_b));
    }
}

__device__ float4 load_moments(uint32_t values, uint32_t exponents) {
    const float2 rg = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(values & 0xffff, __NV_E4M3)));
    const float2 bv = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(values >> 16, __NV_E4M3)));
    return {
        rg.x * power_of_two(exponent_at(exponents, 0)),
        rg.y * power_of_two(exponent_at(exponents, 1)),
        bv.x * power_of_two(exponent_at(exponents, 2)),
        bv.y * power_of_two(exponent_at(exponents, 3)),
    };
}

__device__ float round_root(float scaled, float noise) {
    if (!(scaled > 0.f)) return 0.f;
    const int exponent = max(-6, int(__float_as_uint(scaled) >> 23) - 127);
    const float quantum = power_of_two(exponent - 3);
    return fmaxf(0x1p-9f, floorf(__fmaf_rd(scaled, power_of_two(3 - exponent), noise)) * quantum);
}

__device__ void store_moments(uint32_t &word, uint32_t &exponents, float4 moments, int row, int coefficient,
                              unsigned seed, bool valid, bool updated, uint32_t before) {
    const int lane = row % group_size;
    const int r = storage_exponent(moments.x, 8, 0x600000);
    const int g = storage_exponent(moments.y, 8, 0x600000);
    const int b = storage_exponent(moments.z, 8, 0x600000);
    const int v = storage_exponent(moments.w, 8, 0x600000);
    const uint32_t scales = byte_at(r, 0) | byte_at(g, 1) | byte_at(b, 2) | byte_at(v, 3);
    const bool write_row = valid && (updated || scales != before);
    if (lane == 0) exponents = scales;
    if (write_row) {
        const float root = round_root(moments.w * power_of_two(-v), uniform(seed, row, coefficient + 128));
        const uint32_t rg = __nv_cvt_float2_to_fp8x2(
            {moments.x * power_of_two(-r), moments.y * power_of_two(-g)}, __NV_SATFINITE, __NV_E4M3);
        const uint32_t bv = __nv_cvt_float2_to_fp8x2(
            {moments.z * power_of_two(-b), root}, __NV_SATFINITE, __NV_E4M3);
        word = rg | (bv << 16);
    }
}

template<bool Encode, bool BF16, bool RowSecond>
__global__ void convert(Records records, float *parameter, float *first, float *second, unsigned seed) {
    // Warps use dense coefficient order on the model side and physical row
    // order on the packed side. The odd pitch avoids transpose bank conflicts.
    extern __shared__ float dense[];
    const int width = 3 * records.capacity;
    const int pitch = width | 1;
    const int fields = group_size * pitch;
    float *dense_first = dense + fields;
    float *dense_second = dense_first + fields;
    const int lane = threadIdx.x % group_size;
    const int warp_id = threadIdx.x / group_size;
    const int warps = blockDim.x / group_size;
    const int first_row = blockIdx.x * group_size;
    const int count = min(group_size, records.rows - first_row);
    const int64_t dense_base = int64_t(first_row) * width;

    if constexpr (Encode) {
        for (int r = warp_id; r < count; r += warps) {
            for (int j = lane; j < width; j += group_size) {
                const int64_t offset = dense_base + r * width + j;
                const int i = r * pitch + j;
                dense[i] = lite_raster::load_value<BF16>(parameter, offset);
                if (first) dense_first[i] = first[offset];
                if constexpr (!RowSecond) if (second) dense_second[i] = second[offset];
            }
        }
        __syncthreads();
    }

    const int row = first_row + lane;
    const bool valid = lane < count;
    auto *values = records.value_group(first_row);
    auto *moments_group = records.moment_group(first_row);
    for (int k = warp_id; k < records.capacity; k += warps) {
        auto &values_plane = records.value_plane(values, k);
        auto &values_exp = records.value_exponent(values, k);
        auto &moments_word = moments_group[k * group_size + lane];
        auto &moments_exp = records.moment_exponent(moments_group, k);
        const int i = lane * pitch + 3 * k;
        if constexpr (Encode) {
            float3 rgb{};
            float4 moments{};
            if (valid) {
                rgb = {dense[i], dense[i + 1], dense[i + 2]};
                if (first) moments = {dense_first[i], dense_first[i + 1], dense_first[i + 2], 0.f};
                if (second) {
                    const float variance = RowSecond ? second[row]
                        : (dense_second[i] + dense_second[i + 1] + dense_second[i + 2]) * (1.f / 3.f);
                    moments.w = sqrtf(fmaxf(variance, 0.f));
                }
            }
            store_values(values_plane, values_exp, rgb, row, k, seed, valid, true, 0u);
            store_moments(moments_word, moments_exp, moments, row, k, seed, valid, true, 0u);
        } else if (valid) {
            const float3 rgb = load_values(values_plane, values_exp, lane);
            dense[i] = rgb.x;
            dense[i + 1] = rgb.y;
            dense[i + 2] = rgb.z;
            if (first || second) {
                const float4 moments = load_moments(moments_word, moments_exp);
                if (first) {
                    dense_first[i] = moments.x;
                    dense_first[i + 1] = moments.y;
                    dense_first[i + 2] = moments.z;
                }
                if (second) {
                    const float variance = moments.w * moments.w;
                    dense_second[i] = variance;
                    dense_second[i + 1] = variance;
                    dense_second[i + 2] = variance;
                }
            }
        }
    }

    if constexpr (!Encode) {
        __syncthreads();
        for (int r = warp_id; r < count; r += warps) {
            for (int j = lane; j < width; j += group_size) {
                const int64_t offset = dense_base + r * width + j;
                const int i = r * pitch + j;
                if constexpr (BF16)
                    reinterpret_cast<__nv_bfloat16 *>(parameter)[offset] = __float2bfloat16_rn(dense[i]);
                else
                    parameter[offset] = dense[i];
                if (first) first[offset] = dense_first[i];
                if (second) second[offset] = dense_second[i];
            }
        }
    }
}

struct Packing {
    const float2 *points;
    const float3 *conics;
    const float *opacity;
    void *out;
    const int *radii;
};

template<int Degree, int Pack>
__global__ void block_colors(Buffers a, const int64_t *ids, Records records, int n, Packing pack) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = blockIdx.y * n + i;
    const int row = ids[i];
    const bool visible = Pack ? pack.radii[j] > 0 : a.visible[j];
    if constexpr (Pack) const_cast<bool *>(a.visible)[j] = visible;
    constexpr int coeffs = (Degree + 1) * (Degree + 1) - 1;
    float rest[3 * (coeffs ? coeffs : 1)];
    if (visible) {
        auto *group = records.value_group(row);
        #pragma unroll
        for (int k = 0; k < coeffs; ++k) {
            const float3 value = load_values(records.value_plane(group, k), records.value_exponent(group, k), row % group_size);
            rest[3*k] = value.x;
            rest[3*k + 1] = value.y;
            rest[3*k + 2] = value.z;
        }
    }
    float rgb[3];
    evaluate<Degree, false, false, Pack == 3>(a, j, coeffs + 1, a.dc + int64_t(row)*3, rest, rgb);
    if constexpr (Pack == 3) {
        if (visible) {
            const float3 c = pack.conics[j];
            const float alpha = pack.opacity[j];
            const float log_alpha = alpha >= lite_raster::px2::kMinAlpha ? __log2f(alpha) : -16.f;
            static_cast<lite_raster::px2::Px2Splat *>(pack.out)[j] = {
                pack.points[j], c.x, c.y, c.z, j, __floats2half2_rn(rgb[0], rgb[1]),
                __floats2half2_rn(rgb[2], log_alpha)};
        }
    } else if constexpr (Pack == 2) {
        if (visible) static_cast<PackedHalf2Splat *>(pack.out)[j] = make_packed_half2_splat(
            pack.points, pack.conics, reinterpret_cast<float3 *>(a.rgb), pack.opacity, j);
    } else if constexpr (Pack == 1) {
        if (visible) static_cast<PackedSplat *>(pack.out)[j] = make_packed_splat(
            pack.points, pack.conics, reinterpret_cast<float3 *>(a.rgb), pack.opacity, j);
    }
}

struct TrainArgs {
    Buffers a;
    const int64_t *ids;
    Records records;
    lite_raster::AdamGroup dc;
    lite_raster::AdamGroup rest;
    float3 *direction;
    int n;
    int cameras;
    bool selective;
};

// Projection produces consecutive full clusters (multiples of 32), except the
// global tail. A retained physical group is always handled by exactly one warp.
template<int Degree, bool Direction>
__global__ void block_step(TrainArgs args) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x % group_size;
    const int start = i - lane;
    if (start >= args.n) return;
    const int row = int(args.ids[start]) + lane;
    const bool valid = i < args.n;
    const auto a = args.a;
    const auto &records = args.records;
    auto *values = records.value_group(row);
    auto *moments_group = records.moment_group(row);
    constexpr int coeffs = (Degree + 1) * (Degree + 1) - 1;
    bool hit = valid && !args.selective;
    if (valid && args.selective) {
        for (int camera = 0; camera < args.cameras; ++camera) {
            const int j = camera * args.n + i;
            const int mask = a.gate[j];
            const float *g = a.rgb + int64_t(j) * 3;
            hit |= ((mask & 1) && g[0] != 0.f) || ((mask & 2) && g[1] != 0.f) || ((mask & 4) && g[2] != 0.f);
        }
    }
    const unsigned hits = __ballot_sync(warp, hit);
    float value[3 * (coeffs ? coeffs : 1)];
    if constexpr (Direction && coeffs) {
        if (hit) {
            #pragma unroll
            for (int k = 0; k < coeffs; ++k) {
                const float3 old = load_values(records.value_plane(values, k), records.value_exponent(values, k), lane);
                value[3*k] = old.x;
                value[3*k + 1] = old.y;
                value[3*k + 2] = old.z;
            }
        }
        if (valid) {
            for (int camera = 0; camera < args.cameras; ++camera) {
                const int j = camera * args.n + i;
                float3 grad{};
                if (hit) {
                    const int mask = a.gate[j];
                    const float *color = a.rgb + int64_t(j) * 3;
                    const float3 g{mask & 1 ? color[0] : 0.f, mask & 2 ? color[1] : 0.f,
                                   mask & 4 ? color[2] : 0.f};
                    if (g.x || g.y || g.z) grad = direction_grad<Degree>(a.dirs[j], g, value);
                }
                args.direction[j] = grad;
            }
        }
    }
    if (!hits) return;

    // Direction derivatives use the old coefficients. Accumulate the same
    // gated RGB adjoint across views before updating the packed records.
    float gradients[3 * (coeffs ? coeffs : 1)];
    if (hit) {
        float dc[3];
        evaluate_views<Degree, true>(a, i, args.n, args.cameras, coeffs + 1, dc, gradients);
        #pragma unroll
        for (int c = 0; c < 3; ++c)
            lite_raster::adam_update(args.dc, int64_t(row) * 3 + c, dc[c]);
    }
    #pragma unroll
    for (int k = 0; k < coeffs; ++k) {
        auto &values_plane = records.value_plane(values, k);
        auto &values_exp = records.value_exponent(values, k);
        auto &moments_word = moments_group[k * group_size + lane];
        auto &moments_exp = records.moment_exponent(moments_group, k);
        // The warp exponent reduction consumes the decoded values before
        // lane zero publishes a replacement exponent in the store routines.
        const uint32_t values_before = values_exp, moments_before = moments_exp;
        float3 old{};
        float4 moments{};
        if (valid) {
            moments = load_moments(moments_word, moments_before);
            if constexpr (Direction) {
                old = hit ? make_float3(value[3*k], value[3*k+1], value[3*k+2])
                    : load_values(values_plane, values_before, lane);
            } else {
                old = load_values(values_plane, values_before, lane);
            }
        }
        if (hit) {
            const float r = gradients[3*k], g = gradients[3*k+1], b = gradients[3*k+2];
            const float variance = (r*r + g*g + b*b) * (1.f / 3.f);
            const auto config = args.rest;
            moments.x = config.beta1 * moments.x + (1.f - config.beta1) * r;
            moments.y = config.beta1 * moments.y + (1.f - config.beta1) * g;
            moments.z = config.beta1 * moments.z + (1.f - config.beta1) * b;
            moments.w = __fsqrt_rn(config.beta2 * moments.w * moments.w + (1.f - config.beta2) * variance);
            const float rate = __fdiv_rn(-config.lr, moments.w + config.eps);
            old.x += rate * moments.x;
            old.y += rate * moments.y;
            old.z += rate * moments.z;
        }
        store_values(values_plane, values_exp, old, row, k, args.rest.seed, valid, hit, values_before);
        store_moments(moments_word, moments_exp, moments, row, k, args.rest.seed, valid, hit, moments_before);
    }
}

template<int Pack>
int launch_colors(void **p, Records records, int n, int degree, int cameras, cudaStream_t stream) {
    Buffers a{(const float3 *)p[0], (float *)p[1], nullptr, (const bool *)p[3], (float *)p[4], (uint8_t *)p[5]};
    Packing packing{};
    if constexpr (Pack)
        packing = {(const float2 *)p[7], (const float3 *)p[8], (const float *)p[9], p[10], (const int *)p[11]};
    const dim3 grid((n + 127) / 128, cameras);
#define SH(D) case D: block_colors<D, Pack><<<grid, 128, 0, stream>>>(a, (const int64_t *)p[6], records, n, packing); break
    switch (degree) {
        SH(0); SH(1); SH(2); SH(3); SH(4);
        default: return cudaErrorInvalidValue;
    }
#undef SH
    return cudaGetLastError();
}
} // namespace

extern "C" int sh32_convert(void *values, void *moments, void *param, void *first, void *second,
                            int rows, int capacity, unsigned seed, bool encode, bool bf16, bool row_second,
                            cudaStream_t stream) {
    if (!rows || !capacity) return cudaSuccess;
    Records records{(uint8_t *)values, (uint32_t *)moments, capacity, rows};
    const dim3 grid((rows + group_size - 1) / group_size);
    const size_t shared = 3 * group_size * ((capacity * 3) | 1) * sizeof(float);
#define CONVERT(E, B, R) convert<E, B, R><<<grid, 128, shared, stream>>>(records, (float *)param, (float *)first, (float *)second, seed)
    if (encode) {
        if (bf16) {
            if (row_second) CONVERT(true, true, true);
            else CONVERT(true, true, false);
        } else if (row_second) CONVERT(true, false, true);
        else CONVERT(true, false, false);
    } else if (bf16) CONVERT(false, true, false);
    else CONVERT(false, false, false);
#undef CONVERT
    return cudaGetLastError();
}

extern "C" int sh32_colors(void **p, void *values, int n, int degree, int capacity,
                           int cameras, int pack, cudaStream_t stream) {
    if (!n) return cudaSuccess;
    Records records{(uint8_t *)values, nullptr, capacity, 0};
    switch (pack) {
        case 0: return launch_colors<0>(p, records, n, degree, cameras, stream);
        case 1: return launch_colors<1>(p, records, n, degree, cameras, stream);
        case 2: return launch_colors<2>(p, records, n, degree, cameras, stream);
        case 3: return launch_colors<3>(p, records, n, degree, cameras, stream);
        default: return cudaErrorInvalidValue;
    }
}

extern "C" int sh32_step(void **p, void *values, void *moments, const lite_raster::AdamGroup *groups,
                         int n, int rows, int degree, int capacity, int cameras, bool selective, cudaStream_t stream) {
    if (!n) return cudaSuccess;
    TrainArgs args{{(const float3 *)p[1], nullptr, nullptr, nullptr, (float *)p[3], (uint8_t *)p[2]},
                   (const int64_t *)p[0], {(uint8_t *)values, (uint32_t *)moments, capacity, rows},
                   groups[0], groups[1], (float3 *)p[4], n, cameras, selective};
    const dim3 grid((n + 127) / 128);
#define SH(D) case D: if (args.direction) block_step<D, true><<<grid, 128, 0, stream>>>(args); \
                      else block_step<D, false><<<grid, 128, 0, stream>>>(args); break
    switch (degree) {
        SH(0); SH(1); SH(2); SH(3); SH(4);
        default: return cudaErrorInvalidValue;
    }
#undef SH
    return cudaGetLastError();
}

namespace {
template<bool BF16>
__global__ void gather_refinement(Records old, Records out, const int64_t *parents, const int64_t *slots,
                               unsigned seed) {
    const int lane = threadIdx.x % group_size, warp_id = threadIdx.x / group_size;
    const int first = blockIdx.x * group_size, row = first + lane;
    const bool valid = row < out.rows;
    const int parent = valid ? parents[row] : 0;
    const bool keep_moments = valid && slots[row] < 0;
    auto *old_values = old.value_group(parent);
    auto *old_moments = old.moment_group(parent);
    auto *out_values = out.value_group(first);
    auto *out_moments = out.moment_group(first);
    for (int k = warp_id; k < out.capacity; k += blockDim.x / group_size) {
        float3 value{};
        float4 moments{};
        if (valid) {
            value = load_values(old.value_plane(old_values, k), old.value_exponent(old_values, k), parent % group_size);
            // The dense path decodes into the parameter's public BF16 dtype before moving rows.
            if constexpr (BF16) {
                value.x = __bfloat162float(__float2bfloat16_rn(value.x));
                value.y = __bfloat162float(__float2bfloat16_rn(value.y));
                value.z = __bfloat162float(__float2bfloat16_rn(value.z));
            }
        }
        if (keep_moments) {
            moments = load_moments(old_moments[k * group_size + parent % group_size],
                                   old.moment_exponent(old_moments, k));
            const float v = moments.w * moments.w;
            // Match convert's decode to three elements and encode's mean and root.
            moments.w = sqrtf(fmaxf((v + v + v) * (1.f / 3.f), 0.f));
        }
        store_values(out.value_plane(out_values, k), out.value_exponent(out_values, k),
                     value, row, k, seed, valid, true, 0u);
        store_moments(out_moments[k * group_size + lane], out.moment_exponent(out_moments, k),
                      moments, row, k, seed, valid, true, 0u);
    }
}
}

extern "C" int sh32_gather_refinement(const uint8_t *old_values, const uint32_t *old_moments,
                               uint8_t *out_values, uint32_t *out_moments, const int64_t *parents,
                               const int64_t *slots, int rows, int capacity, unsigned seed,
                               bool bf16, cudaStream_t stream) {
    if (!rows) return cudaSuccess;
    Records old{const_cast<uint8_t *>(old_values), const_cast<uint32_t *>(old_moments), capacity, 0};
    Records out{out_values, out_moments, capacity, rows};
    const int grid = (rows - 1) / group_size + 1;
    if (bf16) gather_refinement<true><<<grid, 128, 0, stream>>>(old, out, parents, slots, seed);
    else gather_refinement<false><<<grid, 128, 0, stream>>>(old, out, parents, slots, seed);
    return cudaGetLastError();
}
