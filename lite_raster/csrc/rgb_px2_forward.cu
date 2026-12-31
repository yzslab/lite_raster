// Stage 4E: High-throughput 16x8 Half2 Cholesky forward rasterizer.
// Optimizations:
//   - Packed 16B-aligned Splat2RowCoeff (LDS.128 loads 4 splats' peak+offset!) & Splat2RGB (LDS.128!)
//   - Direct scalar __half writes in stage_round_cholesky (zero warp shuffles!)
//   - Software-pipelined 16-splat blend_chunk_16 (overlaps h2_exp2 of j+2 with blend of j, zero branch divergence!)
//   - Bucket offsets and split scheduling share a tile scan.
#include <cuda/atomic>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include "px2_common.cuh"

namespace lite_raster {
namespace px2 {
namespace {

constexpr int kSplitSlack = 512;
constexpr int kTailReorderMax = 8192;
constexpr uint32_t kColorFlush = 64u;
constexpr uint32_t kColorFlushMask = kColorFlush - 1u;
constexpr int kBlendChunk = 16;

template<int Threads, int Items>
__global__ void refresh_tile_order(Px2ForwardArgs a, bool cold) {
    const int cam = blockIdx.x;
    const int write = a.tile_order_write[cam];
    if (write < 0 || (write == a.tile_order_read[cam]) != cold) return;
    const int plane = a.tw * a.th;
    uint32_t length[Items], order[Items];
    #pragma unroll
    for (int k = 0; k < Items; ++k) {
        const int tile = threadIdx.x * Items + k;
        length[k] = 0;
        order[k] = tile;
        if (tile < plane) {
            const uint2 range = a.tile_ranges[cam * plane + tile];
            length[k] = 1u + ((range.y > range.x) ? (range.y - range.x) : 0u);
        }
    }
    using Sort = cub::BlockRadixSort<uint32_t, Threads, Items, uint32_t>;
    __shared__ typename Sort::TempStorage scratch;
    Sort(scratch).SortDescendingBlockedToStriped(length, order);
    #pragma unroll
    for (int k = 0; k < Items; ++k) {
        const int rank = threadIdx.x + k * Threads;
        if (rank < plane) a.tile_order[write + rank] = order[k];
    }
}

#ifdef LITE_PARITY_HISTOGRAM_TILE_ORDER
__device__ __forceinline__ int tile_order_bin(uint2 range) {
    const uint32_t length = range.y > range.x ? range.y - range.x : 0u;
    if (length == 0) return 0;
    const int exponent = 31 - __clz(length);
    const uint32_t fraction = (length >> max(0, exponent - 5)) & 31u;
    return exponent * 32 + int(fraction);
}

template <int Threads, int Items>
__global__ void refresh_tile_order_histogram(Px2ForwardArgs a, bool cold) {
    const int cam = blockIdx.x;
    const int write = a.tile_order_write[cam];
    if (write < 0 || (write == a.tile_order_read[cam]) != cold) return;
    const int plane = a.tw * a.th;
    constexpr int bins = 1024;
    constexpr int scan_items = bins / Threads;
    using Scan = cub::BlockScan<uint32_t, Threads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ uint32_t offsets[bins];
    int keys[Items];
    for (int i = threadIdx.x; i < bins; i += Threads) offsets[i] = 0;
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int tile = threadIdx.x + i * Threads;
        const uint32_t live = __ballot_sync(0xffffffffu, tile < plane);
        keys[i] = tile < plane ? tile_order_bin(a.tile_ranges[cam * plane + tile]) : 0;
        if (tile < plane) {
            const uint32_t peers = __match_any_sync(live, keys[i]);
            if ((threadIdx.x & 31) == __ffs(peers) - 1)
                atomicAdd(offsets + keys[i], __popc(peers));
        }
    }
    __syncthreads();

    uint32_t counts[scan_items], starts[scan_items];
    #pragma unroll
    for (int i = 0; i < scan_items; ++i)
        counts[i] = offsets[bins - 1 - (threadIdx.x * scan_items + i)];
    Scan(scan).ExclusiveSum(counts, starts);
    #pragma unroll
    for (int i = 0; i < scan_items; ++i)
        offsets[bins - 1 - (threadIdx.x * scan_items + i)] = starts[i];
    __syncthreads();

    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int tile = threadIdx.x + i * Threads;
        const uint32_t live = __ballot_sync(0xffffffffu, tile < plane);
        if (tile < plane) {
            const uint32_t peers = __match_any_sync(live, keys[i]);
            const int leader = __ffs(peers) - 1;
            uint32_t first = 0u;
            if (lane == leader) first = atomicAdd(offsets + keys[i], __popc(peers));
            first = __shfl_sync(peers, first, leader);
            const uint32_t preceding = peers & ((1u << lane) - 1u);
            a.tile_order[write + first + __popc(preceding)] = tile;
        }
    }
}
#endif

__device__ __forceinline__ Px2Splat load_splat_record(const Px2ForwardArgs& a, int g) {
    if (a.splats) {
        Px2Splat s;
        const uint4* src = reinterpret_cast<const uint4*>(a.splats + g);
        uint4* dst = reinterpret_cast<uint4*>(&s);
        dst[0] = src[0];
        dst[1] = src[1];
        return s;
    }
    Px2Splat s;
    s.xy = a.xy[g];
    const float* c = a.conics + 3 * g;
    s.c0 = c[0]; s.c1 = c[1]; s.c2 = c[2];
    s.gid = g;
    const float* rgb = a.colors + 3 * g;
#ifdef LITE_RASTER_PX2_AUTOGRAD
    const float op = a.opacities[g];
#else
    const float op = fminf(a.opacities[g], a.alpha_cap);
#endif
    const float log2_op = (op >= kMinAlpha) ? __log2f(op) : -16.0f;
    s.rg = __floats2half2_rn(rgb[0], rgb[1]);
    s.bo = __floats2half2_rn(rgb[2], log2_op);
    return s;
}

struct TilePlanRule {
    uint32_t bucket_shift, bucket_mask, split_len, split_threshold, max_splits;
};

__device__ __forceinline__ TilePlanRule tile_plan_rule(const Px2ForwardArgs& a, int num_tiles,
                                                       int pair_count, bool enable_splits) {
    const uint32_t bucket_shift = bucket_shift_for(num_tiles, pair_count);
    const uint32_t bucket_mask = (1u << bucket_shift) - 1u;

    const uint32_t split_len = a.preferred_split_parts > 0
        ? max(128, (pair_count / a.preferred_split_parts + 127) & ~127)
        : ((num_tiles <= 8192) ? 256u : 512u);
    const uint32_t split_threshold = a.preferred_split_parts > 0 ? 2u * split_len : split_len;
    const int capacity = a.split_work_counter ? a.max_split_parts : min(a.max_split_parts, kSplitSlack);
    const uint32_t max_splits = enable_splits ? uint32_t(max(0, capacity)) : 0u;
    return {bucket_shift, bucket_mask, split_len, split_threshold, max_splits};
}

__device__ __forceinline__ uint32_t count_tile_splits(uint32_t depth, uint32_t split_len, bool resident) {
    const uint32_t parts = (depth + split_len - 1u) / split_len;
    return resident ? parts : min(8u, parts);
}

__device__ __forceinline__ void publish_tile_plan(const Px2ForwardArgs& a, const TilePlanRule& rule,
                                                  int num_tiles, uint32_t buckets, uint32_t split_parts) {
    const uint32_t total = min(buckets, (uint32_t)a.max_buckets);
    a.tile_bucket_off[num_tiles] = total;
    a.plan->bucket_shift = rule.bucket_shift;
    a.plan->total_buckets = total;
    a.plan->order_base = (total > kTailReorderMax) ? (total - kTailReorderMax) : 0u;
    a.plan->total_split_parts = min(split_parts, rule.max_splits);
    a.plan->split_len = rule.split_len;
    if (a.split_work_counter) *a.split_work_counter = 0u;
}

__global__ __launch_bounds__(1024)
void plan_buckets_and_splits_kernel(Px2ForwardArgs a, const int* __restrict__ d_pair_count,
                                    int max_pairs, bool enable_splits) {
    const int num_tiles = a.cameras * a.tw * a.th;
    const int tid = threadIdx.x;
    const int pair_count = d_pair_count ? min(*d_pair_count, max_pairs) : max_pairs;
    const auto rule = tile_plan_rule(a, num_tiles, pair_count, enable_splits);

    using BlockScan = cub::BlockScan<uint32_t, 1024>;
    __shared__ typename BlockScan::TempStorage scan_smem;
    __shared__ uint32_t running_buckets;
    __shared__ uint32_t s_split_total;
    if (tid == 0) {
        running_buckets = 0u;
        s_split_total = 0u;
    }
    for (uint32_t part = tid; part < rule.max_splits; part += blockDim.x) {
        a.split_tile_list[part] = 0xffffffffu;
    }
    __syncthreads();

    // Process 4096 tiles per iteration (4 items/thread) -> only 8 iterations for 32k tiles!
    constexpr int kItems = 4;
    for (int base = 0; base < num_tiles; base += 1024 * kItems) {
        uint32_t nb[kItems];
        uint32_t nb_sum = 0u;
        #pragma unroll
        for (int k = 0; k < kItems; ++k) {
            const int t = base + tid * kItems + k;
            uint32_t b = 0u;
            if (t < num_tiles) {
                const uint2 r = a.tile_ranges[t];
                const uint32_t depth = (r.y > r.x) ? (r.y - r.x) : 0u;
                b = (depth + rule.bucket_mask) >> rule.bucket_shift;
                if (a.split_first) a.split_first[t] = 0xffffffffu;
                if (rule.max_splits && depth > rule.split_threshold) {
                    const uint32_t parts = count_tile_splits(depth, rule.split_len, a.split_work_counter != nullptr);
                    const uint32_t p0 = atomicAdd(&s_split_total, parts);
                    if (p0 + parts <= rule.max_splits) {
                        a.split_first[t] = p0;
                        for (uint32_t p = 0; p < parts; ++p) {
                            a.split_tile_list[p0 + p] = (uint32_t)t;
                            a.split_ready[p0 + p] = 0u;
                        }
                    }
                }
            }
            nb[k] = b;
            nb_sum += b;
        }

        uint32_t off = 0u, chunk_total = 0u;
        BlockScan(scan_smem).ExclusiveSum(nb_sum, off, chunk_total);
        uint32_t cur = running_buckets + off;
        #pragma unroll
        for (int k = 0; k < kItems; ++k) {
            const int t = base + tid * kItems + k;
            if (t < num_tiles) a.tile_bucket_off[t] = cur;
            cur += nb[k];
        }
        __syncthreads();
        if (tid == 0) running_buckets += chunk_total;
        __syncthreads();
    }

    if (tid == 0) publish_tile_plan(a, rule, num_tiles, running_buckets, s_split_total);
}

constexpr uint64_t kPlanPartial = uint64_t{1} << 63;
constexpr uint64_t kPlanPrefix = uint64_t{1} << 62;
constexpr uint64_t kPlanStatusMask = kPlanPartial | kPlanPrefix;

__global__ __launch_bounds__(kParallelPlanThreads)
void plan_tile_chunks_kernel(Px2ForwardArgs a, const int* __restrict__ d_pair_count,
                             int max_pairs, bool enable_splits, uint64_t* scratch) {
    // Tickets ensure every predecessor has started before a block waits for its prefix.
    using Status = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>;
    using BlockScan = cub::BlockScan<uint64_t, kParallelPlanThreads>;
    __shared__ typename BlockScan::TempStorage scan;
    __shared__ uint32_t chunk;
    __shared__ uint64_t before;
    if (threadIdx.x == 0)
        chunk = uint32_t(Status(scratch[0]).fetch_add(1, cuda::memory_order_relaxed));
    __syncthreads();

    const int num_tiles = a.cameras * a.tw * a.th;
    const int pair_count = d_pair_count ? min(*d_pair_count, max_pairs) : max_pairs;
    const auto rule = tile_plan_rule(a, num_tiles, pair_count, enable_splits);
    const int first = (chunk * kParallelPlanThreads + threadIdx.x) * kParallelPlanItems;
    uint32_t buckets[kParallelPlanItems]{};
    uint32_t splits[kParallelPlanItems]{};
    // The low word holds bucket counts, which cannot exceed the signed pair count.
    uint64_t own = 0;
    #pragma unroll
    for (int j = 0; j < kParallelPlanItems; ++j) {
        const int tile = first + j;
        if (tile >= num_tiles) break;
        const uint2 range = a.tile_ranges[tile];
        const uint32_t depth = range.y > range.x ? range.y - range.x : 0u;
        buckets[j] = (depth + rule.bucket_mask) >> rule.bucket_shift;
        if (rule.max_splits && depth > rule.split_threshold)
            splits[j] = count_tile_splits(depth, rule.split_len, a.split_work_counter != nullptr);
        own += (uint64_t(splits[j]) << 32) | buckets[j];
    }

    uint64_t local, aggregate;
    BlockScan(scan).ExclusiveSum(own, local, aggregate);
    if (threadIdx.x == 0) {
        Status current(scratch[chunk + 1]);
        current.store(aggregate | kPlanPartial, cuda::memory_order_release);
        uint64_t prefix = 0;
        for (int prev = int(chunk) - 1; prev >= 0; --prev) {
            Status previous(scratch[prev + 1]);
            uint64_t value;
            do {
                value = previous.load(cuda::memory_order_acquire);
            } while (value == 0);
            prefix += value & ~kPlanStatusMask;
            if (value & kPlanPrefix) break;
        }
        before = prefix;
        const uint64_t scan_end = prefix + aggregate;
        current.store(scan_end | kPlanPrefix, cuda::memory_order_release);
        if (chunk + 1 == gridDim.x)
            publish_tile_plan(a, rule, num_tiles, uint32_t(scan_end), uint32_t(scan_end >> 32));
    }
    __syncthreads();

    const uint64_t offset = before + local;
    uint32_t bucket = uint32_t(offset), split = uint32_t(offset >> 32);
    #pragma unroll
    for (int j = 0; j < kParallelPlanItems; ++j) {
        const int tile = first + j;
        if (tile >= num_tiles) break;
        a.tile_bucket_off[tile] = bucket;
        bucket += buckets[j];
        const uint32_t end = split + splits[j];
        const bool fits = splits[j] && end <= rule.max_splits;
        if (a.split_first) a.split_first[tile] = fits ? split : 0xffffffffu;
        for (uint32_t part = split; part < min(end, rule.max_splits); ++part) {
            a.split_tile_list[part] = fits ? uint32_t(tile) : 0xffffffffu;
            if (fits) a.split_ready[part] = 0u;
        }
        split = end;
    }
}

// Packed 16B-aligned shared-memory layout for LDS.128 4-splat loads & 0-shuffle staging!
struct Splat2RowCoeff {
    __half2 peak;    // (l_s0, l_s1)
    __half2 offset;  // (u_s0, u_s1)
};
static_assert(sizeof(Splat2RowCoeff) == 8, "8B per pair -> 16B LDS.128 loads 2 pairs (4 splats)!");

struct alignas(16) Splat2RGB {
    __half2 rg[2];
    __half2 bn[2];   // (b, -1.0h)
};
static_assert(sizeof(Splat2RGB) == 16, "16B LDS.128 loads 2 splats' appearance at once!");

struct ForwardSmem {
    alignas(16) Splat2RowCoeff rows[kTileH][kTilePixels / 2];  // 8 * 64 * 8 = 4096 B
    alignas(16) __half2 slope[kTilePixels / 2];                // 64 * 4 = 256 B
    alignas(16) Splat2RGB rgb[kTilePixels / 2];                // 64 * 16 = 1024 B
};

__device__ __forceinline__ void store_splat_smem(
    ForwardSmem& sm, int j, float a_ch, float b_ch, float c_ch,
    float u_base, float v_base, float log2_op, __half2 rg, __half2 bn) {
    const int pair = j >> 1;
    const int sub = j & 1;
    #pragma unroll
    for (int r = 0; r < kTileH; ++r) {
        const float u = fmaf(b_ch, float(r), u_base);
        const float v = fmaf(c_ch, float(r), v_base);
        __half* dst = reinterpret_cast<__half*>(&sm.rows[r][pair]);
        dst[sub]     = __float2half_rn(fmaf(-v, v, log2_op));
        dst[2 + sub] = __float2half_rn(u);
    }
    reinterpret_cast<__half*>(&sm.slope[pair])[sub] = __float2half_rn(a_ch);
    sm.rgb[pair].rg[sub] = rg;
    sm.rgb[pair].bn[sub] = bn;
}

template <bool Compact>
__device__ __forceinline__ int stage_round_cholesky(
    ForwardSmem& sm, const Px2ForwardArgs& a, uint32_t begin, int count,
    float tile_x0, float tile_y0, int tid) {
    if (tid < count) {
        const int g = a.pair_ids[begin + tid];
        float2 xy;
        float qx, qy, qz;
        __half2 rg, bo;
        if constexpr (Compact) {
            const auto geom = a.compact_geometry[g];
            const auto color = a.compact_color[g];
            xy = geom.xy;
            qx = -__low2float(geom.q_ab);
            qy = -__high2float(geom.q_ab);
            qz = -__low2float(geom.q_c_opacity);
            rg = color.rg;
            bo = color.bo;
        } else {
            const Px2Splat s = load_splat_record(a, g);
            xy = s.xy;
            qx = kHalfLog2e * s.c0;
            qy = kHalfLog2e * s.c1;
            qz = kHalfLog2e * s.c2;
            rg = s.rg;
            bo = s.bo;
        }
        const float det = qx * qz - qy * qy;
        const float lo = __high2float(bo);
        if (qx > 0.f && qz > 0.f && det > 0.f && lo >= kMinAlphaLog2) {
            const float inv_a = rsqrtf(qx);
            const float a_ch = qx * inv_a;
            const float b_ch = qy * inv_a;
            const float c_ch = sqrtf(fmaxf(0.f, fmaf(-b_ch, b_ch, qz)));
            const float dx0 = tile_x0 - xy.x;
            const float dy0 = tile_y0 - xy.y;
            store_splat_smem(sm, tid, a_ch, b_ch, c_ch,
                             a_ch * dx0 + b_ch * dy0, c_ch * dy0, lo,
                             rg, __halves2half2(__low2half(bo), __float2half_rn(-1.f)));
        } else {
            store_splat_smem(sm, tid, 0.f, 0.f, 0.f, 0.f, 0.f, -1000.f,
                             __float2half2_rn(0.f), __floats2half2_rn(0.f, -1.f));
        }
    }
    if ((count & 1) && tid == count) {
        store_splat_smem(sm, count, 0.f, 0.f, 0.f, 0.f, 0.f, -1000.f,
                         __float2half2_rn(0.f), __floats2half2_rn(0.f, -1.f));
    }
    __syncthreads();
    return (count + 1) & ~1;
}

struct PixelAccum {
    __half2 rg_h;
    __half2 bt_h;
    float r_f, g_f, b_f;
    uint32_t last;
};

__device__ __forceinline__ void flush_pixel(PixelAccum& px, float t_mult) {
    const float2 rg = __half22float2(px.rg_h);
    const float b = __low2float(px.bt_h);
    px.r_f += rg.x * t_mult;
    px.g_f += rg.y * t_mult;
    px.b_f += b * t_mult;
    px.rg_h = __float2half2_rn(0.f);
    px.bt_h = __halves2half2(__float2half_rn(0.f), __high2half(px.bt_h));
}

__device__ __forceinline__ void blend_one(PixelAccum& px, __half alpha, __half2 rg, __half2 bn, uint32_t member) {
    const __half T = __high2half(px.bt_h);
    const __half w = __hmul(alpha, T);
    const __half2 w2 = __half2half2(w);
    px.rg_h = __hfma2(w2, rg, px.rg_h);
    px.bt_h = __hfma2(w2, bn, px.bt_h);
    px.last = member;
}

struct Splat4Coeffs {
    alignas(16) __half2 rows[4];   // [peak0, off0, peak1, off1] -> 1x LDS.128!
    alignas(8)  __half2 slopes[2]; // [slope0, slope1] -> 1x LDS.64!
};

__device__ __forceinline__ Splat4Coeffs load_4_coeffs(const Splat2RowCoeff* row_ptr, const __half2* slope_ptr, int j) {
    const int pair = j >> 1;
    Splat4Coeffs c;
    *reinterpret_cast<uint4*>(c.rows) = *reinterpret_cast<const uint4*>(row_ptr + pair);
    *reinterpret_cast<uint2*>(c.slopes) = *reinterpret_cast<const uint2*>(slope_ptr + pair);
    return c;
}

struct Splat2Eval {
    Splat2RGB rgb;
    __half2 power;
    __half2 alpha;
};

__device__ __forceinline__ Splat2Eval eval_splat2_from4(
    const Splat2RGB* rgb_ptr, const Splat4Coeffs& c, int j, __half2 lx_h2) {
    const int pair = j >> 1;
    const int sub = pair & 1;
    const __half2 u = __hfma2(c.slopes[sub], lx_h2, c.rows[2 * sub + 1]);
    const __half2 p = __hfma2(__hneg2(u), u, c.rows[2 * sub]);
    Splat2Eval ev;
    *reinterpret_cast<uint4*>(&ev.rgb) = *reinterpret_cast<const uint4*>(rgb_ptr + pair);
    ev.power = p;
    ev.alpha = h2_exp2(p);
    return ev;
}

__device__ __forceinline__ Splat2Eval eval_splat2_direct(
    const Splat2RowCoeff* row_ptr, const __half2* slope_ptr, const Splat2RGB* rgb_ptr, int j, __half2 lx_h2) {
    const int pair = j >> 1;
    const Splat2RowCoeff rc = row_ptr[pair];
    const __half2 u = __hfma2(slope_ptr[pair], lx_h2, rc.offset);
    const __half2 p = __hfma2(__hneg2(u), u, rc.peak);
    Splat2Eval ev;
    *reinterpret_cast<uint4*>(&ev.rgb) = *reinterpret_cast<const uint4*>(rgb_ptr + pair);
    ev.power = p;
    ev.alpha = h2_exp2(p);
    return ev;
}

template<bool TrackHit>
__device__ __forceinline__ void blend_splat2(PixelAccum& px, const Splat2Eval& ev,
                                             uint32_t member, __half h_min_p
#ifdef LITE_RASTER_PX2_AUTOGRAD
                                             , __half stop, uint32_t& accepted, bool& stopped
#endif
                                             ) {
    if (__hge(__low2half(ev.power), h_min_p)) {
#ifdef LITE_RASTER_PX2_AUTOGRAD
        const __half alpha = __hmin(__low2half(ev.alpha), __float2half_rn(kMaxAlpha));
        const __half T = __high2half(px.bt_h);
        const __half next = __hsub(T, __hmul(alpha, T));
        if (__hle(next, stop)) {
            stopped = true;
            return;
        }
        blend_one(px, alpha, ev.rgb.rg[0], ev.rgb.bn[0], member + 1u);
        if constexpr (TrackHit) accepted |= 1u << ((member + 0u) & 15u);
#else
        blend_one(px, __low2half(ev.alpha), ev.rgb.rg[0], ev.rgb.bn[0], member + 1u);
#endif
    }
    if (__hge(__high2half(ev.power), h_min_p)) {
#ifdef LITE_RASTER_PX2_AUTOGRAD
        const __half alpha = __hmin(__high2half(ev.alpha), __float2half_rn(kMaxAlpha));
        const __half T = __high2half(px.bt_h);
        const __half next = __hsub(T, __hmul(alpha, T));
        if (__hle(next, stop)) {
            stopped = true;
            return;
        }
        blend_one(px, alpha, ev.rgb.rg[1], ev.rgb.bn[1], member + 2u);
        if constexpr (TrackHit) accepted |= 1u << ((member + 1u) & 15u);
#else
        blend_one(px, __high2half(ev.alpha), ev.rgb.rg[1], ev.rgb.bn[1], member + 2u);
#endif
    }
}

// Software-pipelined 16-splat chunk: overlaps LDS.128 + h2_exp2 of j+2 with blend of j!
template<bool TrackHit>
__device__ __forceinline__ bool blend_chunk_16(
    PixelAccum& px, const Splat2RowCoeff* row_ptr, const __half2* slope_ptr, const Splat2RGB* rgb_ptr,
    int j_begin, int j_end, __half2 lx_h2, uint32_t member_base, __half h_min_p, __half h_stop_T
#ifdef LITE_RASTER_PX2_AUTOGRAD
    , uint32_t& accepted
#endif
    ) {
    if (j_end - j_begin == kBlendChunk) {
        Splat4Coeffs c = load_4_coeffs(row_ptr, slope_ptr, j_begin);
        Splat2Eval next = eval_splat2_from4(rgb_ptr, c, j_begin, lx_h2);
        #pragma unroll
        for (int p = 0; p < kBlendChunk; p += 4) {
            if (__hle(__high2half(px.bt_h), h_stop_T)) return true;
            #pragma unroll
            for (int q = 0; q < 4; q += 2) {
                const Splat2Eval cur = next;
                const int nxt = p + q + 2;
                if (nxt < kBlendChunk) {
                    if ((nxt & 3) == 0) c = load_4_coeffs(row_ptr, slope_ptr, j_begin + nxt);
                    next = eval_splat2_from4(rgb_ptr, c, j_begin + nxt, lx_h2);
                }
#ifdef LITE_RASTER_PX2_AUTOGRAD
                bool stopped = false;
                blend_splat2<TrackHit>(px, cur, member_base + uint32_t(p + q), h_min_p, h_stop_T, accepted, stopped);
                if (stopped) return true;
#else
                blend_splat2<TrackHit>(px, cur, member_base + uint32_t(p + q), h_min_p);
#endif
            }
        }
        return __hle(__high2half(px.bt_h), h_stop_T);
    }
    for (int j = j_begin; j < j_end; j += 2) {
        if (__hle(__high2half(px.bt_h), h_stop_T)) return true;
        const Splat2Eval cur = eval_splat2_direct(row_ptr, slope_ptr, rgb_ptr, j, lx_h2);
#ifdef LITE_RASTER_PX2_AUTOGRAD
        bool stopped = false;
        blend_splat2<TrackHit>(px, cur, member_base + uint32_t(j - j_begin), h_min_p, h_stop_T, accepted, stopped);
        if (stopped) return true;
#else
        blend_splat2<TrackHit>(px, cur, member_base + uint32_t(j - j_begin), h_min_p);
#endif
    }
    return __hle(__high2half(px.bt_h), h_stop_T);
}

template <bool HasBg, bool Compact = false, bool TrackHit = true>
__device__ __forceinline__ void render_px2_tile(const Px2ForwardArgs& a, const BucketPlan& plan,
                                              bool enable_splits, uint32_t bid) {
    const int num_tiles = a.cameras * a.tw * a.th;
    const uint32_t total_splits = enable_splits ? plan.total_split_parts : 0u;

    bool is_split = false;
    uint32_t tile_id = 0u;
    uint32_t split_first_idx = 0u;
    int split_p = 0;
    int split_n = 1;
    uint32_t span_begin = 0u, span_end = 0u;

    if (bid < total_splits) {
        is_split = true;
        tile_id = a.split_tile_list[bid];
        if (tile_id == 0xffffffffu) return;
        split_first_idx = a.split_first[tile_id];
        split_p = int(bid - split_first_idx);
        const uint2 r = a.tile_ranges[tile_id];
        const uint32_t depth = (r.y > r.x) ? (r.y - r.x) : 0u;
        split_n = int(count_tile_splits(depth, plan.split_len, a.split_work_counter != nullptr));
        const uint32_t cap_depth = (uint32_t)split_n * plan.split_len;
        const uint32_t shrink = (cap_depth > depth) ? ((cap_depth - depth) & ~kColorFlushMask) : 0u;
        const uint32_t last_begin = (uint32_t)(split_n - 1) * plan.split_len - shrink;
        span_begin = (split_p + 1 == split_n) ? last_begin : (uint32_t)split_p * plan.split_len;
        span_end = (split_p + 1 == split_n) ? depth : min((uint32_t)(split_p + 1) * plan.split_len, last_begin);
    } else {
        tile_id = bid - total_splits;
        if ((int)tile_id >= num_tiles) return;
        if (a.tile_order) {
            const int plane = a.tw * a.th;
            const unsigned cam = tile_id % a.cameras;
            const unsigned rank = tile_id / a.cameras;
            tile_id = cam * plane + a.tile_order[a.tile_order_read[cam] + rank];
        }
        if (enable_splits && a.split_first && a.split_first[tile_id] != 0xffffffffu) return;
        const uint2 r = a.tile_ranges[tile_id];
        span_begin = 0u;
        span_end = (r.y > r.x) ? (r.y - r.x) : 0u;
    }

    const int tid = threadIdx.x;
    const int lx = tid & 15;
    const int ly = tid >> 4;

    const int plane_tiles = a.tw * a.th;
    const int cam = int(tile_id) / plane_tiles;
    const int local_tile = int(tile_id) - cam * plane_tiles;
    const int ty = local_tile / a.tw;
    const int tx = local_tile - ty * a.tw;

    const int px_x = tx * kTileW + lx;
    const int px_y = ty * kTileH + ly;
    const bool inside = (px_x < a.W && px_y < a.H);
    const float tile_x0 = float(tx * kTileW) + a.pixel_offset;
    const float tile_y0 = float(ty * kTileH) + a.pixel_offset;
    const __half2 lx_h2 = __float2half2_rn(float(lx));
    const __half h_min_p = __float2half_rn(kMinAlphaLog2);
    const __half h_stop_T = __float2half_rn(kStopTransmittance * kHalfColorScale);

    const uint2 range = a.tile_ranges[tile_id];
    const uint32_t bucket_shift = plan.bucket_shift;
    const uint32_t bucket_mask = (1u << bucket_shift) - 1u;
    const uint32_t first_bucket = a.tile_bucket_off[tile_id];
    uint32_t bucket_slot = first_bucket + (span_begin >> bucket_shift);

    __shared__ ForwardSmem sm;
    __shared__ uint32_t s_max_contrib;
#ifdef LITE_RASTER_PX2_AUTOGRAD
    __shared__ uint32_t hit_groups[kTilePixels / kBlendChunk];
#endif

    PixelAccum px{};
    px.rg_h = __float2half2_rn(0.f);
    px.bt_h = __floats2half2_rn(0.f, kHalfColorScale);
    px.r_f = 0.f; px.g_f = 0.f; px.b_f = 0.f;
    px.last = 0u;

    bool done = !inside;
    const int count = int(span_end - span_begin);
    const uint32_t abs_begin = range.x + span_begin;
    const uint32_t first_slot_this_part = bucket_slot;

    const Splat2RowCoeff* row_ptr = sm.rows[ly];
    const uint32_t output_mask = bucket_mask & kColorFlushMask;

    for (int off = 0; off < count; off += kTilePixels) {
        if (off > 0 && __syncthreads_count(done) == kTilePixels) break;
        const int round_n = min(kTilePixels, count - off);
#ifdef LITE_RASTER_PX2_AUTOGRAD
        if (TrackHit && a.hit && tid < kTilePixels / kBlendChunk) hit_groups[tid] = 0;
#endif
        const int pair_limit = stage_round_cholesky<Compact>(sm, a, abs_begin + uint32_t(off), round_n, tile_x0, tile_y0, tid);

        if (!done) {
            for (int j_begin = 0; !done && j_begin < pair_limit; j_begin += kBlendChunk) {
                const uint32_t depth_rel = uint32_t(off + j_begin);
                if (depth_rel != 0u && (depth_rel & output_mask) == 0u) {
                    const float2 rg = __half22float2(px.rg_h);
                    const float r = px.r_f + rg.x;
                    const float g = px.g_f + rg.y;
                    const float b = px.b_f + __low2float(px.bt_h);
                    const __half T = __high2half(px.bt_h);
                    if ((depth_rel & kColorFlushMask) == 0u) {
                        px.r_f = r;
                        px.g_f = g;
                        px.b_f = b;
                        px.rg_h = __float2half2_rn(0.f);
                        px.bt_h = __halves2half2(__float2half_rn(0.f), T);
                    }
                    if ((depth_rel & bucket_mask) == 0u) {
                        if (bucket_slot < (uint32_t)a.max_buckets)
                            a.checkpoints[checkpoint_slot_offset(bucket_slot, lx, ly)] = pack_checkpoint(
                                T, __float2half_rn(r), __float2half_rn(g), __float2half_rn(b));
                        ++bucket_slot;
                    }
                }
#ifdef LITE_RASTER_PX2_AUTOGRAD
                uint32_t accepted = 0;
#endif
                done = blend_chunk_16<TrackHit>(px, row_ptr, sm.slope, sm.rgb, j_begin, min(j_begin + kBlendChunk, pair_limit),
                                      lx_h2, span_begin + depth_rel, h_min_p, h_stop_T
#ifdef LITE_RASTER_PX2_AUTOGRAD
                                      , accepted
#endif
                                      );
#ifdef LITE_RASTER_PX2_AUTOGRAD
                if (TrackHit && a.hit && accepted) {
#if __CUDA_ARCH__ >= 800
                    const unsigned peers = __match_any_sync(__activemask(), j_begin);
                    const unsigned combined = __reduce_or_sync(peers, accepted);
                    if ((tid & 31) == __ffs(peers) - 1) atomicOr(hit_groups + j_begin / kBlendChunk, combined);
#else
                    atomicOr(hit_groups + j_begin / kBlendChunk, accepted);
#endif
                }
#endif
            }
        }
        __syncthreads();
#ifdef LITE_RASTER_PX2_AUTOGRAD
        if (TrackHit && a.hit && tid < round_n && (hit_groups[tid / kBlendChunk] & (1u << (tid % kBlendChunk))))
            atomicExch(a.hit + a.pair_ids[abs_begin + uint32_t(off + tid)], 1);
#endif
    }

    flush_pixel(px, 1.0f);
    __half exit_T = __high2half(px.bt_h);
    uint32_t last_contrib = inside ? px.last : 0u;

    bool write_final = !is_split;
    if (is_split) {
        const uint32_t my_idx = split_first_idx + uint32_t(split_p);
        const uint32_t slot_px = my_idx * kTilePixels + uint32_t(tid);

        if (split_p == 0) {
            a.split_exit[slot_px] = pack_checkpoint(exit_T, __float2half_rn(px.r_f), __float2half_rn(px.g_f), __float2half_rn(px.b_f));
            a.split_last[slot_px] = last_contrib | ((__hle(exit_T, h_stop_T) && inside) ? kTileSplitStopped : 0u);
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(a.split_ready[my_idx]).store(1u, cuda::memory_order_release);
            }
            if (split_n == 1) write_final = true;
        } else {
            const uint32_t prev_idx = my_idx - 1u;
            if (tid == 0) {
                cuda::atomic_ref<uint32_t, cuda::thread_scope_device> ref(a.split_ready[prev_idx]);
                while (ref.load(cuda::memory_order_acquire) == 0u) __nanosleep(64);
            }
            __syncthreads();

            const uint32_t prev_slot_px = prev_idx * kTilePixels + uint32_t(tid);
            const uint2 prev_ex = a.split_exit[prev_slot_px];
            const uint32_t prev_l = a.split_last[prev_slot_px];
            const bool prev_stopped = (prev_l & kTileSplitStopped) != 0u;
            __half prev_T_h;
            __half prev_rgb_h[3];
            unpack_checkpoint(prev_ex, prev_T_h, prev_rgb_h);

            const float T_start_norm = __half2float(prev_T_h) * kHalfColorInvScale;
            const float r_start = __half2float(prev_rgb_h[0]);
            const float g_start = __half2float(prev_rgb_h[1]);
            const float b_start = __half2float(prev_rgb_h[2]);

            // Boundary at span_begin is the exit of bucket (first_slot_this_part - 1).
            if (inside) {
                if (first_slot_this_part > 0u && (first_slot_this_part - 1u) < (uint32_t)a.max_buckets) {
                    a.checkpoints[checkpoint_slot_offset(first_slot_this_part - 1u, lx, ly)] = prev_ex;
                }
                if (!prev_stopped) {
                    for (uint32_t sl = first_slot_this_part; sl < bucket_slot && sl < (uint32_t)a.max_buckets; ++sl) {
                        const uint32_t ck_off = checkpoint_slot_offset(sl, lx, ly);
                        __half loc_T;
                        __half loc_rgb[3];
                        unpack_checkpoint(a.checkpoints[ck_off], loc_T, loc_rgb);
                        a.checkpoints[ck_off] = pack_checkpoint(
                            __float2half_rn(T_start_norm * __half2float(loc_T)),
                            __float2half_rn(r_start + T_start_norm * __half2float(loc_rgb[0])),
                            __float2half_rn(g_start + T_start_norm * __half2float(loc_rgb[1])),
                            __float2half_rn(b_start + T_start_norm * __half2float(loc_rgb[2])));
                    }
                }
            }

            if (prev_stopped) {
                px.r_f = r_start; px.g_f = g_start; px.b_f = b_start;
                exit_T = prev_T_h;
                last_contrib = prev_l & ~kTileSplitStopped;
            } else {
                px.r_f = r_start + T_start_norm * px.r_f;
                px.g_f = g_start + T_start_norm * px.g_f;
                px.b_f = b_start + T_start_norm * px.b_f;
                exit_T = __float2half_rn(T_start_norm * __half2float(exit_T));
                if (last_contrib == 0u) last_contrib = prev_l & ~kTileSplitStopped;
            }

            const bool now_stopped = prev_stopped || (__hle(exit_T, h_stop_T) && inside);
            if (split_p + 1 < split_n) {
                a.split_exit[slot_px] = pack_checkpoint(exit_T, __float2half_rn(px.r_f), __float2half_rn(px.g_f), __float2half_rn(px.b_f));
                a.split_last[slot_px] = last_contrib | (now_stopped ? kTileSplitStopped : 0u);
                __threadfence();
                __syncthreads();
                if (tid == 0) {
                    cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(a.split_ready[my_idx]).store(1u, cuda::memory_order_release);
                }
            } else {
                write_final = true;
            }
        }
    }

    if (!write_final) return;

    const float T_norm = __half2float(exit_T) * kHalfColorInvScale;
    float out_r = px.r_f * kHalfColorInvScale;
    float out_g = px.g_f * kHalfColorInvScale;
    float out_b = px.b_f * kHalfColorInvScale;
    if constexpr (HasBg) {
        const float* bg = a.bg_color + cam * 3;
        out_r += T_norm * bg[0];
        out_g += T_norm * bg[1];
        out_b += T_norm * bg[2];
    }

#ifdef LITE_RASTER_PX2_AUTOGRAD
    if (inside) {
        const uint32_t area = uint32_t(a.W) * uint32_t(a.H);
        const uint32_t pixel = uint32_t(px_y) * uint32_t(a.W) + uint32_t(px_x);
        float* rgb = a.rgb_image + uint32_t(cam * 3) * area + pixel;
        // Preserve the RGB rounding of the packed path without saving or unpacking it.
        rgb[0] = __half2float(__float2half_rn(out_r));
        rgb[area] = __half2float(__float2half_rn(out_g));
        rgb[2 * area] = __half2float(__float2half_rn(out_b));
        if (a.transmittance) a.transmittance[uint32_t(cam) * area + pixel] = T_norm;
        if (a.alpha_image) a.alpha_image[uint32_t(cam) * area + pixel] = 1.f - T_norm;
    }
#else
    const float r_odd = __shfl_down_sync(0xffffffffu, out_r, 16);
    const float g_odd = __shfl_down_sync(0xffffffffu, out_g, 16);
    const float b_odd = __shfl_down_sync(0xffffffffu, out_b, 16);
#endif
    const uint32_t packed_nc = (min(last_contrib, kContributorMask)) | (uint32_t(__half_as_ushort(exit_T)) << kContributorBits);
    const uint32_t nc_odd = __shfl_down_sync(0xffffffffu, packed_nc, 16);
#ifdef LITE_RASTER_PX2_AUTOGRAD
    const uint32_t last_odd = __shfl_down_sync(0xffffffffu, last_contrib, 16);
#endif

    if ((ly & 1) == 0 && inside) {
        const uint32_t px2_h = uint32_t(px2_rows(a.H));
        const uint32_t plane_px2 = px2_h * uint32_t(a.W);
        const uint32_t px2_idx = uint32_t(px_y >> 1) * uint32_t(a.W) + uint32_t(px_x);
#ifndef LITE_RASTER_PX2_AUTOGRAD
        const uint32_t cam_base = uint32_t(cam * 3) * plane_px2;
#endif
        const bool has_odd = (px_y + 1 < a.H);

#ifndef LITE_RASTER_PX2_AUTOGRAD
        a.out_px2[cam_base + 0 * plane_px2 + px2_idx] = __floats2half2_rn(out_r, has_odd ? r_odd : 0.f);
        a.out_px2[cam_base + 1 * plane_px2 + px2_idx] = __floats2half2_rn(out_g, has_odd ? g_odd : 0.f);
        a.out_px2[cam_base + 2 * plane_px2 + px2_idx] = __floats2half2_rn(out_b, has_odd ? b_odd : 0.f);
#endif

        uint2* nc_pairs = reinterpret_cast<uint2*>(a.n_contrib + uint32_t(cam) * 2u * plane_px2);
        nc_pairs[px2_idx] = make_uint2(packed_nc, has_odd ? nc_odd : 0u);
#ifdef LITE_RASTER_PX2_AUTOGRAD
        auto* last_pairs = reinterpret_cast<uint2*>(a.last_full) + uint32_t(cam) * plane_px2;
        last_pairs[px2_idx] = make_uint2(last_contrib, has_odd ? last_odd : 0u);
#endif
    }

#ifdef LITE_RASTER_PX2_AUTOGRAD
    uint32_t m = inside ? last_contrib : 0u;
#else
    uint32_t m = inside ? min(last_contrib, kContributorMask) : 0u;
#endif
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) m = max(m, __shfl_down_sync(0xffffffffu, m, d));
    if (tid == 0) s_max_contrib = 0u;
    __syncthreads();
    if ((tid & 31) == 0) atomicMax(&s_max_contrib, m);
    __syncthreads();
    const uint32_t max_c = s_max_contrib;
    if (tid == 0) a.max_contrib[tile_id] = max_c;

    if (tid < 32) {
        const uint32_t depth = (range.y > range.x) ? (range.y - range.x) : 0u;
        const uint32_t num_b = (depth + bucket_mask) >> bucket_shift;
        const uint32_t live_b = (max_c + bucket_mask) >> bucket_shift;
        for (uint32_t b = tid; b < num_b; b += 32u) {
            if (first_bucket + b < (uint32_t)a.max_buckets) {
                a.bucket_to_tile[first_bucket + b] = (b < live_b) ? tile_id : kDeadBucket;
            }
        }
    }
}

template <bool HasBg, bool Compact = false, bool Resident = false, bool TrackHit = true>
__global__ __launch_bounds__(128)
void rgb_px2_forward_kernel(Px2ForwardArgs a, bool enable_splits) {
    const BucketPlan plan = *a.plan;
    if constexpr (!Resident) {
        render_px2_tile<HasBg, Compact, TrackHit>(a, plan, enable_splits, blockIdx.x);
    } else {
        const uint32_t splits = plan.total_split_parts;
        const uint32_t workers = a.split_workers;
        if (blockIdx.x >= workers) {
            render_px2_tile<HasBg, Compact, TrackHit>(a, plan, true, splits + blockIdx.x - workers);
            return;
        }
        if (blockIdx.x >= splits) return;
        __shared__ uint32_t assignment;
        // The queue gives predecessors tickets before a split can wait on them.
        while (true) {
            if (threadIdx.x == 0) assignment = atomicAdd(a.split_work_counter, 1u);
            __syncthreads();
            const uint32_t part = assignment;
            if (part >= splits) return;
            render_px2_tile<HasBg, Compact, TrackHit>(a, plan, true, part);
            __syncthreads();
        }
    }
}

// Fast 1-block 256-thread tail bucket reorder + fused work_counter zero!
__global__ __launch_bounds__(256)
void reorder_tail_buckets_kernel(Px2ForwardArgs a, uint32_t* work_counter) {
    if (threadIdx.x == 0 && work_counter) *work_counter = 0u;
    const BucketPlan plan = *a.plan;
    const uint32_t base = plan.order_base;
    const uint32_t n = (plan.total_buckets > base) ? min(plan.total_buckets - base, (uint32_t)kTailReorderMax) : 0u;
    if (n == 0u) return;

    const uint32_t shift = plan.bucket_shift;
    const uint32_t blen = 1u << shift;
    const uint32_t half_len = blen >> 1;

    __shared__ uint32_t counts[3];
    __shared__ uint32_t offsets[3];
    if (threadIdx.x < 3) counts[threadIdx.x] = 0u;
    __syncthreads();

    uint32_t c0 = 0u, c1 = 0u, c2 = 0u;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        const uint32_t b = base + i;
        const uint32_t tid_b = a.bucket_to_tile[b];
        int cls = 2;
        if (tid_b != kDeadBucket) {
            const uint32_t fb = a.tile_bucket_off[tid_b];
            const uint32_t b_begin = (b - fb) << shift;
            const uint32_t mc = a.max_contrib[tid_b];
            const uint32_t len = (mc > b_begin) ? min(blen, mc - b_begin) : 0u;
            cls = (len >= blen) ? 0 : ((len >= half_len) ? 1 : 2);
        }
        c0 += (cls == 0); c1 += (cls == 1); c2 += (cls == 2);
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        c0 += __shfl_down_sync(0xffffffffu, c0, d);
        c1 += __shfl_down_sync(0xffffffffu, c1, d);
        c2 += __shfl_down_sync(0xffffffffu, c2, d);
    }
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(&counts[0], c0);
        atomicAdd(&counts[1], c1);
        atomicAdd(&counts[2], c2);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        offsets[0] = 0u;
        offsets[1] = counts[0];
        offsets[2] = counts[0] + counts[1];
    }
    __syncthreads();

    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        const uint32_t b = base + i;
        const uint32_t tid_b = a.bucket_to_tile[b];
        int cls = 2;
        if (tid_b != kDeadBucket) {
            const uint32_t fb = a.tile_bucket_off[tid_b];
            const uint32_t b_begin = (b - fb) << shift;
            const uint32_t mc = a.max_contrib[tid_b];
            const uint32_t len = (mc > b_begin) ? min(blen, mc - b_begin) : 0u;
            cls = (len >= blen) ? 0 : ((len >= half_len) ? 1 : 2);
        }
        const uint32_t pos = atomicAdd(&offsets[cls], 1u);
        a.bucket_order[pos] = b;
    }
}

__device__ __forceinline__ uint32_t tile_for_bucket(const uint32_t* offsets,
                                                     uint32_t first, uint32_t last, uint32_t bucket) {
    while (first < last) {
        const uint32_t mid = first + (last - first) / 2;
        if (offsets[mid + 1] <= bucket) first = mid + 1;
        else last = mid;
    }
    return first;
}

// Buckets before the last one in a tile are full by construction. Scatter
// only the partial tile ends into shared memory, then partition the tail.
constexpr int kPredictedOrderThreads = 1024;
__global__ __launch_bounds__(kPredictedOrderThreads)
void predict_tail_bucket_order(Px2ForwardArgs a, uint32_t* work_counter) {
    if (threadIdx.x == 0 && work_counter) *work_counter = 0;
    const BucketPlan plan = *a.plan;
    const uint32_t base = plan.order_base;
    const uint32_t count = plan.total_buckets > base ? min(plan.total_buckets - base, uint32_t(kTailReorderMax)) : 0u;
    if (count == 0u) return;
    constexpr uint32_t field = 1u << 14;
    constexpr int items = kTailReorderMax / kPredictedOrderThreads;
    using Scan = cub::BlockScan<uint32_t, kPredictedOrderThreads>;
    __shared__ typename Scan::TempStorage scratch;
    __shared__ uint32_t category[kTailReorderMax];
    __shared__ uint32_t first_tile, last_tile;

    const uint32_t length = 1u << plan.bucket_shift;
    const uint32_t max_tile = uint32_t(a.cameras * a.tw * a.th - 1);
    if (threadIdx.x == 0)
        first_tile = tile_for_bucket(a.tile_bucket_off, 0, max_tile, base);
    if (threadIdx.x == 32)
        last_tile = tile_for_bucket(a.tile_bucket_off, 0, max_tile, base + count - 1u);
    for (uint32_t i = threadIdx.x; i < count; i += kPredictedOrderThreads)
        category[i] = 1u;
    __syncthreads();

    for (uint32_t tile = first_tile + threadIdx.x; tile <= last_tile; tile += kPredictedOrderThreads) {
        const uint2 range = a.tile_ranges[tile];
        const uint32_t depth = range.y - range.x;
        const uint32_t remainder = depth & (length - 1u);
        if (remainder == 0u) continue;
        const uint32_t tail = a.tile_bucket_off[tile] + (depth >> plan.bucket_shift) - base;
        if (tail < count)
            category[tail] = remainder >= length / 2 ? field : 0u;
    }
    __syncthreads();

    uint32_t classes[items];
    uint32_t totals = 0u;
    const uint32_t first = threadIdx.x * items;
    #pragma unroll
    for (int k = 0; k < items; ++k) {
        classes[k] = first + k < count ? category[first + k] : 0u;
        totals += classes[k];
    }
    uint32_t prefix, sum;
    Scan(scratch).ExclusiveSum(totals, prefix, sum);
    const uint32_t full = prefix & (field - 1u);
    const uint32_t half = prefix >> 14;
    uint32_t next_full = full;
    uint32_t next_half = (sum & (field - 1u)) + half;
    uint32_t next_short = (sum & (field - 1u)) + (sum >> 14) + min(first, count) - full - half;
    #pragma unroll
    for (int k = 0; k < items; ++k) {
        if (first + k < count) {
            const uint32_t value = classes[k];
            const uint32_t output = value == 1u ? next_full++ : (value == field ? next_half++ : next_short++);
            a.bucket_order[output] = base + first + k;
        }
    }
}

}  // namespace
}  // namespace px2
}  // namespace lite_raster

extern "C" int px2_plan_only(const lite_raster::px2::Px2ForwardArgs* args,
                             const int* d_pair_count, int max_pairs,
                             bool enable_splits, cudaStream_t stream) {
    using namespace lite_raster::px2;
    const int num_tiles = args->cameras * args->tw * args->th;
    if (num_tiles <= 0) return cudaSuccess;
    plan_buckets_and_splits_kernel<<<1, 1024, 0, stream>>>(*args, d_pair_count, max_pairs, enable_splits);
    return cudaGetLastError();
}

extern "C" int px2_plan_parallel(const lite_raster::px2::Px2ForwardArgs* args,
                                 const int* d_pair_count, int max_pairs, bool enable_splits,
                                 uint64_t* scratch, cudaStream_t stream, bool scratch_already_cleared) {
    using namespace lite_raster::px2;
    const int blocks = parallel_plan_blocks(args->cameras * args->tw * args->th);
    if (blocks < kMinParallelPlanBlocks)
        return px2_plan_only(args, d_pair_count, max_pairs, enable_splits, stream);
    if (!scratch_already_cleared) {
        const auto error = cudaMemsetAsync(scratch, 0, sizeof(*scratch) * (blocks + 1), stream);
        if (error != cudaSuccess) return error;
    }
    plan_tile_chunks_kernel<<<blocks, kParallelPlanThreads, 0, stream>>>(
        *args, d_pair_count, max_pairs, enable_splits, scratch);
    return cudaGetLastError();
}

extern "C" int px2_forward_only(const lite_raster::px2::Px2ForwardArgs* args,
                                bool enable_splits, cudaStream_t stream) {
    using namespace lite_raster::px2;
    const int num_tiles = args->cameras * args->tw * args->th;
    if (num_tiles <= 0) return cudaSuccess;
    if (enable_splits && args->split_work_counter) {
        if (args->split_workers <= 0 || args->bg_color) return cudaErrorInvalidValue;
        const int grid = num_tiles + args->split_workers;
        if (args->compact_geometry)
            rgb_px2_forward_kernel<false, true, true><<<grid, 128, 0, stream>>>(*args, true);
        else
            rgb_px2_forward_kernel<false, false, true><<<grid, 128, 0, stream>>>(*args, true);
        return cudaGetLastError();
    }
    const int grid_x = num_tiles + (enable_splits ? min(args->max_split_parts, kSplitSlack) : 0);
#ifdef LITE_RASTER_PX2_AUTOGRAD
    if (!args->hit && !args->compact_geometry) {
        if (args->bg_color)
            rgb_px2_forward_kernel<true, false, false, false><<<grid_x,128,0,stream>>>(*args,enable_splits);
        else
            rgb_px2_forward_kernel<false, false, false, false><<<grid_x,128,0,stream>>>(*args,enable_splits);
        return cudaGetLastError();
    }
#endif
    if (args->compact_geometry) {
        if (args->bg_color)
            rgb_px2_forward_kernel<true, true><<<grid_x, 128, 0, stream>>>(*args, enable_splits);
        else
            rgb_px2_forward_kernel<false, true><<<grid_x, 128, 0, stream>>>(*args, enable_splits);
    } else if (args->bg_color) {
        rgb_px2_forward_kernel<true><<<grid_x, 128, 0, stream>>>(*args, enable_splits);
    } else {
        rgb_px2_forward_kernel<false><<<grid_x, 128, 0, stream>>>(*args, enable_splits);
    }
    return cudaGetLastError();
}

extern "C" int px2_forward_split_workers(int device, bool compact, int* workers) {
    using namespace lite_raster::px2;
    int sms = 0, residents = 0;
    auto result = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (result != cudaSuccess) return result;
    auto kernel = compact ? rgb_px2_forward_kernel<false, true, true>
                          : rgb_px2_forward_kernel<false, false, true>;
    result = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&residents, kernel, 128, 0);
    if (result == cudaSuccess) *workers = sms * residents;
    return result;
}

extern "C" int px2_refresh_tile_order(const lite_raster::px2::Px2ForwardArgs* args,
                                       bool cold, cudaStream_t stream) {
    using namespace lite_raster::px2;
    const int plane = args->tw * args->th;
#ifdef LITE_PARITY_HISTOGRAM_TILE_ORDER
    if (plane <= 2048)
        refresh_tile_order_histogram<256, 8><<<args->cameras, 256, 0, stream>>>(*args, cold);
    else if (plane <= 8192)
        refresh_tile_order_histogram<512, 16><<<args->cameras, 512, 0, stream>>>(*args, cold);
    else
        return cudaErrorInvalidValue;
#else
    if (plane <= 2048)
        refresh_tile_order<256, 8><<<args->cameras, 256, 0, stream>>>(*args, cold);
    else if (plane <= 8192)
        refresh_tile_order<512, 16><<<args->cameras, 512, 0, stream>>>(*args, cold);
    else
        return cudaErrorInvalidValue;
#endif
    return cudaGetLastError();
}

extern "C" int px2_warmup_tile_order() {
    using namespace lite_raster::px2;
#ifdef LITE_PARITY_HISTOGRAM_TILE_ORDER
    const auto small = refresh_tile_order_histogram<256, 8>;
    const auto large = refresh_tile_order_histogram<512, 16>;
#else
    const auto small = refresh_tile_order<256, 8>;
    const auto large = refresh_tile_order<512, 16>;
#endif
    cudaFuncAttributes attributes{};
    auto status = cudaFuncGetAttributes(&attributes, reinterpret_cast<const void*>(small));
    if (status != cudaSuccess) return status;
    return cudaFuncGetAttributes(&attributes, reinterpret_cast<const void*>(large));
}

extern "C" int px2_plan_and_forward_only(const lite_raster::px2::Px2ForwardArgs* args,
                                         const int* d_pair_count, int max_pairs,
                                         bool enable_splits, cudaStream_t stream) {
    int err = px2_plan_only(args, d_pair_count, max_pairs, enable_splits, stream);
    if (err != cudaSuccess) return err;
    return px2_forward_only(args, enable_splits, stream);
}

extern "C" int px2_reorder_and_clear_work(const lite_raster::px2::Px2ForwardArgs* args,
                                          uint32_t* work_counter, cudaStream_t stream) {
    if (args->predict_bucket_work)
        lite_raster::px2::predict_tail_bucket_order<<<1, lite_raster::px2::kPredictedOrderThreads, 0, stream>>>(*args, work_counter);
    else
        lite_raster::px2::reorder_tail_buckets_kernel<<<1, 256, 0, stream>>>(*args, work_counter);
    return cudaGetLastError();
}

extern "C" int px2_plan_and_forward(const lite_raster::px2::Px2ForwardArgs* args,
                                    const int* d_pair_count, int max_pairs,
                                    bool enable_splits, cudaStream_t stream) {
    int err = px2_plan_and_forward_only(args, d_pair_count, max_pairs, enable_splits, stream);
    if (err != cudaSuccess) return err;
    return px2_reorder_and_clear_work(args, nullptr, stream);
}

#ifdef LITE_RASTER_PX2_AUTOGRAD
namespace {
constexpr int threads = 512;
constexpr int per_lane = 16;
constexpr int tile_bits = 13;
constexpr int max_tiles = 1 << tile_bits;

__global__ void sort_tiles_by_depth(const uint2* range, int count, uint32_t* order) {
    using Sort = cub::BlockRadixSort<uint32_t, threads, per_lane>;
    __shared__ typename Sort::TempStorage shared;
    uint32_t keys[per_lane];
    // Start with striped input for one coalesced load, then explicitly map
    // into the blocked sort result. Low bits distinguish all tile IDs.
    #pragma unroll
    for (int i = 0; i < per_lane; ++i) {
        const int tile = threadIdx.x + i * threads;
        uint32_t depth = 0;
        if (tile < count) {
            const uint2 r = range[tile];
            depth = min(r.y - r.x + 1u, (1u << (32 - tile_bits)) - 1u);
        }
        keys[i] = (depth << tile_bits) | uint32_t(tile);
    }
    Sort(shared).SortDescendingBlockedToStriped(keys, tile_bits, 32);
    #pragma unroll
    for (int i = 0; i < per_lane; ++i) {
        const int rank = threadIdx.x + i * threads;
        if (rank < count) order[rank] = keys[i] & (max_tiles - 1);
    }
    if (threadIdx.x == 0) order[count] = 0;
}
}  // namespace

extern "C" int px2_sort_training_tiles(const uint2* ranges, uint32_t* order, int count, cudaStream_t stream) {
    if (count <= 0 || count > max_tiles) return cudaErrorInvalidValue;
    sort_tiles_by_depth<<<1, threads, 0, stream>>>(ranges, count, order);
    return cudaGetLastError();
}
#endif
