#pragma once

constexpr int PendingSortMaxTiles = 1 << 15;
constexpr int PendingSortWarpThreshold = 128;
constexpr int PendingSortWarpMaxRows = 524288;

struct PendingSortWorkspace {
    Tensor key_a, key_b, id_a, id_b;
    std::optional<c10::cuda::CUDAStream> owner;
    int rows = 0;

    int capacity() const { return key_a.defined() ? int(key_a.numel()) : 0; }

    void prepare(at::TensorOptions options, c10::cuda::CUDAStream stream, int row_capacity) {
        if (owner != stream) {
            key_a = key_b = id_a = id_b = Tensor();
            rows = 0;
            owner = stream;
        }
        reserve(65536, options);
        if (!rows) rows = std::min(row_capacity, 65536);
    }

    void reserve(int pairs, at::TensorOptions options) {
        if (pairs > capacity()) {
            const int64_t slack = std::max<int64_t>(65536, pairs / 4);
            const int64_t enlarged = std::min<int64_t>(INT_MAX, int64_t(pairs) + slack);
            const int64_t size = std::min<int64_t>(INT_MAX, ((enlarged + 65535) / 65536) * 65536);
            auto keys = at::empty({size}, options);
            auto alternate = at::empty_like(keys);
            key_a = std::move(keys);
            key_b = std::move(alternate);
            id_a = id_b = Tensor();
        }
        if (!id_a.defined()) id_a = at::empty_like(key_a);
        if (!id_b.defined()) id_b = at::empty_like(key_a);
    }

    void observe_rows(int n, int row_capacity) {
        if (n > rows) rows = std::min<int64_t>(row_capacity, int64_t(n) + std::max(4096, n / 4));
    }
};

class ProjectionCountReader {
public:
    PendingSortWorkspace sort;
    std::mutex mutex;

    template<class Submit>
    std::array<int64_t, 3> read(const Tensor& meta, c10::cuda::CUDAStream stream, const Submit& submit) {
        if (!staging.defined())
            staging = at::empty({3}, at::TensorOptions().dtype(at::kLong).device(at::kCPU).pinned_memory(true));
        check(cudaMemcpyAsync(staging.data_ptr<int64_t>(), meta.data_ptr<int64_t>(),
                              meta.nbytes(), cudaMemcpyDeviceToHost, stream.stream()));
        ready.record(stream);
        try {
            submit();
        } catch (...) {
            ready.synchronize();
            throw;
        }
        ready.synchronize();
        const auto* values = staging.data_ptr<int64_t>();
        return {values[0], values[1], meta.numel() == 3 ? values[2] : 0};
    }

private:
    Tensor staging;
    at::cuda::CUDAEvent ready{cudaEventDisableTiming};
};

uint32_t* pending_u32(const Tensor& tensor) {
    return reinterpret_cast<uint32_t*>(tensor.data_ptr<int>());
}

struct PendingTileGrid {
    int width, height, tile_bits, depth_bits;

    PendingTileGrid(int width, int height) : width(width), height(height), tile_bits(0) {
        for (unsigned bits = width * height - 1; bits; bits >>= 1) ++tile_bits;
        depth_bits = std::min(29, 32 - tile_bits);
    }
};

void emit_pending_sort(const ProjectionArgs& args, const Tensor& counts, const Tensor& opacity,
                       const std::array<int, 2>& tile, const PendingTileGrid& grid, const Tensor& starts,
                       const Tensor& prefix, const PendingSortWorkspace& work, int rows,
                       const Tensor& meta, int warp_threshold, cudaStream_t stream) {
    TilePairs pairs{opacity.data_ptr<float>(), counts.data_ptr<int>(), nullptr, nullptr,
                    tile[0], tile[1], grid.width, grid.height, args.n, nullptr, args.compact_box_mult};
    check(pending_emit_pairs(rows, &pairs, static_cast<const float2*>(args.out[1]),
                             static_cast<const float*>(args.out[2]), static_cast<const float*>(args.out[3]),
                             starts.data_ptr<int>(), prefix.data_ptr<int64_t>(), pending_u32(work.key_a),
                             pending_u32(work.id_a), grid.depth_bits, meta.defined() ? meta.data_ptr<int64_t>() : nullptr,
                             work.capacity(), warp_threshold, stream));
}

std::array<Tensor, 4> encode_pending_sort(
    const ProjectionArgs& args, const Tensor& counts, const Tensor& opacity,
    const std::array<int, 2>& tile, const PendingTileGrid& grid, int length, const Tensor& starts,
    const Tensor& prefix, PendingSortWorkspace& work, bool emitted, int warp_threshold, cudaStream_t stream) {
    const auto options = counts.options();
    auto offsets = at::empty({1, grid.height, grid.width}, options);
    auto empty = at::empty({0}, options.dtype(at::kLong));
    const int tiles = grid.width * grid.height;
    if (!length) {
        check(encode_offsets(nullptr, 0, offsets.data_ptr<int>(), tiles, stream));
        return {counts, empty, at::empty({0}, options), offsets};
    }
    work.reserve(length, options);
    if (!emitted)
        emit_pending_sort(args, counts, opacity, tile, grid, starts, prefix, work, args.n, {}, warp_threshold, stream);
    int selected = 0;
    with_scratch(counts, [&](void* scratch, size_t* bytes) {
        return pending_sort_pairs(scratch, bytes, pending_u32(work.key_a), pending_u32(work.key_b),
                                  pending_u32(work.id_a), pending_u32(work.id_b), length,
                                  grid.tile_bits + grid.depth_bits, &selected, stream);
    });
    auto& selected_ids = selected ? work.id_b : work.id_a;
    check(pending_finish_pairs(pending_u32(selected ? work.key_b : work.key_a), pending_u32(selected_ids),
                                static_cast<const float*>(args.out[2]), length, offsets.data_ptr<int>(),
                                tiles, grid.depth_bits, stream));
    // Keep the raster's selected storage out of the workspace while callers hold it.
    auto ids = selected_ids.narrow(0, 0, length);
    selected_ids = Tensor();
    return {counts, empty, ids, offsets};
}
