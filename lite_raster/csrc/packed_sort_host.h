#pragma once

extern "C" int intersect_count_fit(const TilePairs *, int, const float2 *, const int *, const float *,
                                  const float *, int, int *, bool, cudaStream_t);
extern "C" int read_packed_meta(const int64_t *, int, const int *, int64_t *, cudaStream_t);
extern "C" int intersect_packed(const TilePairs *, int, const float2 *, const int *, const float *,
                                const float *, const int64_t *, int, int, cudaStream_t);
extern "C" int sort_packed(void *, size_t *, uint64_t *, uint64_t *, int, int, int, int *, cudaStream_t);
extern "C" int unpack_single_offsets(const uint64_t *, int *, int *, int, int, int, int, cudaStream_t);
extern "C" int unpack_packed(const uint64_t *, int64_t *, int *, int, int, int, int, int, cudaStream_t);

std::array<Tensor, 4> encode_packed(const ProjectionArgs &args, const Tensor &radii, const float *conics,
                                  const float *opacity, const std::array<int,2>& tile, cudaStream_t stream, Tensor counts, bool omit_keys = false, Tensor precomputed_ends = {}, int64_t precomputed_length = 0) {
    const int width = (args.w - 1) / tile[0] + 1, height = (args.h - 1) / tile[1] + 1;
    TORCH_CHECK(int64_t(width) * height * args.cameras <= INT_MAX, "Tile IDs exceed int32");
    const int tiles = width * height * args.cameras, n = args.n * args.cameras;
    int row_bits = 0, tile_bits = 0;
    for (unsigned v = args.n ? args.n - 1 : 0; v; v >>= 1) ++row_bits;
    for (unsigned v = tiles - 1; v; v >>= 1) ++tile_bits;
    const int depth_bits = std::min(29, 64 - row_bits - tile_bits);
    if (!n || args.sort_keys || depth_bits <= 0)
        return encode_native(args, radii, conics, opacity, tile, stream, counts, precomputed_ends, precomputed_length);
    const bool have_counts = counts.defined();
    if (!have_counts) counts = at::empty_like(radii);
    TilePairs pairs{opacity, counts.data_ptr<int>(), nullptr, nullptr, tile[0], tile[1], width, height, args.n, nullptr, args.compact_box_mult};
    const auto xy = static_cast<const float2 *>(args.out[1]);
    const auto z = static_cast<const float *>(args.out[2]);
    Tensor ends;
    int64_t length;
    if (precomputed_ends.defined() && depth_bits == 29) {
        ends=precomputed_ends;
        length=precomputed_length;
    } else if (precomputed_ends.defined()) {
        return encode_native(args,radii,conics,opacity,tile,stream,counts,precomputed_ends,precomputed_length);
    } else if (have_counts && depth_bits == 29) {
        // Counts fused into projection only contain points with finite z in [.01, 1e10].
        ends = counts.reshape({-1}).cumsum(0, at::kLong);
        length = ends.select(0, n-1).item<int64_t>();
    } else {
        auto overflow = at::zeros({1}, radii.options());
        auto meta = at::empty({2}, radii.options().dtype(at::kLong));
        check(intersect_count_fit(&pairs, n, xy, radii.data_ptr<int>(), z, conics, depth_bits,
                                  overflow.data_ptr<int>(), have_counts, stream));
        ends = counts.reshape({-1}).cumsum(0, at::kLong);
        check(read_packed_meta(ends.data_ptr<int64_t>(), n, overflow.data_ptr<int>(), meta.data_ptr<int64_t>(), stream));
        auto host = meta.cpu();
        length = host.data_ptr<int64_t>()[0];
        TORCH_CHECK(length >= 0 && length <= INT_MAX, "Tile intersections exceed int32");
        if (host.data_ptr<int64_t>()[1])
            return encode_native(args, radii, conics, opacity, tile, stream, counts, ends, length);
    }
    TORCH_CHECK(length >= 0 && length <= INT_MAX, "Tile intersections exceed int32");
    auto keys = at::empty({length}, radii.options().dtype(at::kLong));
    auto ids = at::empty({length}, radii.options());
    if (length) {
        pairs.keys = keys.data_ptr<int64_t>();
        check(intersect_packed(&pairs, n, xy, radii.data_ptr<int>(), z, conics, ends.data_ptr<int64_t>(),
                               row_bits, depth_bits, stream));
        auto alt = at::empty_like(keys);
        size_t bytes = 0;
        int selected = 0;
        auto sort = [&](void *scratch) {
            check(sort_packed(scratch, &bytes, reinterpret_cast<uint64_t *>(keys.data_ptr<int64_t>()),
                              reinterpret_cast<uint64_t *>(alt.data_ptr<int64_t>()), length, row_bits,
                              row_bits + depth_bits + tile_bits, &selected, stream));
        };
        sort(nullptr);
        auto scratch = at::empty({static_cast<int64_t>(bytes)}, radii.options().dtype(at::kByte));
        sort(scratch.data_ptr());
        if (selected) keys = alt;
        if (omit_keys && args.cameras == 1) {
            auto offsets = at::empty({1, height, width}, radii.options());
            check(unpack_single_offsets(reinterpret_cast<uint64_t *>(keys.data_ptr<int64_t>()),
                                        ids.data_ptr<int>(), offsets.data_ptr<int>(), length,
                                        row_bits, depth_bits, tiles, stream));
            return {counts, at::empty({0}, keys.options()), ids, offsets};
        }
        // Each key is read before being overwritten by that thread.
        check(unpack_packed(reinterpret_cast<uint64_t *>(keys.data_ptr<int64_t>()), keys.data_ptr<int64_t>(),
                            ids.data_ptr<int>(), length, row_bits, depth_bits, args.n, width * height, stream));
    }
    auto offsets = at::empty({args.cameras, height, width}, radii.options());
    check(encode_offsets(keys.data_ptr<int64_t>(), length, offsets.data_ptr<int>(), tiles, stream));
    return {counts, keys, ids, offsets};
}
