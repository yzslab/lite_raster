// Host scheduling for dense projection and tile binning on the current PyTorch stream.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <array>
#include <climits>
#include "projection_api.h"

namespace {
using at::Tensor;
using OptionalTensor = std::optional<Tensor>;
using namespace lite_raster;

void check(int status) {
    TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(static_cast<cudaError_t>(status)));
}

template<bool Reproducible = false>
std::array<Tensor, Reproducible ? 6 : 4> encode_native(const ProjectionArgs& args, const Tensor& radii, const float* conics,
                             const float* opacity, const std::array<int,2>& tile, cudaStream_t stream,
                             Tensor counts = {}, Tensor ends = {}, int64_t length = 0) {
    int width = (args.w - 1) / tile[0] + 1, height = (args.h - 1) / tile[1] + 1;
    TORCH_CHECK(int64_t(width) * height * args.cameras <= INT_MAX, "Tile IDs exceed int32");
    const bool have_counts = counts.defined();
    if (!have_counts) counts = at::empty_like(radii);
    TilePairs pairs{opacity, counts.data_ptr<int>(), nullptr, nullptr, tile[0], tile[1], width, height, args.n, args.sort_keys, args.compact_box_mult};
    auto intersect = [&](const int64_t* end_ptr) {
        check(intersect_tiles(&pairs, args.cameras * args.n, static_cast<const float2*>(args.out[1]), radii.data_ptr<int>(),
                              static_cast<const float*>(args.out[2]), conics, end_ptr, stream));
    };

    if (args.n && !ends.defined()) {
        if (!have_counts) intersect(nullptr);
        ends = counts.reshape({-1}).cumsum(0, at::kLong);
        // Exact-sized lists need a single host read of the last prefix sum.
        length = ends.select(0, ends.numel() - 1).item<int64_t>();
        TORCH_CHECK(length >= 0 && length <= INT_MAX, "Tile intersections exceed int32");
    }
    auto keys = at::empty({length}, radii.options().dtype(at::kLong));
    auto ids = at::empty({length}, radii.options());
    Tensor slots;
    if (length) {
        pairs.keys = keys.data_ptr<int64_t>();
        pairs.ids = ids.data_ptr<int>();
        Tensor emitted_rows;
        if constexpr (Reproducible) {
            emitted_rows = ids;
            ids = at::empty_like(ids);
            check(emit_intersection_slots(&pairs, args.cameras * args.n, static_cast<const float2*>(args.out[1]),
                                          radii.data_ptr<int>(), static_cast<const float*>(args.out[2]), conics,
                                          ends.data_ptr<int64_t>(), ids.data_ptr<int>(), stream));
            pairs.ids = ids.data_ptr<int>();
        } else {
            intersect(ends.data_ptr<int64_t>());
        }
        auto alt_keys = at::empty_like(keys);
        auto alt_ids = at::empty_like(ids);
        int bits = 32, selected = 0;
        for (unsigned v = args.cameras * width * height - 1; v; v >>= 1) ++bits;
        size_t bytes = 0;
        auto sort = [&](void* scratch) {
            check(sort_pairs(scratch, &bytes, pairs.keys, alt_keys.data_ptr<int64_t>(),
                             pairs.ids, alt_ids.data_ptr<int>(), length, bits, &selected, stream));
        };
        sort(nullptr);
        auto scratch = at::empty({static_cast<int64_t>(bytes)}, radii.options().dtype(at::kByte));
        sort(scratch.data_ptr());
        if (selected)
            keys = alt_keys;
        if constexpr (Reproducible) {
            slots = selected ? alt_ids : ids;
            ids = selected ? ids : alt_ids;
            check(restore_intersections(ids.data_ptr<int>(), slots.data_ptr<int>(), emitted_rows.data_ptr<int>(),
                                        length, stream));
        } else if (selected) {
            ids = alt_ids;
        }
    }
    auto offsets = at::empty({args.cameras, height, width}, radii.options());
    check(encode_offsets(keys.data_ptr<int64_t>(), length, offsets.data_ptr<int>(), args.cameras * width * height, stream));
    if constexpr (Reproducible)
        return {counts, keys, ids, offsets, slots.defined() ? slots : ids,
                ends.defined() ? ends : at::empty({0}, keys.options())};
    else
        return {counts, keys, ids, offsets};
}

#include "two_stage_sort_host.h"
#include "packed_sort_host.h"

std::array<Tensor, 4> encode(const ProjectionArgs &args, const Tensor &radii, const float *conics,
                             const float *opacity, const std::array<int,2>& tile, cudaStream_t stream, int sort_impl, Tensor counts = {},
                             bool omit_keys = false) {
    if (sort_impl == 3)
        sort_impl = args.cameras > 1 && int64_t(args.n)*args.cameras >= 2000000 ? 2 : 1;
    if (sort_impl == 2 || sort_impl == 4)
        return encode_two_stage(args, radii, conics, opacity, tile, stream, counts, omit_keys, {}, 0, 0, sort_impl == 4);
    TORCH_CHECK(sort_impl == 0 || sort_impl == 1, "Unknown intersection sort implementation");
    auto result = sort_impl == 1 ? encode_packed(args, radii, conics, opacity, tile, stream, counts)
                                 : encode_native(args, radii, conics, opacity, tile, stream, counts);
    // These encoders use pair keys to compute offsets. Release the storage once consumed.
    if (omit_keys && result[1].numel()) result[1] = at::empty({0}, result[1].options());
    return result;
}

std::array<Tensor, 4> binning(const Tensor &radii, const Tensor &xy, const Tensor &depths,
                             const OptionalTensor &conics, const OptionalTensor &opacity,
                             const OptionalTensor &sort_keys, int w, int h, const std::array<int,2>& tile, int sort_impl) {
    c10::cuda::CUDAGuard guard(radii.device());
    ProjectionArgs args{};
    args.w = w; args.h = h; args.n = radii.size(1); args.cameras = radii.size(0);
    args.out[1] = xy.data_ptr(); args.out[2] = depths.data_ptr();
    args.sort_keys = sort_keys ? reinterpret_cast<uint32_t*>(sort_keys->data_ptr<int>()) : nullptr;
    return encode(args, radii, conics ? conics->data_ptr<float>() : nullptr,
                  opacity ? opacity->data_ptr<float>() : nullptr, tile, c10::cuda::getCurrentCUDAStream(), sort_impl);
}

// Inputs are validated and outputs allocated by the projection autograd nodes.
template<bool Precise, bool Reproducible = false>
std::array<Tensor, Reproducible ? 6 : 4> project_encode(const std::array<Tensor, 6>& inputs, const std::array<OptionalTensor, 10>& out,
                                    const OptionalTensor& alpha, const OptionalTensor& adam_opacity,
                                    const OptionalTensor& sort_direction, const OptionalTensor& sort_keys,
                                    int w, int h, float eps, float clip, int mode, const std::array<int,2>& tile, int sort_impl,
                                    const std::optional<std::array<Tensor,4>> &raw, const OptionalTensor &ids,
                                    const OptionalTensor &lengths, bool recompute, bool fuse_count, bool omit_keys, float compact_box_mult) {
    c10::cuda::CUDAGuard guard(inputs[0].device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    if constexpr (Reproducible)
        TORCH_CHECK(sort_impl == 0 && !adam_opacity && !omit_keys, "Reproducible projection requires regular pairs encoding");
    TORCH_CHECK(inputs[0].size(0) <= INT_MAX && w > 0 && h > 0 && tile[0] > 0 && tile[1] > 0, "Invalid projection dimensions");
    ProjectionArgs args{};
    args.mean = inputs[0].data_ptr<float>();
    args.scale = inputs[1].data_ptr<float>();
    args.quat = inputs[2].data_ptr<float>();
    args.view = inputs[3].data_ptr<float>();
    args.K = inputs[4].data_ptr<float>();
    args.center = inputs[5].data_ptr<float>();
    for (size_t i = 0; i < out.size(); ++i)
        if (out[i]) args.out[i] = out[i]->data_ptr();
    args.n = inputs[0].size(0);
    args.cameras = inputs[3].size(0);
    args.w = w;
    args.h = h;
    args.eps = eps;
    args.clip = clip;
    args.compact_box_mult = compact_box_mult;
    if (sort_keys) {
        args.sort_direction = sort_direction.value().data_ptr<float>();
        args.sort_keys = reinterpret_cast<uint32_t*>(sort_keys->data_ptr<int>());
    }

    Tensor counts;
    if constexpr (Precise) if (adam_opacity && fuse_count) {
        counts = at::empty_like(*out[0]);
        args.tile_counts = counts.data_ptr<int>();
        args.tile_width_px = tile[0];
        args.tile_height_px = tile[1];
    }
    if (adam_opacity) {
        ProjectionStep step{};
        step.alpha = alpha.value().data_ptr<float>();
        step.opacity = adam_opacity->data_ptr<float>();
        if (raw) {
            step.ids = ids.value().data_ptr<int64_t>();
            step.length = lengths.value().data_ptr<float>();
            for (int i=0;i<4;++i) step.raw[i] = (*raw)[i].data_ptr<float>();
            step.recompute = recompute;
        }
        check(projection_adam(&args, mode, stream, false, &step));
    } else {
        check(projection(&args, mode, stream, false));
    }

    if constexpr (Precise) {
        Tensor effective = adam_opacity ? *adam_opacity : alpha.value().reshape_as(*out[0]);
        if (!adam_opacity && out[7]) effective = effective * (*out[7]);
        const auto conics = static_cast<const float*>(args.out[3]);
        if constexpr (Reproducible)
            return encode_native<true>(args, *out[0], conics, effective.data_ptr<float>(), tile, stream);
        else
            return encode(args, *out[0], conics, effective.data_ptr<float>(), tile, stream, sort_impl, counts, omit_keys);
    } else {
        return encode(args, *out[0], nullptr, nullptr, tile, stream, sort_impl, {}, omit_keys);
    }
}

std::vector<Tensor> project_pending(const std::array<Tensor,4>& raw,const Tensor& view,const Tensor& K,
                                    const Tensor& center,const Tensor& clusters,const Tensor& row_count,
                                    int cluster,int w,int h,float eps,float clip,const std::array<int,2>& tile, bool onesweep, float compact_box_mult, bool compensate, bool save_compensation, bool interleave) {
    c10::cuda::CUDAGuard guard(raw[0].device());
    cudaStream_t stream=c10::cuda::getCurrentCUDAStream();
    const int64_t capacity=raw[0].size(0), cameras=view.size(0), dense=capacity*cameras;
    TORCH_CHECK(capacity>0 && cameras>0 && dense<=INT_MAX && cluster>0 && w>0 && h>0 && tile[0]>0 && tile[1]>0,
                "Invalid clustered projection dimensions");
    auto f=raw[0].options(), ints=f.dtype(at::kInt);
    auto ids=at::empty({capacity},f.dtype(at::kLong));
    auto scales=at::empty({capacity,3},f);
    auto radii=at::empty({cameras,capacity},ints), xy=at::empty({cameras,capacity,2},f);
    auto z=at::empty({cameras,capacity},f), opacity=at::empty_like(z);
    auto conic=at::empty({cameras,capacity,3},f), dirs=at::empty_like(conic);
    auto counts=at::empty_like(radii);
    Tensor compensation = compensate ? at::empty_like(z) : Tensor();

    ProjectionArgs args{};
    args.mean=args.scale=scales.data_ptr<float>();
    args.view=view.data_ptr<float>(); args.K=K.data_ptr<float>(); args.center=center.data_ptr<float>();
    args.out[0]=radii.data_ptr(); args.out[1]=xy.data_ptr(); args.out[2]=z.data_ptr();
    args.out[3]=conic.data_ptr(); args.out[4]=dirs.data_ptr();
    if (compensate) args.out[7]=compensation.data_ptr<float>();
    args.n=capacity; args.w=w; args.h=h; args.eps=eps; args.clip=clip; args.cameras=cameras;
    args.compact_box_mult=compact_box_mult;
    args.tile_counts=counts.data_ptr<int>(); args.tile_width_px=tile[0]; args.tile_height_px=tile[1];
    ProjectionStep step{};
    for (int k=0;k<4;++k) step.raw[k]=raw[k].data_ptr<float>();
    step.recompute=true; step.opacity=opacity.data_ptr<float>();
    const auto project = interleave && cameras>1 ? projection_pending_interleaved : projection_pending;
    check(project(&args,&step,clusters.data_ptr<int>(),row_count.data_ptr<int>(),
                  cluster,ids.data_ptr<int64_t>(),stream));

    // Reuse the ordinary auto-sort threshold. For larger capacity, get the
    // two-stage metadata up front, then select the sorter using the real count.
    const bool scan_two_stage=onesweep || (cameras>1 && dense>=2000000);
    Tensor prefix,ends;
    const int64_t* totals;
    if (scan_two_stage) {
        const int blocks=(dense-1)/256+1;
        auto blocks_totals=at::empty({blocks+1,2},f.dtype(at::kLong));
        prefix=at::empty_like(blocks_totals);
        TilePairs pairs{nullptr,counts.data_ptr<int>(),nullptr,nullptr,tile[0],tile[1],0,0,0,nullptr};
        check(two_stage_count(&pairs,dense,nullptr,nullptr,nullptr,blocks_totals.data_ptr(),true,stream));
        with_scratch(radii,[&](void* scratch,size_t* bytes) {
            return two_stage_scan_blocks(scratch,bytes,blocks_totals.data_ptr(),prefix.data_ptr(),blocks+1,stream);
        });
        totals=prefix.data_ptr<int64_t>()+2*blocks;
    } else {
        ends=counts.reshape({-1}).cumsum(0,at::kLong);
        totals=ends.data_ptr<int64_t>()+dense-1;
    }
    auto meta=at::empty({scan_two_stage?3:2},f.dtype(at::kLong));
    check(projection_pending_counts(row_count.data_ptr<int>(),totals,
                                   meta.data_ptr<int64_t>(),scan_two_stage,stream));
    auto host=meta.cpu();
    const int64_t n=host.data_ptr<int64_t>()[0], length=host.data_ptr<int64_t>()[1];
    TORCH_CHECK(n>=0 && n<=capacity && length>=0 && length<=INT_MAX,"Invalid clustered projection counts");
    args.n=n;
    const int64_t rows=cameras*n;
    ids=ids.narrow(0,0,n); scales=scales.narrow(0,0,n);
    auto compact=[&](const Tensor& tensor) {
        if (cameras==1) return tensor.narrow(1,0,n);
        auto flat=tensor.reshape({-1});
        if (tensor.dim()==2) return flat.narrow(0,0,rows).view({cameras,n});
        const int64_t width=tensor.size(2);
        return flat.narrow(0,0,rows*width).view({cameras,n,width});
    };
    radii=compact(radii); xy=compact(xy); z=compact(z); conic=compact(conic);
    dirs=compact(dirs); opacity=compact(opacity); counts=compact(counts);
    std::array<Tensor,4> isects;
    if (onesweep || (scan_two_stage && rows>=2000000)) {
        isects=encode_two_stage(args,radii,conic.data_ptr<float>(),opacity.data_ptr<float>(),tile,stream,
                                counts,true,prefix,length,host.data_ptr<int64_t>()[2],onesweep);
    } else {
        ends=scan_two_stage ? counts.reshape({-1}).cumsum(0,at::kLong) : ends.narrow(0,0,rows);
        isects=encode_packed(args,radii,conic.data_ptr<float>(),opacity.data_ptr<float>(),tile,stream,
                             counts,true,ends,length);
    }
    return {ids,scales,radii,xy,z,conic,dirs,opacity,isects[0],isects[1],isects[2],isects[3],
            compensate && save_compensation ? compact(compensation) : Tensor()};
}
} // namespace

PYBIND11_MODULE(_lite_raster_project_encode, m) {
    m.def("project_pending", &project_pending, pybind11::call_guard<pybind11::gil_scoped_release>(),
          pybind11::arg("raw"), pybind11::arg("view"), pybind11::arg("K"), pybind11::arg("center"),
          pybind11::arg("clusters"), pybind11::arg("row_count"), pybind11::arg("cluster"),
          pybind11::arg("w"), pybind11::arg("h"), pybind11::arg("eps"), pybind11::arg("clip"),
          pybind11::arg("tile"), pybind11::arg("onesweep") = false, pybind11::arg("compact_box_mult") = 1.f,
          pybind11::arg("compensate") = false, pybind11::arg("save_compensation") = true, pybind11::arg("interleave") = false);
    m.def("binning", &binning, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("precise", &project_encode<true>, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("precise_reproducible", &project_encode<true, true>, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("bbox", &project_encode<false>, pybind11::call_guard<pybind11::gil_scoped_release>());
}
