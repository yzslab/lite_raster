#pragma once
// Host orchestration, injected in place of the original project_encode.cpp::encode.
extern "C" int two_stage_count(const TilePairs*, int, const float2*, const int*, const float*, void*, bool, cudaStream_t);
extern "C" int two_stage_scan_blocks(void*, size_t*, const void*, void*, int, cudaStream_t);
extern "C" int two_stage_compact(int, const int*, const float*, const uint32_t*, const void*, uint32_t*, int*, cudaStream_t);
extern "C" int two_stage_depth_sort(void*, size_t*, uint32_t*, uint32_t*, int*, int*, int, int*, cudaStream_t);
extern "C" int two_stage_scan_rows(void*, size_t*, const int*, const int*, int*, int, cudaStream_t);
extern "C" int two_stage_emit(const TilePairs*, int, const float2*, const int*, const float*, const int*, const int*, void*, int*, bool, cudaStream_t);
extern "C" int two_stage_tile_sort(void*, size_t*, void*, void*, int*, int*, int, int, int*, bool, cudaStream_t);
extern "C" int two_stage_tile_onesweep(void*, size_t*, void*, void*, int*, int*, int, int, int*, bool, cudaStream_t);
extern "C" int two_stage_offsets(const void*, int, int*, int, bool, cudaStream_t);
extern "C" int two_stage_restore(const void*, const int*, const float*, const uint32_t*, int, int64_t*, bool, cudaStream_t);

template<class Launch>
void with_scratch(const Tensor& reference, Launch launch) {
    size_t bytes = 0;
    check(launch(nullptr,&bytes));
    if (bytes == 0) return;
    auto scratch = at::empty({static_cast<int64_t>(bytes)},reference.options().dtype(at::kByte));
    check(launch(scratch.data_ptr(),&bytes));
}

std::array<Tensor, 4> encode_two_stage(const ProjectionArgs& args, const Tensor& radii, const float* conics,
                             const float* opacity, const std::array<int,2>& tile, cudaStream_t stream, Tensor counts, bool omit_keys=false,Tensor precomputed_prefix={},int64_t precomputed_length=0,int64_t precomputed_visible=0, bool onesweep=false) {
    const int width=(args.w-1)/tile[0]+1, height=(args.h-1)/tile[1]+1;
    TORCH_CHECK(int64_t(width)*height*args.cameras <= INT_MAX, "Tile IDs exceed int32");
    TORCH_CHECK(int64_t(args.n)*args.cameras <= INT_MAX, "Projected row IDs exceed int32");
    const int tiles=width*height*args.cameras, n=args.n*args.cameras;
    const bool narrow=tiles<=65536;
    int bits=0;
    for (unsigned t=tiles-1;t;t>>=1) ++bits;
    const bool have_counts = counts.defined();
    if (!have_counts) counts=at::empty_like(radii);
    const auto offsets=at::empty({args.cameras,height,width},radii.options());
    auto keys=at::empty({0},radii.options().dtype(at::kLong));
    auto ids=at::empty({0},radii.options());
    const float2* xy=static_cast<const float2*>(args.out[1]);
    const float* depths=static_cast<const float*>(args.out[2]);
    TilePairs pairs{opacity,counts.data_ptr<int>(),nullptr,nullptr,tile[0],tile[1],width,height,args.n,args.sort_keys,args.compact_box_mult};
    if (!n) {
        check(two_stage_offsets(nullptr,0,offsets.data_ptr<int>(),tiles,narrow,stream));
        return {counts,keys,ids,offsets};
    }

    const int blocks=(n-1)/256+1;
    Tensor totals,prefix;
    int64_t length64=precomputed_length,visible64=precomputed_visible;
    if(precomputed_prefix.defined()) {
        prefix=precomputed_prefix;
    } else {
        totals=at::empty({blocks+1,2},radii.options().dtype(at::kLong));
        prefix=at::empty_like(totals);
        check(two_stage_count(&pairs,n,xy,radii.data_ptr<int>(),conics,totals.data_ptr(),have_counts,stream));
        with_scratch(radii,[&](void* scratch,size_t* bytes) {
            return two_stage_scan_blocks(scratch,bytes,totals.data_ptr(),prefix.data_ptr(),blocks+1,stream);
        });
        const auto host=prefix.select(0,blocks).cpu();
        length64=host.data_ptr<int64_t>()[0];visible64=host.data_ptr<int64_t>()[1];
    }
    TORCH_CHECK(length64>=0 && length64<=INT_MAX && visible64>=0 && visible64<=n,"Tile list overflow");
    const int length=length64, visible=visible64;
    if (!length) {
        check(two_stage_offsets(nullptr,0,offsets.data_ptr<int>(),tiles,narrow,stream));
        return {counts,keys,ids,offsets};
    }

    auto d0=at::empty({visible},radii.options()), d1=at::empty_like(d0);
    auto r0=at::empty_like(d0), r1=at::empty_like(d0);
    check(two_stage_compact(n,counts.data_ptr<int>(),depths,args.sort_keys,prefix.data_ptr(),
                            reinterpret_cast<uint32_t*>(d0.data_ptr<int>()),r0.data_ptr<int>(),stream));
    int selected=0;
    with_scratch(radii,[&](void* scratch,size_t* bytes) {
        return two_stage_depth_sort(scratch,bytes,reinterpret_cast<uint32_t*>(d0.data_ptr<int>()),
                                    reinterpret_cast<uint32_t*>(d1.data_ptr<int>()),r0.data_ptr<int>(),r1.data_ptr<int>(),
                                    visible,&selected,stream);
    });
    auto rows=selected?r1:r0;
    d0=Tensor(); d1=Tensor(); r0=Tensor(); r1=Tensor(); prefix=Tensor(); totals=Tensor();
    auto starts=at::empty_like(rows);
    with_scratch(radii,[&](void* scratch,size_t* bytes) {
        return two_stage_scan_rows(scratch,bytes,counts.data_ptr<int>(),rows.data_ptr<int>(),starts.data_ptr<int>(),visible,stream);
    });
    auto t0=at::empty({length},radii.options().dtype(narrow?at::kShort:at::kInt));
    auto t1=onesweep?Tensor():at::empty_like(t0);
    auto i0=at::empty({length},radii.options()), i1=onesweep?Tensor():at::empty_like(i0);
    check(two_stage_emit(&pairs,visible,xy,radii.data_ptr<int>(),conics,rows.data_ptr<int>(),starts.data_ptr<int>(),
                         t0.data_ptr(),i0.data_ptr<int>(),narrow,stream));
    if (onesweep) {
        // Emit and sort both use this stream, so the scan buffers can be
        // recycled once emit is enqueued and before allocating sort scratch.
        rows = Tensor();
        starts = Tensor();
        t1 = at::empty_like(t0);
        i1 = at::empty_like(i0);
    }
    selected=0;
    with_scratch(radii,[&](void* scratch,size_t* bytes) {
        const auto sort = onesweep ? two_stage_tile_onesweep : two_stage_tile_sort;
        return sort(scratch,bytes,t0.data_ptr(),t1.data_ptr(),i0.data_ptr<int>(),i1.data_ptr<int>(),
                                   length,bits,&selected,narrow,stream);
    });
    const auto sorted_tiles=selected?t1:t0;
    ids=selected?i1:i0;
    if (onesweep) {
        t0 = Tensor(); t1 = Tensor();
        i0 = Tensor(); i1 = Tensor();
    }
    check(two_stage_offsets(sorted_tiles.data_ptr(),length,offsets.data_ptr<int>(),tiles,narrow,stream));
    if (!omit_keys) {
        keys=at::empty({length},radii.options().dtype(at::kLong));
        check(two_stage_restore(sorted_tiles.data_ptr(),ids.data_ptr<int>(),depths,args.sort_keys,length,
                                keys.data_ptr<int64_t>(),narrow,stream));
    }
    return {counts,keys,ids,offsets};
}
