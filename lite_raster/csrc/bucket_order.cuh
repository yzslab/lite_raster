#pragma once

__device__ __forceinline__ int tile_bucket(const int* offsets,int tile,int count,int tiles) {
#ifdef LITE_RASTER_FIXED_PAIRS
    const int length=offsets[tile+1]-offsets[tile];
#else
    const int length=(tile+1==tiles?count:offsets[tile+1])-offsets[tile];
#endif
    if (length<=2) return length?30:31;
    const int msb=31-__clz(length),half=(length>>(msb-1))&1;
    return 30-min(30,2*msb+half-2);
}
__global__ void order_tiles(const int* offsets,int* order,int count,int tiles) {
    __shared__ int histogram[32][32],starts[32];
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    const int steps=(tiles+1023)/1024,begin=warp*32*steps;
    histogram[warp][lane]=0;
    __syncthreads();
    for (int step=0;step<steps;++step) {
        int tile=begin+32*step+lane;
        if (tile<tiles) atomicAdd(&histogram[warp][tile_bucket(offsets,tile,count,tiles)],1);
    }
    __syncthreads();
    if (!warp) {
        int total=0;
        #pragma unroll
        for (int w=0;w<32;++w) {
            int value=histogram[w][lane];
            histogram[w][lane]=total;
            total+=value;
        }
        int scan=total;
        for (int d=1;d<32;d*=2) {
            int other=__shfl_up_sync(All,scan,d);
            if (lane>=d) scan+=other;
        }
        starts[lane]=scan-total;
    }
    __syncthreads();
    const unsigned lower=(1u<<lane)-1;
    for (int step=0;step<steps;++step) {
        const int tile=begin+32*step+lane;
        const int bucket=tile<tiles?tile_bucket(offsets,tile,count,tiles):31;
        const unsigned peers=__match_any_sync(All,bucket)&__ballot_sync(All,tile<tiles);
        const int prefix=histogram[warp][bucket];
        __syncwarp();
        if (tile<tiles && !(peers&lower)) histogram[warp][bucket]=prefix+__popc(peers);
        __syncwarp();
        if (tile<tiles) order[starts[bucket]+prefix+__popc(peers&lower)]=tile;
    }
}
