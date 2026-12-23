// One-thread tests and compaction of cached AABBs for consecutive clusters.
#include "cluster_bounds.cu"
#include <cub/warp/warp_reduce.cuh>

namespace {
constexpr int CullThreads=256;

// Cached bounds contain exactly two endpoints and one common scale per
// cluster. Test one cluster per thread without a redundant block reduction.
__global__ void cull_cached(const float3* points,const float3* scales,const float* view,const float* k,
        int blocks,int w,int h,int cameras,float eps,bool* visible,int* counts) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    bool keep=false;
    if (i<blocks) {
        const float3 lo=points[2*i],hi=points[2*i+1];
        const float3 c=make_float3(.5f*(lo.x+hi.x),.5f*(lo.y+hi.y),.5f*(lo.z+hi.z));
        const float3 e=make_float3(.5f*(hi.x-lo.x),.5f*(hi.y-lo.y),.5f*(hi.z-lo.z));
        const float scale=scales[2*i].x;
        for (int camera=0;camera<cameras;++camera) {
            if (in_frustum(c,e,scale,view+16*camera,k+9*camera,w,h,eps)) {
                keep=true;
                break;
            }
        }
        visible[i]=keep;
    }
    const int count=__syncthreads_count(keep);
    if (threadIdx.x==0) counts[blockIdx.x]=count;
}

__global__ void count_prefix(int* counts,int groups,const bool* mask,int blocks,int n,int* count) {
    using Scan=cub::BlockScan<int,256>;
    __shared__ typename Scan::TempStorage temporary;
    int base=0;
    for (int start=0;start<groups;start+=blockDim.x) {
        const int i=start+threadIdx.x;
        const int x=i<groups?counts[i]:0;
        int offset,total;
        Scan(temporary).ExclusiveSum(x,offset,total);
        if (i<groups) counts[i]=base+offset;
        base+=total;
        __syncthreads();
    }
    if (threadIdx.x==0) *count=base*Threads-(mask[blocks-1]?blocks*Threads-n:0);
}

__global__ void scatter_cached(const bool* mask,const int* counts,int blocks,int* selected) {
    using Scan=cub::BlockScan<int,CullThreads>;
    __shared__ typename Scan::TempStorage temporary;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int keep=i<blocks&&mask[i];
    int offset;
    Scan(temporary).ExclusiveSum(keep,offset);
    if (keep) selected[counts[blockIdx.x]+offset]=i;
}

#if CACHE_CLUSTER_WIDTH == 32
__global__ void refresh_warps(const float3* means,const float3* log_scales,int n,const int* dirty,
                              int blocks,float3* points,float3* scales) {
    using Reduce=cub::WarpReduce<Bounds>;
    __shared__ typename Reduce::TempStorage scratch[4];
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5,i=blockIdx.x*4+warp;
    if (i>=blocks) return;
    const int block=dirty?dirty[i]:i;
    const int row=min(block*32+lane,n-1);
    const float3 pos=means[row],scale=log_scales[row];
    const Bounds b=Reduce(scratch[warp]).Reduce({pos,pos,fmaxf(scale.x,fmaxf(scale.y,scale.z))},Union{});
    if (!lane) {
        const float maximum=expf(b.scale);
        points[2*block]=b.lo;
        points[2*block+1]=b.hi;
        scales[2*block]=scales[2*block+1]=make_float3(maximum,maximum,maximum);
    }
}
#endif
}

extern "C" int cached_cull(const float3* points,const float3* scales,const float* view,const float* k,
        int blocks,int w,int h,int cameras,float eps,bool* visible,int* counts,cudaStream_t stream) {
    cull_cached<<<(blocks+CullThreads-1)/CullThreads,CullThreads,0,stream>>>(points,scales,view,k,blocks,w,h,cameras,eps,visible,counts);
    return cudaGetLastError();
}
extern "C" int cached_select(const bool* mask,int blocks,int n,int* counts,int* selected,int* count,cudaStream_t stream) {
    const int groups=(blocks+CullThreads-1)/CullThreads;
    count_prefix<<<1,256,0,stream>>>(counts,groups,mask,blocks,n,count);
    auto error=cudaGetLastError();
    if (error!=cudaSuccess) return error;
    scatter_cached<<<groups,CullThreads,0,stream>>>(mask,counts,blocks,selected);
    return cudaGetLastError();
}
extern "C" int cached_refresh(const float3* means,const float3* scales,int n,const int* dirty,int blocks,
                              float3* points,float3* maximum,cudaStream_t stream) {
#if CACHE_CLUSTER_WIDTH == 32
    if (blocks) refresh_warps<<<(blocks+3)/4,128,0,stream>>>(means,scales,n,dirty,blocks,points,maximum);
    return cudaGetLastError();
#else
    return refresh_bounds(means,scales,n,dirty,blocks,points,maximum,stream);
#endif
}
