// LiteGS's uncorrected Adam update for row-major Gaussian parameters.
// rows maps compact gradient rows onto persistent model and moment rows.
#include "adam.cuh"
#include <cstdint>
#include <cub/block/block_reduce.cuh>

namespace {
__global__ void update(float* param, const float* grad, float* first, float* second,
                       const int64_t* rows, int64_t count, int64_t total_rows, int width,
                       bool dense_grad, float lr, float beta1, float beta2, float eps) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int64_t compact_row = i / width;
    const int64_t row = rows ? rows[compact_row] : compact_row;
    if (row < 0 || row >= total_rows) return;
    const int64_t dst = row * width + i % width;
    const float g = grad[dense_grad ? dst : i];
    lite_raster::adam_update({param, first, second, lr, beta1, beta2, eps}, dst, g);
}
}

extern "C" int cluster_adam(float* param, const float* grad, float* first, float* second,
                            const int64_t* rows, int64_t count, int64_t total_rows, int width,
                            bool dense_grad, float lr, float beta1, float beta2, float eps,
                            cudaStream_t stream) {
    update<<<(count + 255) / 256, 256, 0, stream>>>(param, grad, first, second, rows, count, total_rows,
                                                     width, dense_grad, lr, beta1, beta2, eps);
    return cudaGetLastError();
}

namespace {
template<int Format, bool BF16>
__global__ void update_extended(lite_raster::AdamGroup group,const float *grad,const int64_t *rows,
                               int64_t selected,int64_t total,int width,bool dense,int normalization_width) {
    if constexpr (Format<2) {
        const int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
        if (i>=selected*width) return;
        const int64_t row=rows?rows[i/width]:i/width;
        if (row<0 || row>=total) return;
        const int64_t dst=row*width+i%width;
        lite_raster::adam_update_format<Format,BF16>(group,dst,grad[dense?dst:i]);
    } else {
        const int64_t row=rows?rows[blockIdx.x]:blockIdx.x;
        if (row<0 || row>=total) return;
        const int64_t begin=(dense?row:blockIdx.x)*width;
        using Reduce=cub::BlockReduce<float,128>;
        __shared__ typename Reduce::TempStorage temporary;
        __shared__ float rate;
        float sum=0.f;
        for (int c=threadIdx.x;c<width;c+=blockDim.x) sum+=grad[begin+c]*grad[begin+c];
        sum=Reduce(temporary).Sum(sum);
        if (!threadIdx.x) {
            const float v=group.beta2*group.second[row]+(1.f-group.beta2)*sum/normalization_width;
            group.second[row]=v;
            rate=__fdiv_rn(group.lr,__fsqrt_rn(v)+group.eps);
        }
        __syncthreads();
        for (int c=threadIdx.x;c<width;c+=blockDim.x)
            lite_raster::adam_update_format<Format,BF16>(group,row*width+c,grad[begin+c],rate);
    }
}

template<bool BF16> int launch_extended(lite_raster::AdamGroup group,const float *grad,const int64_t *rows,
                                      int64_t selected,int64_t total,int width,bool dense,int normalization_width,cudaStream_t stream) {
    const int64_t elements=selected*width;
    switch (group.moment_format) {
        case 0: update_extended<0,BF16><<<(elements+255)/256,256,0,stream>>>(group,grad,rows,selected,total,width,dense,normalization_width); break;
        case 1: update_extended<1,BF16><<<(elements+255)/256,256,0,stream>>>(group,grad,rows,selected,total,width,dense,normalization_width); break;
        case 2: update_extended<2,BF16><<<selected,128,0,stream>>>(group,grad,rows,selected,total,width,dense,normalization_width); break;
        case 3: update_extended<3,BF16><<<selected,128,0,stream>>>(group,grad,rows,selected,total,width,dense,normalization_width); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
}

extern "C" int cluster_adam_ex(const lite_raster::AdamGroup *group,const float *grad,const int64_t *rows,
                              int64_t selected,int64_t total,int width,bool dense,int normalization_width,cudaStream_t stream) {
    if (group->parameter_bf16) return launch_extended<true>(*group,grad,rows,selected,total,width,dense,normalization_width,stream);
    return launch_extended<false>(*group,grad,rows,selected,total,width,dense,normalization_width,stream);
}
