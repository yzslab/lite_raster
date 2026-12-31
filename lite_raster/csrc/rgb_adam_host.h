#pragma once

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <array>
#include <optional>
#include <tuple>
#include <vector>
#include "projection_api.h"

extern "C" int sh32_step(void**, void*, void*, const lite_raster::AdamGroup*,
                         int, int, int, int, int, bool, cudaStream_t);

namespace lite_raster::rgb_adam {
using at::Tensor;
using Tensors = std::vector<Tensor>;

inline void check(int status) {
    TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(static_cast<cudaError_t>(status)));
}
inline void* ptr(const Tensor& tensor) { return tensor.numel() ? tensor.data_ptr() : nullptr; }
inline float* fptr(const Tensor& tensor) { return static_cast<float*>(ptr(tensor)); }
inline int* iptr(const Tensor& tensor) { return static_cast<int*>(ptr(tensor)); }

using AdamBinding=std::tuple<Tensor,Tensor,Tensor,float,float,float,float,uint32_t>;

inline lite_raster::AdamGroup adam_group(const AdamBinding& binding,c10::Device device,int group) {
    const auto& [param,first,second,lr,beta1,beta2,eps,seed]=binding;
    const bool bf16=param.scalar_type()==at::kBFloat16;
    TORCH_CHECK(param.device()==device && first.device()==device && second.device()==device
                && first.is_contiguous() && second.is_contiguous() && (bf16 || param.scalar_type()==at::kFloat),
                "Expected contiguous RGB Adam moments on the projection device");
    int format=-1;
    if (first.sizes()==param.sizes() && second.sizes()==param.sizes() && first.scalar_type()==second.scalar_type()) {
        if (first.scalar_type()==at::kFloat) format=0;
        else if (first.scalar_type()==at::kBFloat16) format=1;
    } else if (group==5 && param.dim()==3 && second.sizes()==at::IntArrayRef({param.size(0),1,1})
               && second.scalar_type()==at::kFloat && first.scalar_type()==at::kBFloat16) {
        if (first.sizes()==param.sizes()) format=2;
        else if (first.sizes()==at::IntArrayRef({param.size(0),0,param.size(2)})) format=3;
    }
    TORCH_CHECK(format>=0 && (group==5 || !bf16) && (group!=4 || format==0),
                "Unsupported RGB Adam moment layout for group ",group);
    return {fptr(param),fptr(first),fptr(second),lr,beta1,beta2,eps,format,bf16,seed};
}

using DensityTensors = std::array<std::optional<Tensor>,8>;
using DensityRates = std::array<float,7>;

template<class SubmitSH>
void submit_adam(const Tensors &saved,const Tensor &ids,const Tensors &grads,
                 const std::array<AdamBinding,4>& bindings, const Tensor &direction,
                 int width,int height,float eps,float radius_clip,SubmitSH sh,
                 const DensityTensors *density,const DensityRates *rates) {
    const int n=ids.numel(), cameras=saved[2].size(0);
    if (!n) return;
    c10::cuda::CUDAGuard guard(ids.device());
    auto stream=c10::cuda::getCurrentCUDAStream().stream();
    lite_raster::ProjectionStep step{};
    const auto device=ids.device();
    for (int k=0;k<4;++k) step.groups[k]=adam_group(bindings[k],device,k);
    const bool direction_grad=direction.defined();
    lite_raster::ProjectionArgs args{};
    args.mean=fptr(saved[0]); args.scale=fptr(saved[1]);
    args.view=fptr(saved[2]); args.K=fptr(saved[3]); args.center=fptr(saved[4]);
    args.out[0]=ptr(saved[5]); args.out[3]=ptr(saved[6]);
    args.up[1]=fptr(grads[0]); args.up[3]=fptr(grads[1]);
    args.up[4]=direction_grad ? fptr(direction) : nullptr;
    args.n=n; args.w=width; args.h=height; args.eps=eps; args.clip=radius_clip; args.cameras=cameras;
    step.ids=ids.data_ptr<int64_t>();
    for (int k=0;k<4;++k) step.raw[k]=saved[7+k].data_ptr<float>();
    step.d_opacity=fptr(grads[2]);
    step.geometry_grad=true; step.recompute=true; step.selective=true;
    lite_raster::DensityProjectionStep density_step{};
    Tensor view_totals;
    if (density) {
        static_cast<lite_raster::ProjectionStep&>(density_step)=step;
        const int64_t rows=std::get<0>(bindings[0]).size(0);
        const int64_t compact=int64_t(n)*cameras;
        auto data=[&](int i,at::ScalarType dtype,int64_t count) -> void* {
            const auto &input=(*density)[i];
            if (!input) return nullptr;
            TORCH_CHECK(input->device()==device && input->is_contiguous() &&
                        input->scalar_type()==dtype && input->numel()==count,
                        "Unexpected direct PX2 density buffer ",i);
            return ptr(*input);
        };
        density_step.visible_counts=static_cast<int *>(data(0,at::kInt,compact));
        density_step.absolute=static_cast<float2 *>(data(1,at::kFloat,2*compact));
        density_step.gradient_sum=static_cast<float *>(data(2,at::kFloat,rows));
        density_step.absolute_sum=static_cast<float *>(data(3,at::kFloat,rows));
        density_step.observations=static_cast<float *>(data(4,at::kFloat,rows));
        density_step.seen=static_cast<bool *>(data(5,at::kBool,rows));
        density_step.ema_scales=static_cast<float *>(data(6,at::kFloat,3*rows));
        density_step.ema_opacity=static_cast<float *>(data(7,at::kFloat,rows));
        const auto &[scale,entropy,lr_scale,lr_opacity,inv_root,density_eps,weight]=*rates;
        TORCH_CHECK(!density_step.gradient_sum || (density_step.absolute_sum && density_step.observations &&
                    density_step.seen && density_step.absolute && density_step.visible_counts),
                    "Missing direct PX2 gradient statistics buffers");
        TORCH_CHECK((scale==0.f && entropy==0.f) || density_step.visible_counts,
                    "Missing direct PX2 visibility counts for the density penalty");
        TORCH_CHECK(!density_step.ema_scales || density_step.ema_opacity, "Missing opacity EMA buffer");
        if (entropy!=0.f) {
            view_totals=at::sum((*density)[0]->view({cameras,n}).gt(0),at::IntArrayRef{1},false,at::kInt);
            density_step.view_totals=iptr(view_totals);
        }
        density_step.scale_regularization=scale; density_step.opacity_entropy=entropy;
        density_step.raw_lr_scale=lr_scale; density_step.raw_lr_opacity=lr_opacity;
        density_step.inverse_bias_root=inv_root; density_step.epsilon=density_eps; density_step.ema_weight=weight;
    }
    auto geometry=[&] {
        check(density ? projection_adam_density(&args,&density_step,stream)
                      : projection_adam(&args,0,stream,true,&step));
    };
    if (direction_grad) {
        sh(stream);
        geometry();
    } else {
        geometry();
        sh(stream);
    }
}

using SHSettings = std::tuple<float,float,float,float,uint32_t>;

inline void packed_adam(const Tensors &saved,const std::array<Tensor,4> &color,const Tensors &grads,
                 const std::array<AdamBinding,5> &bindings,const std::array<Tensor,2> &storage,
                 const SHSettings &settings,int degree,int capacity,int width,int height,float eps,float radius_clip,
                 const std::optional<DensityTensors> &density,const std::optional<DensityRates> &rates) {
    const auto &[ids,dirs,gate,color_grad]=color;
    const int64_t n=ids.numel();
    if (!n) return;
    const int64_t rows=std::get<0>(bindings[4]).size(0);
    const int64_t blocks=(rows+31)/32;
    const auto device=ids.device();
    const auto &[values,moments]=storage;
    TORCH_CHECK(degree>=0 && degree<=4 && capacity>0 && capacity<=24 && degree*(degree+2)<=capacity,
                "Invalid packed SH degree or capacity");
    const int value_stride=((capacity*100+127)/128)*128;
    const int moment_stride=((capacity*33+31)/32)*32;
    TORCH_CHECK(values.device()==device && values.scalar_type()==at::kByte && values.is_contiguous() &&
                values.sizes()==at::IntArrayRef({blocks,value_stride}) &&
                moments.device()==device && moments.scalar_type()==at::kInt && moments.is_contiguous() &&
                moments.sizes()==at::IntArrayRef({blocks,moment_stride}),"Invalid packed SH records");
    const int cameras=saved[2].size(0);
    const auto valid=[&](const Tensor &tensor,at::ScalarType dtype,int64_t count) {
        return tensor.device()==device && tensor.scalar_type()==dtype && tensor.is_contiguous() && tensor.numel()==count;
    };
    TORCH_CHECK(ids.is_cuda() && ids.is_contiguous() && ids.scalar_type()==at::kLong &&
                valid(dirs,at::kFloat,n*cameras*3) && valid(color_grad,at::kFloat,n*cameras*3) &&
                valid(gate,at::kByte,n*cameras),"Invalid packed SH color inputs");
    TORCH_CHECK(density.has_value()==rates.has_value(),"Expected density tensors and rates together");
    const auto &[lr,beta1,beta2,epsilon,seed]=settings;
    const lite_raster::AdamGroup groups[]{adam_group(bindings[4],device,4),
                                         {nullptr,nullptr,nullptr,lr,beta1,beta2,epsilon,0,false,seed}};
    Tensor direction=degree ? at::empty_like(dirs) : Tensor();
    void *sh_buffers[]={ptr(ids),ptr(dirs),ptr(gate),ptr(color_grad),direction.defined() ? ptr(direction) : nullptr};
    auto sh=[&](cudaStream_t stream) {
        check(sh32_step(sh_buffers,ptr(values),ptr(moments),groups,n,rows,degree,capacity,cameras,true,stream));
    };
    const std::array<AdamBinding,4> geometry{bindings[0],bindings[1],bindings[2],bindings[3]};
    submit_adam(saved,ids,grads,geometry,direction,width,height,eps,radius_clip,sh,
                density ? &*density : nullptr,rates ? &*rates : nullptr);
}

} // namespace lite_raster::rgb_adam
