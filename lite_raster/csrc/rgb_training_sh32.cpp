// Build the packed submission separately so opting out preserves the dense extension cache.
#include "rgb_training.cpp"

extern "C" int sh32_step(void **,void *,void *,const lite_raster::AdamGroup *,
                          int,int,int,int,int,bool,cudaStream_t);

namespace {
using SHSettings = std::tuple<float,float,float,float,uint32_t>;

void packed_adam(const Tensors &saved,const std::array<Tensor,4> &color,const Tensors &grads,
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
}

PYBIND11_MODULE(_lite_raster_rgb_training_sh32,m) {
    m.def("adam",&packed_adam);
}
