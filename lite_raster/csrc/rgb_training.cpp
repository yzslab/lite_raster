// Submit the RGB training kernels in forward and backward order.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <vector>
#include <array>
#include <memory>
#include <optional>
#include <tuple>
#include "bucket_api.cuh"
#include "projection_api.h"

using at::Tensor;
using Tensors=std::vector<Tensor>;
extern "C" int colors_pack_half2(void **,int,int,int,int,cudaStream_t,bool);
extern "C" int bucket_launch(const BucketArgs *,cudaStream_t,bool);
extern "C" int joint_loss(float **,int,int,int,float,float,bool,cudaStream_t);
extern "C" int colors_adam_ex(void **,const lite_raster::AdamGroup *,int,int,int,int,cudaStream_t,bool,bool);

namespace {
void check(int status) {
    TORCH_CHECK(status==cudaSuccess,cudaGetErrorString(static_cast<cudaError_t>(status)));
}
void *ptr(const Tensor &t) {
    return t.numel() ? t.data_ptr() : nullptr;
}
float *fptr(const Tensor &t) {
    return static_cast<float *>(ptr(t));
}
int *iptr(const Tensor &t) {
    return static_cast<int *>(ptr(t));
}

enum NativeInput { RowIds, Radii, Points, Conics, Opacities, Dirs, DC, Rest, BG, Intrinsics, TileOffsets, PairIds, Target };
enum NativeCache { Visible, Gate, Colors, Packed, Image, LastPixel, Transmittance, States, Tasks, Order,
                   Derivative0, Derivative1, Derivative2, Value0, Value1, Value2 };

BucketArgs raster_args(const Tensors &i,const Tensors &c) {
    BucketArgs result{};
    Args &a=result.raster;
    a.in[XY]=ptr(i[Points]); a.in[Conic]=ptr(i[Conics]);
    a.in[Opacity]=ptr(i[Opacities]); a.in[Color]=ptr(c[Colors]);
    a.in[Background]=ptr(i[BG]); a.in[K]=ptr(i[Intrinsics]);
    a.in[Offsets]=ptr(i[TileOffsets]); a.in[Ids]=ptr(i[PairIds]);
    a.out[RGB]=ptr(c[Image]);
    a.cache[Last]=ptr(c[LastPixel]); a.cache[Trans]=ptr(c[Transmittance]);
    a.width=i[Target].size(-1); a.height=i[Target].size(-2);
    a.count=i[PairIds].numel(); a.cameras=i[Target].dim()==4 ? i[Target].size(0) : 1;
    result.states=ptr(c[States]); result.tasks=iptr(c[Tasks]);
    result.packed=ptr(c[Packed]); result.order=iptr(c[Order]);
    return result;
}

Tensors forward(const Tensors &i,int degree,float weight,float lambda_l2,bool lpt) {
    const Tensor &xy=i[Points],&target=i[Target];
    c10::cuda::CUDAGuard guard(xy.device());
    auto stream=c10::cuda::getCurrentCUDAStream().stream();
    const int64_t rows=xy.numel()/2;
    const int cameras=target.dim()==4 ? target.size(0) : 1;
    const int n=i[RowIds].numel(),w=target.size(-1),h=target.size(-2),planes=3*cameras;
    const int64_t tw=(w+TileWidth-1)/TileWidth,th=(h+TileHeight-1)/TileHeight,tiles=tw*th*cameras,slots=i[PairIds].numel()/128;
    const int64_t task_slots = slots + tiles;
    TORCH_CHECK(i[TileOffsets].numel()==tiles, "Unexpected tile offsets for RGB bucket tile shape");
    TORCH_CHECK(task_slots*4 < INT32_MAX-511, "Bucket task table exceeds CUDA indexing limits");
    auto f=xy.options(),ints=f.dtype(at::kInt);
    std::vector<int64_t> pixel_shape={1,h,w};
    if (target.dim()==4) pixel_shape.insert(pixel_shape.begin(),cameras);
    Tensor visible=at::empty(i[Radii].sizes(),f.dtype(at::kBool)),gate=at::empty(i[Radii].sizes(),f.dtype(at::kByte));
    Tensor color=at::empty(i[Dirs].sizes(),f),packed=at::empty({rows,12},f);
    Tensor image=at::empty(target.sizes(),f),last=at::empty(pixel_shape,ints),trans=at::empty(pixel_shape,f);
    Tensor states=at::empty({slots,TileArea,4},f),tasks=at::empty({task_slots},ints);
    Tensor order=at::empty({lpt && tiles<=32768 && i[PairIds].numel()>=64LL*tiles ? tiles : 0},ints);
    Tensor d0=at::empty_like(image),d1=at::empty_like(image),d2=at::empty_like(image);
    Tensor tiles_loss=at::empty({planes,(h+15)/16,(w+15)/16,2},f);
    Tensor value0=at::empty({},f),value1=at::empty({},f),value2=at::empty({},f);
    void *colors_args[]={ptr(i[Dirs]),ptr(i[DC]),ptr(i[Rest]),ptr(visible),ptr(color),ptr(gate),
                         ptr(i[RowIds]),ptr(xy),ptr(i[Conics]),ptr(i[Opacities]),ptr(packed),ptr(i[Radii])};
    check(colors_pack_half2(colors_args,n,degree,1+i[Rest].size(1),cameras,stream,i[Rest].scalar_type()==at::kBFloat16));
    Tensors c={visible,gate,color,packed,image,last,trans,states,tasks,order,d0,d1,d2,value0,value1,value2};
    auto args=raster_args(i,c);
    check(bucket_launch(&args,stream,false));
    float *loss_args[]={fptr(image),fptr(target),fptr(d0),fptr(d1),fptr(d2),fptr(tiles_loss),
                        fptr(value0),fptr(value1),fptr(value2),nullptr};
    check(joint_loss(loss_args,h,w,planes,weight,lambda_l2,false,stream));
    return c;
}

Tensors backward(const Tensors &i,const Tensors &c,const Tensor &one,float weight,float lambda_l2,bool absgrad) {
    const Tensor &xy=i[Points],&target=i[Target];
    c10::cuda::CUDAGuard guard(xy.device());
    auto stream=c10::cuda::getCurrentCUDAStream().stream();
    auto f=xy.options();
    const int64_t rows=xy.numel()/2;
    const int h=target.size(-2),w=target.size(-1),planes=target.numel()/(int64_t(h)*w);
    Tensor upstream=at::empty_like(c[Image]);
    float *loss_args[]={fptr(c[Image]),fptr(target),fptr(c[Derivative0]),fptr(c[Derivative1]),fptr(c[Derivative2]),
                        fptr(one),nullptr,nullptr,fptr(upstream),nullptr};
    check(joint_loss(loss_args,h,w,planes,weight,lambda_l2,true,stream));
    Tensor storage=at::zeros({9*rows},f);
    Tensor dxy=storage.narrow(0,0,2*rows).view(xy.sizes());
    Tensor dconic=storage.narrow(0,2*rows,3*rows).view(i[Conics].sizes());
    Tensor dopacity=storage.narrow(0,5*rows,rows).view(i[Opacities].sizes());
    Tensor dcolor=storage.narrow(0,6*rows,3*rows).view(c[Colors].sizes());
    Tensor absolute=absgrad ? at::zeros_like(xy) : at::empty({0},f);
    Tensor counter=at::empty({},f.dtype(at::kInt));
    auto args=raster_args(i,c);
    args.raster.dout[RGB]=ptr(upstream);
    args.raster.din[XY]=ptr(dxy); args.raster.din[Conic]=ptr(dconic);
    args.raster.din[Opacity]=ptr(dopacity); args.raster.din[Color]=ptr(dcolor);
    args.raster.absgrad=ptr(absolute); args.counter=iptr(counter);
    check(bucket_launch(&args,stream,true));
    return {dxy,dconic,dopacity,dcolor,absolute};
}
struct ReplayCache {
    Tensors inputs, tensors;
    float weight, lambda_l2;
};

constexpr char ReplayCacheName[]="lite_raster.rgb_training.ReplayCache";

pybind11::tuple forward_cached(Tensors inputs,int degree,float weight,float lambda_l2,bool lpt) {
    auto tensors=forward(inputs,degree,weight,lambda_l2,lpt);
    auto cache=std::make_unique<ReplayCache>(ReplayCache{std::move(inputs),std::move(tensors),weight,lambda_l2});
    const auto& out=cache->tensors;
    pybind11::capsule handle(cache.get(),ReplayCacheName,[](PyObject* capsule) {
        delete static_cast<ReplayCache*>(PyCapsule_GetPointer(capsule,ReplayCacheName));
    });
    cache.release();
    return pybind11::make_tuple(handle,out[Visible],out[Gate],out[Image],out[Value0],out[Value1],out[Value2]);
}

Tensors backward_cached(const pybind11::capsule& handle,const Tensor& one,bool absgrad) {
    const auto* cache=static_cast<const ReplayCache*>(PyCapsule_GetPointer(handle.ptr(),ReplayCacheName));
    if (!cache) throw pybind11::error_already_set();
    return backward(cache->inputs,cache->tensors,one,cache->weight,cache->lambda_l2,absgrad);
}

using AdamBinding=std::tuple<Tensor,Tensor,Tensor,float,float,float,float,uint32_t>;

lite_raster::AdamGroup adam_group(const AdamBinding& binding,c10::Device device,int group) {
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

void adam(const Tensors &saved,const Tensors &color,const Tensors &grads,
          const std::array<AdamBinding,6>& bindings,
          int degree,int width,int height,float eps,float radius_clip,
          const DensityTensors *density=nullptr,const DensityRates *rates=nullptr) {
    const Tensor &ids=color[0],&dirs=color[1];
    if (!ids.numel()) return;
    const auto device=ids.device();
    const lite_raster::AdamGroup color_groups[]={adam_group(bindings[4],device,4),adam_group(bindings[5],device,5)};
    const int sh_capacity=1+std::get<0>(bindings[5]).size(1);
    const bool direction_grad=degree>0;
    Tensor direction=direction_grad ? at::empty_like(dirs) : Tensor();
    void *sh_buffers[]={ptr(ids),ptr(dirs),ptr(color[2]),ptr(color[3]),
                         direction_grad ? ptr(direction) : nullptr};
    auto sh=[&](cudaStream_t stream) {
        check(colors_adam_ex(sh_buffers,color_groups,ids.numel(),degree,sh_capacity,
                             saved[2].size(0),stream,direction_grad,true));
    };
    const std::array<AdamBinding,4> geometry{bindings[0],bindings[1],bindings[2],bindings[3]};
    submit_adam(saved,ids,grads,geometry,direction,width,height,eps,radius_clip,sh,density,rates);
}
}

PYBIND11_MODULE(_lite_raster_rgb_training, m) {
    m.def("forward",&forward);
    m.def("backward",&backward);
    m.def("forward_cached",&forward_cached);
    m.def("backward_cached",&backward_cached);
    m.def("adam",[](const Tensors &saved,const Tensors &color,const Tensors &grads,
                    const std::array<AdamBinding,6>& bindings,
                    int degree,int width,int height,float eps,float radius_clip) {
        adam(saved,color,grads,bindings,degree,width,height,eps,radius_clip);
    });
    m.def("geometry_adam",[](const Tensors &saved,const Tensor &ids,const Tensors &grads,
                             const std::array<AdamBinding,4>& bindings,const std::optional<Tensor> &direction,
                             int width,int height,float eps,float radius_clip,
                             const std::optional<DensityTensors> &density,const std::optional<DensityRates> &rates) {
        submit_adam(saved,ids,grads,bindings,direction.value_or(Tensor()),width,height,eps,radius_clip,
                    [](cudaStream_t) {},density ? &*density : nullptr,rates ? &*rates : nullptr);
    });
    m.def("adam_density",[](const Tensors &saved,const Tensors &color,const Tensors &grads,
                            const std::array<AdamBinding,6>& bindings,
                            int degree,int width,int height,float eps,float radius_clip,
                            const DensityTensors &density,const DensityRates &rates) {
        adam(saved,color,grads,bindings,degree,width,height,eps,radius_clip,&density,&rates);
    });
}
