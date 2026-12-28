"""Fused weighted depth and normal pixel reductions with ordinary autograd."""

from numbers import Real

import torch

from .backend import check_launch, gpu_cc, library, pointer


class _Pixels(torch.autograd.Function):
    @staticmethod
    def forward(ctx, prediction, target, pixel_weight, gradient_weight, mask, depth_scale,
                scale, gain, applicable, normal, normalize):
        derivative = torch.empty_like(prediction)
        output = torch.zeros((), dtype=torch.float64, device=prediction.device)
        with torch.cuda.device(prediction.device):
            native = library("handhold_geometry_loss", gpu_cc(prediction.device))
            check_launch(native.handhold_pixel_loss(
                pointer(prediction), pointer(target), pointer(pixel_weight), pointer(gradient_weight),
                pointer(mask), pointer(depth_scale), pointer(derivative), pointer(output),
                prediction.numel() // (3 if normal else 1), scale, gain, applicable, normal, normalize,
                torch.cuda.current_stream().cuda_stream,
            ))
        ctx.save_for_backward(derivative)
        return output.float()

    @staticmethod
    def backward(ctx, upstream):
        derivative, = ctx.saved_tensors
        return (upstream * derivative,) + (None,) * 10


def weighted_pixels(prediction, target, pixel_weight, gradient_weight=1., mask=1., *,
                    scale=1., applicable=0., normal=False, normalize=False):
    if (prediction.dtype != torch.float32 or not prediction.is_cuda
            or target.dtype != prediction.dtype or target.device != prediction.device or target.requires_grad):
        return None
    pixels = target.numel() // (3 if normal else 1)
    if pixels == 0 or prediction.numel() != target.numel():
        return None
    weights = []
    gain = 1.
    for weight in (pixel_weight, gradient_weight, mask):
        if weight is None:
            weights.append(None)
        elif isinstance(weight, Real):
            gain *= float(weight)
            weights.append(None)
        elif (weight.device == prediction.device and weight.numel() == pixels and not weight.requires_grad):
            weights.append(weight.to(dtype=prediction.dtype).contiguous())
        else:
            return None
    depth_scale = None
    if isinstance(scale, torch.Tensor):
        if scale.numel() != 1 or scale.requires_grad:
            return None
        if scale.is_cuda:
            if scale.device != prediction.device:
                return None
            depth_scale, scale = scale.to(dtype=prediction.dtype), 1.
        else:
            scale = scale.item()
    return _Pixels.apply(prediction.contiguous(), target.contiguous(), *weights, depth_scale, float(scale),
                         gain, applicable, normal, normalize)
