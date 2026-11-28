"""FP32 pinhole depth-to-normal conversion with a depth gradient."""

import torch
from torch.autograd.function import once_differentiable

from .backend import check_launch, gpu_cc, library, pointer


def _launch(depth, intrinsics, gradient, output):
    height, width = depth.shape
    with torch.cuda.device(depth.device):
        kernel = library("depth_normal", gpu_cc(depth.device)).launch_depth_normal
        stream = torch.cuda.current_stream().cuda_stream
        check_launch(kernel(pointer(depth), pointer(intrinsics), pointer(gradient), width, height, pointer(output), stream))


class _DepthNormal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, depth, intrinsics):
        normals = depth.new_empty((*depth.shape, 3))
        if depth.numel():
            _launch(depth, intrinsics, None, normals)
        ctx.save_for_backward(depth, intrinsics)
        return normals

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        depth, intrinsics = ctx.saved_tensors
        output = torch.empty_like(depth)
        if depth.numel():
            _launch(depth, intrinsics, gradient.contiguous(), output)
        return output, None


def depth_to_normal(depth, intrinsics):
    """Map [H,W] camera Z to [H,W,3] camera-space normals with a zero border.

    Both arguments are FP32 CUDA tensors. Intrinsics is a fixed 3×3 pinhole
    matrix with zero skew. Rays use integer pixel coordinates. Only depth
    supports first-order gradients.
    """
    if depth.ndim != 2 or depth.dtype != torch.float32 or not depth.is_cuda:
        raise ValueError("Expected a [H,W] FP32 CUDA depth tensor")
    if depth.numel() > 2**31 - 1:
        raise ValueError("Depth map exceeds the CUDA index range")
    if (intrinsics.shape != (3, 3) or intrinsics.device != depth.device
            or intrinsics.dtype != depth.dtype or intrinsics.requires_grad):
        raise ValueError("Expected fixed [3,3] FP32 intrinsics on the depth device")
    return _DepthNormal.apply(depth.contiguous(), intrinsics.contiguous())
