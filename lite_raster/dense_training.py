"""Raw-parameter projection and coefficient adjoints for GradAcc RGB."""

import ctypes as ct

import torch

from ._chained import _extension, sort_option
from .backend import P, ProjectionArgs, check_launch, gpu_cc, library, pointer
from .sh_color import _SHColor


SH_CAPACITIES = (4, 9, 16, 25)


def project_dense(raw, camera, spec, tile, isect_sort, compact_box_mult, *, exact=False):
    return _extension(gpu_cc(raw[0].device)).project_dense(
        raw, camera, *spec, tile, sort_option(isect_sort), compact_box_mult, exact)


def _destination(parameter):
    gradient = parameter.grad
    if (gradient is None or gradient.requires_grad or gradient.layout != torch.strided
            or gradient.dtype != torch.float32 or gradient.device != parameter.device
            or gradient.shape != parameter.shape or not gradient.is_contiguous() or gradient.is_inference()):
        return None
    return gradient


def projection_adjoint(raw, camera, radii, conic, spec, grad_xy, grad_conic, grad_opacity, *, activated=None):
    means, scales, rotations, logits = raw
    inputs = means, scales, rotations, *camera
    buffers = radii, None, None, conic, None, None, None, None, None, None
    upstream = None, grad_xy.contiguous(), None, grad_conic.contiguous(), None, None, None, None, None, None
    destinations = tuple(_destination(t) for t in raw) if activated is not None else (None,) * len(raw)
    gradients = [dest if dest is not None else torch.empty_like(t) for t, dest in zip(raw, destinations)]
    w, h, eps, clip = spec
    args = ProjectionArgs((P * 6)(*map(pointer, inputs)), (P * 10)(*map(pointer, buffers)),
                          (P * 10)(*map(pointer, upstream)), (P * 4)(*map(pointer, (*gradients[:3], None))),
                          (P * 4)(), len(means), w, h, eps, clip, 1)
    with torch.cuda.device(means.device):
        lib = library("fused_projection", gpu_cc(means.device))
        stream = torch.cuda.current_stream().cuda_stream
        if activated is None:
            payload = logits, grad_opacity.contiguous(), None, gradients[3]
            check_launch(lib.dense_projection_vjp(ct.byref(args), *map(pointer, payload), stream))
        else:
            payload = *activated, grad_opacity.contiguous(), gradients[3]
            add = sum(1 << i for i, dest in enumerate(destinations) if dest is not None)
            check_launch(lib.dense_projection_exact_vjp(ct.byref(args), *map(pointer, payload), add, stream))
    updated = [dest for dest in destinations if dest is not None]
    if updated:
        torch.autograd.graph.increment_version(updated)
    return [grad if dest is None else None for grad, dest in zip(gradients, destinations)]


def sh_adjoint(ctx, grad_rgb, parameter):
    """Add the high-order SH VJP directly to the optimizer's live GradAcc buffer."""
    target = _destination(parameter)
    if target is None:
        _, dc, rest, *_ = _SHColor.backward(ctx, grad_rgb)
        return dc, rest
    dirs, gate = ctx.saved_tensors
    dc = dirs.new_empty(ctx.dc_shape)
    payload = dirs, dc, target, grad_rgb.contiguous(), gate
    with torch.cuda.device(dirs.device):
        launch = library("dense_sh", gpu_cc(dirs.device)).add_sh_rest
        check_launch(launch((P * len(payload))(*map(pointer, payload)), dirs.shape[-2], ctx.degree, ctx.capacity,
                            dirs.shape[0] if dirs.ndim == 3 else 1, torch.cuda.current_stream().cuda_stream))
    torch.autograd.graph.increment_version(target)
    return dc, None
