"""Dense FP32 projection for pinhole cameras, with optional RaDe geometry."""
import ctypes as ct
import math

import torch

from ._capture_backend import fixed_pairs

from ._batch import check_batch
from ._chained import project_encode
from .backend import P, ProjectionArgs, ProjectionWindow, check_launch, gpu_cc, library, pointer
from .intersections import _check_sort_keys


def _run(inputs, outputs, upstream, grads, stats, spec, backward, step=None, *, sort=(None, None), opacity_aware_radius=False, window=None):
    w, h, eps, radius_clip, mode = spec
    means = inputs[0]
    if not len(means):
        return
    args = ProjectionArgs(
        (P * 6)(*map(pointer, inputs)), (P * 10)(*map(pointer, outputs)),
        (P * 10)(*map(pointer, upstream)), (P * 4)(*map(pointer, grads)),
        (P * 4)(*map(pointer, stats)), len(means), w, h, eps, radius_clip, len(inputs[3]),
        *map(pointer, sort),
    )
    args.compact_box_mult = 1.
    with torch.cuda.device(means.device):
        lib = library("fused_projection", gpu_cc(means.device),
                      variant=("opacity_aware",) if opacity_aware_radius else ())
        stream = torch.cuda.current_stream().cuda_stream
        if window is not None:
            active, absolute, scale, buffers, loss_scale = window
            w = ProjectionWindow(*map(pointer, (active, absolute, scale, *buffers)),
                                 1 / loss_scale, 1 / loss_scale**2)
            check_launch(lib.projection_smg_window(ct.byref(args), ct.byref(w), stream))
        elif step is None:
            check_launch(lib.projection(ct.byref(args), mode, stream, backward))
        else:
            check_launch(lib.projection_adam(ct.byref(args), mode, stream, backward, ct.byref(step)))


def _sort_buffers(direction, keys, reference, b, n):
    if direction is None and keys is None:
        return None, None
    if (direction is None or direction.shape != (b, 2) or direction.dtype != torch.float32
            or direction.device != reference.device or not direction.is_contiguous() or direction.requires_grad):
        raise ValueError("Expected contiguous FP32 sort_direction [B,2] on the projection device without gradients")
    _check_sort_keys(keys, reference, b, n)
    return direction, keys


def _outputs(means, mode, compensate, b=1):
    n = len(means)
    radii = means.new_empty((b, n), dtype=torch.int32)
    xy = means.new_empty((b, n, 2))
    z = means.new_empty((b, n))
    conic = means.new_empty((b, n, 3))
    comp = torch.empty_like(z) if compensate else None
    outputs = (radii, xy, z, conic, torch.empty_like(conic),
               torch.empty_like(conic) if mode == 4 else None,
               torch.empty_like(z) if mode == 4 else None, comp,
               torch.empty_like(conic) if mode & 1 else None,
               torch.empty_like(conic) if mode & 2 else None)
    return outputs


def _position_stats(means, state, b=1):
    stats = []
    for source, target in (("pixel", "world"), ("pixel_ssim", "world_ssim")):
        pixel = state.get(source)
        if pixel is None:
            stats.extend((None, None))
        else:
            if pixel.dtype != means.dtype or pixel.device != means.device:
                raise ValueError("Position statistics must use the projection's FP32 device")
            if source == "pixel_ssim" and stats[0] is None:
                raise RuntimeError("SSIM position statistics require full statistics too")
            world = means.new_zeros((b, len(means), 10))
            state[target] = world
            stats.extend((pixel.reshape(b, len(means), 6).contiguous(), world))
    return stats


def request_smg_window(points, active, scale, buffers, loss_scale):
    """Attach a one-use window update to the dense RGB projection backward."""
    state = getattr(points, "position_moment_state", None)
    if (state is None or points.ndim != 3 or not points.is_cuda or points.dtype != torch.float32
            or not 1 <= points.shape[0] <= 4 or active.shape != points.shape[:2]
            or active.dtype != torch.bool or scale is None or scale.shape not in ((2,), (1, 2))
            or scale.dtype != torch.float32):
        return
    n = points.shape[1]
    expected = (((n, 1), torch.float32), ((n, 1), torch.float32), ((n, 3), torch.float64),
                ((n, 6), torch.float64), ((n,), torch.int64))
    if (len(buffers) != len(expected)
            or any(t.shape != shape or t.dtype != dtype for t, (shape, dtype) in zip(buffers, expected))
            or any(t.device != points.device or not t.is_contiguous() for t in (active, scale, *buffers))):
        return
    # Match the exact reciprocal and square scaling used by the window accumulator.
    fraction, exponent = math.frexp(loss_scale)
    if fraction == .5 and -62 <= exponent <= 64:
        state["smg_window"] = (active, scale, buffers, loss_scale)


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, means, scales, quats, view, K, center, spec, compensate, isect, sort, opacity_aware_radius=False,
                compact_box_mult=1., reproducible=False):
        ctx.set_materialize_grads(False)
        ctx.spec = spec
        inputs = means, scales, quats, view, K, center
        outputs = _outputs(means, spec[-1], compensate, len(view))
        radii, xy, _, conic, _, _, _, comp = outputs[:8]
        if isect is None:
            _run(inputs, outputs, (), (), (), spec, False, sort=sort, opacity_aware_radius=opacity_aware_radius)
            intersections = ()
        else:
            kind, tile, opacity, isect_sort, omit_keys = isect
            workspace = fixed_pairs.get()
            encode = workspace.project_encode if workspace is not None else project_encode
            intersections = encode(inputs, outputs, spec, kind, tile, opacity, sort=sort, isect_sort=isect_sort,
                                           opacity_aware_radius=opacity_aware_radius, compact_box_mult=compact_box_mult,
                                           reproducible=reproducible, omit_keys=omit_keys)
        ctx.save_for_backward(*inputs, radii, conic, comp)
        ctx.position_moment_state = {}
        xy.position_moment_state = ctx.position_moment_state
        return (*outputs, *intersections)

    @staticmethod
    def backward(ctx, *upstream):
        *inputs, radii, conic, comp = ctx.saved_tensors
        means, scales, quats, view = inputs[:4]
        grads = [torch.empty_like(t) if needed else None
                 for t, needed in zip((means, scales, quats), ctx.needs_input_grad[:3])]
        grads.append(torch.zeros_like(view) if ctx.needs_input_grad[3] else None)
        outputs = (radii, None, None, conic, None, None, None, comp, None, None)
        state = ctx.position_moment_state
        state.pop("smg_window_done", None)
        request = state.pop("smg_window", None)
        absolute = state.pop("smg_absolute", None)
        window = None
        if request is not None and absolute is not None and ctx.spec[-1] == 0 and grads[3] is None:
            active, scale, buffers, loss_scale = request
            pixel = state.get("pixel")
            if (pixel is not None and state.get("pixel_ssim") is None
                    and pixel.shape == (len(view), len(means), 6)
                    and absolute.shape == (len(view), len(means), 2)
                    and all(t.dtype == means.dtype and t.device == means.device and t.is_contiguous()
                            for t in (pixel, absolute))):
                stats = (pixel, None, None, None)
                window = (active, absolute, scale, buffers, loss_scale)
        if window is None:
            stats = _position_stats(means, state, len(view))
        _run(inputs, outputs, [t.contiguous() if t is not None else None for t in upstream[:10]],
             grads, stats, ctx.spec, True, window=window)
        if window is not None:
            torch.autograd.graph.increment_version(buffers)
            state["smg_window_done"] = True
        return tuple(grads) + (None,) * (len(ctx.needs_input_grad) - len(grads))


def project(pre, means, scales, quats, eps=0.3, radius_clip=0., compensate=False, planes=False, normals=False,
            legacy=False, *, isect_opacities=None, tile_size=16, chained_isect=None,
            sort_direction=None, sort_keys=None, isect_sort="pairs", opacity_aware_radius=False, compact_box_mult=1.,
            reproducible=False, omit_keys=False):
    """Optionally return tile lists. chained_isect='bbox' or 'precise' runs separate kernels
    in one C++ call. Precise encoding takes activated, pre-AA isect_opacities.
    Passing only isect_opacities selects chained precise encoding.
    Set omit_keys to return an empty tensor in the sorted keys slot.
    See project_batch for the optional sort_direction and sort_keys buffers.
    """
    if pre[0].shape[:1] != (1,):
        raise ValueError("Use lite_raster.multi.project for a batch of cameras")
    full, planes_out, normals_out, *tail = project_batch(
        pre, means, scales, quats, eps, radius_clip, compensate, planes, normals, legacy,
        isect_opacities=isect_opacities, tile_size=tile_size, chained_isect=chained_isect,
        sort_direction=sort_direction, sort_keys=sort_keys, isect_sort=isect_sort,
        opacity_aware_radius=opacity_aware_radius, compact_box_mult=compact_box_mult, reproducible=reproducible,
        omit_keys=omit_keys)
    return (full, planes_out.squeeze(0) if planes_out is not None else None,
            normals_out.squeeze(0) if normals_out is not None else None, *tail)


def project_batch(pre, means, scales, quats, eps=0.3, radius_clip=0., compensate=False, planes=False,
                  normals=False, legacy=False, *, isect_opacities=None, tile_size=16, chained_isect=None,
                  sort_direction=None, sort_keys=None, isect_sort="pairs", opacity_aware_radius=False, compact_box_mult=1.,
                  reproducible=False, omit_keys=False):
    """Project shared [N,3] means into B equal-sized views.

    With chained encoding, omit_keys returns an empty int64 tensor in the
    sorted keys slot. Reproducible rendering requires the full keys.

    With FP32 sort_direction [B,2], write sortable depth keys into the supplied
    int32 scratch tensor sort_keys [B,N]. Center depth stays in the projection
    output. Invisible rows have undefined keys. Pass the same buffer to a
    standalone intersection encoder, or let chained encoding use it directly.
    """
    view, K, (w, h), center = pre
    inputs = (means, scales, quats, view, K, center)
    n = len(means)
    b = len(view)
    check_batch(b, n)
    if min(w, h) <= 0 or max(w, h) >= 2**31:
        raise ValueError("Invalid image dimensions")
    shapes = ((n, 3), (n, 3), (n, 4), (b, 4, 4), (b, 3, 3), (b, 3))
    if not means.is_cuda or any(t.shape != shape or t.device != means.device or t.dtype != torch.float32
                                for t, shape in zip(inputs, shapes)):
        raise ValueError("Expected FP32 Gaussian parameters and batched CUDA pinhole cameras")
    if K.requires_grad and (planes or normals):
        raise ValueError("RaDe intrinsic gradients are unsupported")
    if legacy and (planes or normals):
        raise ValueError("Select basic normals or RaDe geometry")
    mode = int(planes) | (int(normals) << 1) | (int(legacy) << 2)
    if chained_isect is None and isect_opacities is not None:
        chained_isect = "precise"
    if reproducible and (chained_isect != "precise" or isect_sort != "pairs" or view.requires_grad):
        raise ValueError("Reproducible projection requires precise pairs encoding and fixed camera poses")
    if omit_keys and (chained_isect is None or reproducible):
        raise ValueError("omit_keys requires chained encoding with reproducible=False")
    isect = (chained_isect, tile_size, isect_opacities, isect_sort, omit_keys) if chained_isect is not None else None
    sort = _sort_buffers(sort_direction, sort_keys, means, b, n)
    result = _Projection.apply(*(t.contiguous() for t in inputs), (w, h, eps, radius_clip, mode),
                               compensate, isect, sort, opacity_aware_radius, compact_box_mult, reproducible)
    if isect is not None:
        return result[:8], result[8], result[9], result[10:]
    return result[:8], result[8], result[9]
