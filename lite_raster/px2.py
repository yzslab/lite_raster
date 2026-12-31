"""RGB and alpha PyTorch autograd adapter for the shared PX2 kernels."""

from functools import lru_cache

import torch

from ._native import host_extension
from ._rgb._toolchain import SHARED_CSRC, compiled_path
from ._toolchain import _compiler
from .backend import gpu_cc


@lru_cache(None)
def _extension(cc):
    # Resolve the toolchain on the first load for this architecture.
    nvcc = _compiler()
    libraries = tuple(compiled_path(source, cc, nvcc=nvcc) for source in
                      ("px2_autograd_forward", "px2_autograd_backward", "px2_bridge_io"))
    return host_extension("px2_raster_host", cc, libraries, ("px2_raster_host.h", "px2_bridge.h", "px2_common.cuh"),
                          defines=("-DLITE_RASTER_PX2_AUTOGRAD",), source_dir=SHARED_CSRC, nvcc=nvcc)


def _combine(xy, attribute, update):
    if update is None:
        return
    previous = getattr(xy, attribute, None)
    if attribute == "position_moments":
        state = getattr(xy, "position_moment_state", None)
        if state is not None:
            previous = state.get("pixel")
    value = update if previous is None else previous + update
    setattr(xy, attribute, value)
    if attribute == "position_moments" and state is not None:
        state["pixel"] = value


def _batch_view(tensor, unbatched):
    if tensor is None:
        return None
    return (tensor.unsqueeze(0) if unbatched else tensor).contiguous()


class _Raster(torch.autograd.Function):
    @staticmethod
    def forward(ctx, xy, conics, opacity, colors, bg, offsets, ids, width, height, tile_height, return_hit):
        return _Raster.render(ctx, xy, conics, opacity, colors, bg, offsets, ids, width, height, tile_height, return_hit)

    @staticmethod
    def render(ctx, xy, conics, opacity, colors, bg, offsets, ids, width, height, tile_height, return_hit,
               *, rgb_only=False, splats=None):
        ctx.unbatched = xy.ndim == 2
        dense = tuple(_batch_view(t, ctx.unbatched) for t in (xy, conics, opacity, colors, bg))
        module = _extension(gpu_cc(xy.device))
        image, alpha, hit, saved = module.render(*dense, _batch_view(offsets, ctx.unbatched), ids, width, height,
                                                 tile_height, return_hit, rgb_only, _batch_view(splats, ctx.unbatched))
        ctx.module = module
        ctx.save_for_backward(xy, *dense, ids, *saved)
        ctx.set_materialize_grads(False)
        if ctx.unbatched:
            image = image.squeeze(0)
            if alpha is not None:
                alpha = alpha.squeeze(0)
            if hit is not None:
                hit = hit.squeeze(0)
        if hit is not None:
            ctx.mark_non_differentiable(hit)
        return image, alpha, hit

    @staticmethod
    def backward(ctx, rgb, alpha, hit):
        return _Raster.adjoint(ctx, rgb, alpha)

    @staticmethod
    def adjoint(ctx, rgb, alpha, packed=None, *, private_gradients=None):
        xy, points, conics, opacity, colors, bg, ids, *saved = ctx.saved_tensors
        if (getattr(xy, "compute_max_transmittance", False) or getattr(xy, "compute_blend_weight", False)
                or getattr(xy, "auxiliary_absgrad_candidates", None) is not None):
            raise ValueError("Request Bucket before rendering for blend statistics or candidate-only gradients")
        frequency_threshold = getattr(xy, "lite_frequency_threshold", None)
        options = {} if frequency_threshold is None else {"frequency_threshold": frequency_threshold}
        if packed is not None:
            options.update(rgb_packed=packed[0], rgb_inverse=packed[1])
        if private_gradients is not None:
            options["private_gradients"] = private_gradients
        grads = ctx.module.adjoint(points, conics, opacity, colors, bg, ids, saved,
                                   _batch_view(rgb, ctx.unbatched), _batch_view(alpha, ctx.unbatched),
                                   bool(getattr(xy, "lite_absgrad", False)),
                                   bool(getattr(xy, "compute_position_moments", False)), ctx.needs_input_grad[4],
                                   **options)
        if frequency_threshold is not None:
            xy.lite_frequency_inputs = tuple(grads[7:])
            grads = grads[:7]
        if ctx.unbatched:
            grads = [grad.squeeze(0) if grad is not None else None for grad in grads]
        *adjoints, absolute, moments = grads
        _combine(xy, "absgrad", absolute)
        _combine(xy, "position_moments", moments)
        return (*adjoints, None, None, None, None, None, None)


def _raster(xy, conics, opacity, colors, bg, offsets, ids, size, tile_height, *, batched, return_hit):
    width, height = size
    if width <= 0 or height <= 0 or tile_height not in (8, 16):
        raise ValueError("PX2 requires positive image dimensions and a 16×8 or 16×16 source tile")
    if xy.ndim != (3 if batched else 2) or xy.shape[-1] != 2 or not xy.is_cuda:
        raise ValueError("PX2 requires CUDA means with shape [N,2] or [B,N,2]")
    if batched and xy.shape[0] == 0:
        raise ValueError("PX2 requires at least one camera")
    rows = xy.shape[:-1]
    camera = rows[:-1]
    expected = [(conics, (*rows, 3)), (opacity, rows), (colors, (*rows, 3))]
    if bg is not None:
        expected.append((bg, (*camera, 3)))
    if xy.dtype != torch.float32 or any(t.shape != shape or t.dtype != xy.dtype or t.device != xy.device
                                       for t, shape in expected):
        raise ValueError("PX2 requires same-device FP32 projected attributes and optional RGB backgrounds")
    tile_grid = (*camera, (height + tile_height - 1) // tile_height, (width + 15) // 16)
    if (offsets.shape != tile_grid or ids.ndim != 1 or any(t.dtype != torch.int32 or t.device != xy.device
                                                         for t in (offsets, ids))):
        raise ValueError("PX2 requires same-device int32 offsets and flattened IDs from the tile sorter")
    outputs = _Raster.apply(xy, conics, opacity, colors, bg, offsets, ids.contiguous(), width, height, tile_height, return_hit)
    return outputs if return_hit else outputs[:2]


def rasterize(xy, conics, opacity, colors, background, offsets, ids, size, *, tile_height=8, return_hit=False):
    """Return projected RGB and alpha images for one camera with standard adjoints."""
    return _raster(xy, conics, opacity, colors, background, offsets, ids, size, tile_height,
                   batched=False, return_hit=return_hit)


def rasterize_batch(xy, conics, opacity, colors, background, offsets, ids, size, *, tile_height=8, return_hit=False):
    """Return batched RGB and alpha images in NCHW layout."""
    return _raster(xy, conics, opacity, colors, background, offsets, ids, size, tile_height,
                   batched=True, return_hit=return_hit)
