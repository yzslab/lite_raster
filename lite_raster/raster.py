import ctypes as ct
import warnings
from contextlib import nullcontext
from enum import IntFlag
from functools import lru_cache
from threading import Lock
from typing import NamedTuple

import torch

from ._batch import broadcast, check_batch
from ._tile import DEFAULT_TILE, raster_tile_shape
from . import _bucket
from ._toolchain import CHUNK_BLEND_WEIGHT, CHUNK_MAX_TRANSMITTANCE
from .backend import Args, P, check_launch, gpu_cc, library, pointer


class Mode(IntFlag):
    INVERSE = 1
    HARD = 2
    EXPECTED = 4
    MEDIAN = 8
    NORMAL = 16
    RADE = 32
    HARD_DEPTH = 64
    ALPHA = 128
    HARD_ALPHA = 256
    HIT = 512
    RAW_NORMAL = 1024


_ALL_FLAGS = sum(Mode)
_BACKWARD_SOURCES = {"pixel": "raster", "warp": "warp_backward", "chunk": "chunk_backward"}
_MAP_FLAGS = (Mode.ALPHA, Mode.INVERSE, Mode.HARD, Mode.HARD_ALPHA, Mode.EXPECTED,
              Mode.MEDIAN, Mode.NORMAL, Mode.HARD_DEPTH)  # RasterResult fields between render and hit
_DEPTH_FLAGS = Mode.INVERSE | Mode.HARD | Mode.HARD_DEPTH | Mode.EXPECTED | Mode.MEDIAN


@lru_cache(None)
def _notice_px2_route(backend, reason):
    print(f"[lite_raster] PX2 -> {backend} ({reason}).", flush=True)


@lru_cache(None)
def _warn_px2_alpha_cap(alpha_cap):
    warnings.warn(
        f"PX2 requires bucket_alpha_cap=0.99. With bucket_alpha_cap={alpha_cap}, falling back to Bucket.",
        stacklevel=2,
    )


class RasterResult(NamedTuple):
    render: torch.Tensor | None
    alpha: torch.Tensor | None
    inverse_depth: torch.Tensor | None
    hard_inverse_depth: torch.Tensor | None
    hard_alpha: torch.Tensor | None
    exp_depth: torch.Tensor | None
    median_depth: torch.Tensor | None
    normal: torch.Tensor | None
    hard_depth: torch.Tensor | None
    hit: torch.Tensor | None


class ReproducibleWorkspace:
    """Reuse per-intersection gradient scratch on each device and CUDA stream."""

    def __init__(self):
        self.buffers = {}
        self.lock = Lock()

    def __reduce__(self):
        # Scratch and its lock belong to the current process.
        return type(self), ()

    def take(self, xy, length):
        stream = torch.cuda.current_stream(xy.device)
        key = (xy.device, stream.cuda_stream)
        buffer = self.buffers.get(key)
        if buffer is None or buffer.numel() < length:
            quantum = (32 << 20) // xy.element_size()
            self.buffers.pop(key, None)
            del buffer
            buffer = xy.new_empty(((length + quantum - 1) // quantum) * quantum)
            self.buffers[key] = buffer
        return buffer[:length]


def _run(inputs, outputs, cache, spec, upstream=(), grads=(), absolute=None, moments=None, candidates=None,
         max_transmittance=None, blend_weight=None, reduction=(), bucket_counter=None):
    width, height, flags, backward_impl, *extra = spec
    bucket_options = extra[0] if extra else _bucket.BucketOptions()
    tile = extra[2] if len(extra) > 2 else DEFAULT_TILE
    xy, colors = inputs[0], inputs[3]
    args = Args(
        (P * 11)(*map(pointer, inputs)),
        (P * 9)(*map(pointer, outputs)),
        (P * 7)(*map(pointer, cache[:7])),
        (P * 9)(*map(pointer, upstream)),
        (P * 8)(*map(pointer, grads)),
        pointer(absolute),
        pointer(moments),
        pointer(candidates),
        width,
        height,
        inputs[-1].numel(),
        pointer(max_transmittance),
        pointer(blend_weight),
        xy.shape[0] if xy.ndim == 3 else 1,
    )
    with torch.cuda.device(xy.device):
        flags = int(flags) & _ALL_FLAGS
        if max_transmittance is not None:
            flags |= CHUNK_MAX_TRANSMITTANCE
        if blend_weight is not None:
            flags |= CHUNK_BLEND_WEIGHT
        if backward_impl == "bucket":
            _bucket.launch(args, xy, colors.shape[-1], flags, cache[7:], bucket_options, bool(grads), tile,
                           counter=bucket_counter)
            return
        source = _BACKWARD_SOURCES[backward_impl] if grads else "raster"
        channels = 0 if source == "chunk_backward" and upstream[0] is None else colors.shape[-1]
        if reduction:
            slots, ends, workspace = reduction
            count = slots.numel()
            if not count:
                return
            # The CUDA launcher clears one byte per intersection in the suffix.
            length = count * (16 if moments is not None else 12) + (count + 3) // 4
            lib = library("chunk_backward", gpu_cc(xy.device), 3, variant=("reproducible",), tile=tile)
            # A Python thread can enqueue work on a stream shared with another caller.
            with (workspace.lock if workspace is not None else nullcontext()):
                partials = xy.new_empty(length) if workspace is None else workspace.take(xy, length)
                check_launch(lib.launch_reproducible(ct.byref(args), pointer(slots), pointer(ends),
                                                     pointer(partials), ends.numel(), torch.cuda.current_stream().cuda_stream))
            return
        lib = library(source, gpu_cc(xy.device), channels, flags, tile=tile)
        stream = torch.cuda.current_stream().cuda_stream
        order = extra[3] if len(extra) > 3 else None
        if (order is not None and backward_impl == "chunk" and channels == 3 and not flags
                and tile == DEFAULT_TILE and xy.ndim == 2 and moments is None
                and candidates is None and (not grads or grads[7] is None)):
            check_launch(lib.chunk_rgb_ordered(ct.byref(args), pointer(order), order.numel(), stream))
        else:
            check_launch(lib.launch(ct.byref(args), stream, bool(grads)))


def chunk_rgb_tile_order(offsets, ids):
    """Prepare descending tile workloads for compatible B1 RGB replay."""
    order = offsets.new_empty(offsets.numel())
    with torch.cuda.device(offsets.device):
        stream = torch.cuda.current_stream().cuda_stream
        lib = library("raster", gpu_cc(offsets.device), 3)
        check_launch(lib.chunk_rgb_tile_order(pointer(offsets), pointer(order), ids.numel(), order.numel(), stream))
    return order


class _Raster(torch.autograd.Function):
    @staticmethod
    def forward(ctx, xy, conic, opacity, colors, z, plane, normals, bg, K, offsets, ids, spec, *reduction):
        w, h, f, impl, *extra = spec
        bucket_options = extra[0] if extra else _bucket.BucketOptions()
        # CUDA autograd may dispatch backward on a different thread.
        workspace = _bucket.fixed_pairs.get()
        if workspace is not None:
            bucket_options = bucket_options._replace(fixed_workspace=workspace)
        flat_gradients = extra[1] if len(extra)>1 else False
        tile = extra[2] if len(extra) > 2 else DEFAULT_TILE
        if (impl == "bucket" and bucket_options.packed is None
                and bucket_options.half2 and bucket_options.forward_strips == 4):
            bucket_options = bucket_options._replace(packed_half2=True)
        ctx.spec = (w, h, f, impl, bucket_options._replace(packed=None), flat_gradients, tile)
        ctx.tile_order = extra[3:4]
        inputs = (xy, conic, opacity, colors, z, plane, normals, bg, K, offsets, ids)

        def image(channels, enabled=True, dtype=None):
            if enabled:
                return torch.empty((*xy.shape[:-2], channels, h, w), dtype=dtype or xy.dtype, device=xy.device)
            return None

        hard = f & (Mode.HARD | Mode.HARD_DEPTH | Mode.HARD_ALPHA)
        outputs = (
            image(colors.shape[-1], colors.shape[-1] > 0),
            image(1, f & Mode.ALPHA),
            image(1, f & Mode.INVERSE),
            image(1, f & Mode.HARD),
            image(1, f & Mode.HARD_ALPHA),
            image(1, f & Mode.EXPECTED),
            image(1, f & Mode.MEDIAN),
            image(3, f & Mode.NORMAL),
            image(1, f & Mode.HARD_DEPTH),
        )
        cache = (
            image(1, dtype=torch.int),
            image(1, hard, torch.int),
            image(1, f & Mode.MEDIAN, torch.int),
            image(1, f & Mode.NORMAL and not f & Mode.RAW_NORMAL),
            image(1),
            image(1, hard),
            torch.zeros(xy.shape[:-1], device=xy.device, dtype=torch.bool) if f & Mode.HIT else None,
        )
        hit = cache[-1]
        bucket_lease = None
        if impl == "bucket":
            reuse = bool(getattr(ctx, "_reuse_bucket", False)
                         or (torch.is_grad_enabled() and any(getattr(ctx, "needs_input_grad", ())[:8])))
            if reuse:
                allocated, bucket_lease = _bucket.allocate(xy, ids, w, h, f, colors.shape[-1], bucket_options, tile,
                                                           with_lease=True)
                cache += allocated
            else:
                cache += _bucket.allocate(xy, ids, w, h, f, colors.shape[-1], bucket_options, tile)
        try:
            _run(inputs, outputs, cache, (w, h, f, impl, bucket_options, flat_gradients, tile, *ctx.tile_order))
        except BaseException:
            if bucket_lease is not None:
                bucket_lease.release()
            raise
        ctx.bucket_lease = bucket_lease
        ctx.reproducible = bool(reduction)
        if ctx.reproducible:
            slots, ends, ctx.workspace = reduction
            ctx.save_for_backward(*inputs, *outputs, *cache, slots, ends)
        else:
            ctx.save_for_backward(*inputs, *outputs, *cache)
        if hit is not None:
            ctx.mark_non_differentiable(hit)
        ctx.set_materialize_grads(False)
        return (*outputs, hit)

    @staticmethod
    def backward(ctx, *out_grads):
        saved = ctx.saved_tensors
        reduction = ()
        if ctx.reproducible:
            slots, ends = saved[-2:]
            reduction = (slots, ends, ctx.workspace)
            saved = saved[:-2]
        inputs, outputs, cache = saved[:11], saved[11:20], saved[20:]
        width, height, flags, impl, bucket_options, flat_gradients, tile = ctx.spec
        xy = inputs[0]
        candidates = getattr(xy, "auxiliary_absgrad_candidates", None)
        collect_moments = getattr(xy, "compute_position_moments", False)
        collect_max_t = (int(flags) & CHUNK_MAX_TRANSMITTANCE
                         or getattr(xy, "compute_max_transmittance", False))
        collect_weight = (int(flags) & CHUNK_BLEND_WEIGHT
                          or getattr(xy, "compute_blend_weight", False))
        if reduction and (candidates is not None or collect_max_t or collect_weight or
                          out_grads[0] is None or any(g is not None for g in out_grads[1:])):
            raise ValueError("Reproducible chunk backward requires an RGB adjoint without auxiliary maps, "
                             "candidate-only AbsGrad or blend statistics")
        flags = Mode(int(flags) & _ALL_FLAGS)
        if candidates is not None:
            if xy.ndim == 3:
                candidates = broadcast(candidates, xy.shape[0], (xy.shape[1],))
            if candidates.dtype != torch.bool or candidates.device != xy.device or candidates.shape != xy.shape[:-1]:
                raise ValueError("Expected a boolean auxiliary candidate mask on the projection device")
            candidates = candidates.contiguous()
        abs_only = (candidates is not None and not collect_moments and impl != "pixel"
                    and inputs[3].shape[-1] == 3)
        if (collect_max_t or collect_weight) and (impl not in ("chunk", "bucket") or abs_only):
            raise ValueError("Blend statistics require full chunk or bucket backward")
        if abs_only and impl != "bucket":
            impl = "warp"
        grads = [None] * 8
        if not abs_only:
            active_inputs = [(i, tensor) for i, tensor in enumerate(inputs[:8])
                             if tensor is not None and (i != 7 or ctx.needs_input_grad[7])]
            if flat_gradients:
                sizes = [tensor.numel() for _, tensor in active_inputs]
                if impl == "bucket" and bucket_options.vmm:
                    from ._vmm import zeros_like_storage

                    storage = zeros_like_storage(xy, sum(sizes))
                else:
                    storage = xy.new_zeros(sum(sizes))
                for (i,tensor), segment in zip(active_inputs, storage.split(sizes)):
                    grads[i] = segment.view_as(tensor)
            else:
                for i,tensor in active_inputs:
                    grads[i] = torch.zeros_like(tensor)
        if impl == "chunk":
            upstream = [g.contiguous() if g is not None else None for g in out_grads[:-1]]
            # Backward needs only maps with an adjoint. Forward caches also contain
            # the ordinary last contributor/transmittance when hard maps were rendered.
            active = Mode(0)
            for flag, grad in zip(_MAP_FLAGS, upstream[1:]):
                if grad is not None:
                    active |= flag
            if active & _DEPTH_FLAGS:
                active |= flags & Mode.RADE
            if active & Mode.NORMAL:
                active |= flags & Mode.RAW_NORMAL
            flags = active
        elif impl != "bucket" and abs_only and out_grads[0] is not None and all(g is None for g in out_grads[1:]):
            flags = Mode(0)
            upstream = [out_grads[0].contiguous()]
        else:
            upstream = []
            skip_alpha = impl == "bucket" and _bucket.can_skip_alpha_adjoint(inputs[3].shape[-1], flags)
            for index, (g, img) in enumerate(zip(out_grads, outputs)):
                if g is not None:
                    g = g.contiguous()
                elif img is not None and not (skip_alpha and index == 1):
                    g = torch.zeros_like(img)
                upstream.append(g)
        absolute = torch.zeros_like(xy) if getattr(xy, "lite_absgrad", False) or candidates is not None else None
        moments = xy.new_zeros((*xy.shape[:-1], 6)) if collect_moments else None
        max_t = xy.new_zeros(xy.shape[:-1]) if collect_max_t else None
        weight = xy.new_zeros(xy.shape[:-1]) if collect_weight else None
        bucket_lease = getattr(ctx, "bucket_lease", None)
        ctx.bucket_lease = None
        try:
            _run(inputs, outputs, cache, (width, height, flags, impl, bucket_options, flat_gradients, tile, *ctx.tile_order), upstream, grads, absolute, moments,
                 candidates if abs_only else None, max_t, weight, reduction,
                 bucket_counter=bucket_lease.counter if bucket_lease is not None else None)
        finally:
            if bucket_lease is not None:
                bucket_lease.release()
        if max_t is not None:
            previous = getattr(xy, "max_transmittance", None)
            xy.max_transmittance = max_t if previous is None else torch.maximum(previous, max_t)
        if weight is not None:
            previous = getattr(xy, "blend_weight", None)
            xy.blend_weight = weight if previous is None else previous + weight
        if absolute is not None:
            previous = getattr(xy, "absgrad", None)
            xy.absgrad = absolute if previous is None else previous + absolute
        if moments is not None:
            state = getattr(xy, "position_moment_state", None)
            previous = state.get("pixel") if state is not None else getattr(xy, "position_moments", None)
            xy.position_moments = moments if previous is None else previous + moments
            if state is not None:
                state["pixel"] = xy.position_moments
                if "smg_window" in state and impl == "chunk" and not flags and absolute is not None:
                    state["smg_absolute"] = xy.absgrad
        return tuple(grads) + (None,) * (4 + len(reduction))


def rasterize(
    xy, conics, opacity, colors, z, planes, normals, background, K, offsets, ids, size, flags,
    *, backward_impl="warp", compute_max_transmittance=False, compute_blend_weight=False,
    bucket_size=128, bucket_half2=False, bucket_half_cache=False, bucket_lpt=True, bucket_packed=None,
    flat_gradients=False, bucket_alpha_cap=.999, tile_size=16, bucket_forward_strips=1, bucket_packed_half2=False,
    bucket_vmm=False, reproducible_intersections=None, reproducible_workspace=None,
) -> RasterResult:
    """Single pinhole view, float32. Tile size is pixels in (width, height) order.

    A positive color channel count requests render. Mode selects each other output
    independently, including ALPHA, HARD_ALPHA and the per-Gaussian HIT mask.
    Image tensors are contiguous CHW. Unrequested fields in the returned tuple are None.
    backward_impl selects the pixel reference, warp reduction (default), or
    "chunk" for chunk-scheduled gradients of all image outputs with optional
    AbsGrad and position moments. Candidate-only AbsGrad uses its dedicated
    warp kernel. These three share the forward pass. "bucket" uses paired
    checkpoint forward and backward kernels for all image outputs, with an
    optional Half2 alpha calculation and compressed cache for RGB/alpha.
    Hard depth, hard inverse depth and hard alpha use the FP32 map kernels.
    With 16x16 tiles, bucket_forward_strips=4 assigns the four pixel strips
    of a tile to independent CUDA blocks in the Bucket forward pass.
    Set bucket_packed_half2 when bucket_packed carries precomputed conic coefficients.

    Full chunk or bucket backward can attach either or both blend statistics to xy.
    Set the corresponding keyword or set xy.compute_max_transmittance and
    xy.compute_blend_weight before backward. The [N] outputs xy.max_transmittance
    and xy.blend_weight are the max pre-blend T and sum of alpha * T over
    contributing pixels, with zero for rows without a contribution. Shared
    xy tensors merge by max and sum respectively. Clear the attributes before
    using the same xy to collect statistics for a new batch.
    """
    return _rasterize(xy, conics, opacity, colors, z, planes, normals, background, K, offsets, ids, size, flags,
                      backward_impl, compute_max_transmittance, compute_blend_weight, batched=False,
                      bucket_options=_bucket.BucketOptions(bucket_size, bucket_half2, bucket_half_cache, bucket_lpt, bucket_packed,
                                                           bucket_alpha_cap, bucket_forward_strips, bucket_packed_half2, bucket_vmm),
                      flat_gradients=flat_gradients, tile_size=tile_size,
                      reproducible_intersections=reproducible_intersections, reproducible_workspace=reproducible_workspace)


def rasterize_batch(xy, conics, opacity, colors, z, planes, normals, background, K, offsets, ids, size, flags,
                    *, backward_impl="warp", compute_max_transmittance=False, compute_blend_weight=False,
                    bucket_size=128, bucket_half2=False, bucket_half_cache=False, bucket_lpt=True, bucket_packed=None,
                    flat_gradients=False, bucket_alpha_cap=.999, tile_size=16, bucket_forward_strips=1,
                    bucket_packed_half2=False, bucket_vmm=False, reproducible_intersections=None, reproducible_workspace=None):
    """Rasterize [B,N,2] projected centers into contiguous [B,C,H,W] images."""
    return _rasterize(xy, conics, opacity, colors, z, planes, normals, background, K, offsets, ids, size, flags,
                      backward_impl, compute_max_transmittance, compute_blend_weight, batched=True,
                      bucket_options=_bucket.BucketOptions(bucket_size, bucket_half2, bucket_half_cache, bucket_lpt, bucket_packed,
                                                           bucket_alpha_cap, bucket_forward_strips, bucket_packed_half2, bucket_vmm),
                      flat_gradients=flat_gradients, tile_size=tile_size,
                      reproducible_intersections=reproducible_intersections, reproducible_workspace=reproducible_workspace)


def _rasterize(xy, conics, opacity, colors, z, planes, normals, background, K, offsets, ids, size, flags,
               backward_impl, compute_max_transmittance, compute_blend_weight, batched, bucket_options, flat_gradients, tile_size,
               reproducible_intersections=None, reproducible_workspace=None):
    w, h = size
    tile = raster_tile_shape(tile_size)
    px2_requested = backward_impl == "px2"
    if px2_requested:
        backward_impl = "bucket"
    if backward_impl == "bucket":
        full_maps = (not px2_requested and colors is not None and colors.shape[-1] == 3 and
                     flags == (Mode.ALPHA | Mode.HIT | Mode.HARD | Mode.EXPECTED | Mode.NORMAL | Mode.RADE))
        bucket_options.validate(tile, full_maps=full_maps)
    elif backward_impl not in _BACKWARD_SOURCES:
        raise ValueError("backward_impl must be 'pixel', 'warp', 'chunk' or 'bucket'")
    if (xy.ndim != (3 if batched else 2) or xy.shape[-1] != 2 or not xy.is_cuda
            or xy.dtype != torch.float32 or not xy.is_contiguous()):
        raise ValueError("Expected contiguous FP32 CUDA xy with shape [N,2] or [B,N,2] for the selected entry")
    prefix, n = xy.shape[:-2], xy.shape[-2]
    b = xy.shape[0] if batched else 1
    check_batch(b, n)
    if w <= 0 or h <= 0 or int(flags) & ~_ALL_FLAGS:
        raise ValueError("Invalid image size or output flags")
    if backward_impl not in ("chunk", "bucket") and (compute_max_transmittance or compute_blend_weight):
        raise ValueError("Blend statistics require full chunk or bucket backward")
    spec_flags = int(flags)
    if compute_max_transmittance:
        spec_flags |= CHUNK_MAX_TRANSMITTANCE
    if compute_blend_weight:
        spec_flags |= CHUNK_BLEND_WEIGHT
    tile_w, tile_h = tile
    grid = ((h - 1) // tile_h + 1, (w - 1) // tile_w + 1)
    offset_shapes = ((b, *grid),) if batched else (grid, (1, *grid))
    if offsets.shape not in offset_shapes or ids.ndim != 1:
        raise ValueError("Expected one tile-offset grid per camera and flat intersection IDs")
    if grid[0] > 65535 or b * grid[0] * grid[1] >= 2**31 or ids.numel() >= 2**31:
        raise ValueError("Tile layout exceeds CUDA indexing limits")
    for t in (offsets, ids):
        if t.device != xy.device or t.dtype != torch.int32:
            raise ValueError("Intersections must be int32 tensors on the same GPU")
    if K.requires_grad:
        raise ValueError("Intrinsic gradients are unsupported")

    def feature(t, shape, required=True):
        if t is None and not required:
            return None
        if batched:
            t = broadcast(t, b, shape)
        shape = (*prefix, *shape)
        if t is None or t.shape != shape or t.device != xy.device or t.dtype != xy.dtype:
            raise ValueError(f"Expected float32 tensor of shape {shape} on {xy.device}")
        return t.contiguous()

    if colors is None:
        colors = xy.new_empty((*prefix, n, 0))
    channels = colors.shape[-1]
    if channels > 513:
        raise ValueError("At most 513 feature channels are supported")
    if max(w*h*max(3, channels), b*n*max(6, channels)) >= 2**31:
        raise ValueError("Image or feature array exceeds CUDA indexing limits")
    reduction = ()
    if reproducible_intersections is not None:
        if (backward_impl != "chunk" or channels != 3
                or (background is not None and background.requires_grad)):
            raise ValueError("Reproducible rasterization requires RGB chunk backward and a fixed background")
        slots, ends = reproducible_intersections
        for tensor, shape, dtype in ((slots, ids.shape, torch.int32), (ends, (b * n,), torch.int64)):
            if tensor.shape != shape or tensor.dtype != dtype or tensor.device != xy.device or not tensor.is_contiguous():
                raise ValueError("Invalid reproducible intersection metadata")
        reduction = (slots, ends, reproducible_workspace)
    if px2_requested:
        extra_outputs = Mode(flags) & ~(Mode.ALPHA | Mode.HIT)
        if bucket_options.alpha_cap != .99:
            _warn_px2_alpha_cap(bucket_options.alpha_cap)
        elif extra_outputs:
            _notice_px2_route("Bucket", f"requested raster outputs {extra_outputs.name}")
        elif channels != 3:
            _notice_px2_route("Bucket", f"PX2 requires three RGB channels, got {channels}")
        elif tile not in ((16, 8), (16, 16)):
            _notice_px2_route("Bucket", f"PX2 requires 16x8 or 16x16 tiles, got {tile_w}x{tile_h}")
        elif (compute_max_transmittance or compute_blend_weight
                or getattr(xy, "compute_max_transmittance", False)
                or getattr(xy, "compute_blend_weight", False)):
            _notice_px2_route("Bucket", "requested blend statistics")
        elif getattr(xy, "auxiliary_absgrad_candidates", None) is not None:
            _notice_px2_route("Bucket", "requested candidate-only AbsGrad")
        else:
            from . import px2

            feature(K, (3, 3))
            launch = px2.rasterize_batch if batched else px2.rasterize
            images = launch(xy, feature(conics, (n, 3)), feature(opacity, (n,)), feature(colors, (n, 3)),
                            feature(background, (3,), required=False), offsets.reshape(*prefix, *grid), ids,
                            size, tile_height=tile_h, return_hit=bool(flags & Mode.HIT))
            rgb, alpha, *hit = images
            return RasterResult(rgb, alpha if flags & Mode.ALPHA else None, None, None, None, None, None, None, None,
                                hit[0] if hit else None)

    if background is None:
        background = xy.new_zeros(channels)
    active_depth = flags & _DEPTH_FLAGS
    result = _Raster.apply(
        xy,
        feature(conics, (n, 3)),
        feature(opacity, (n,)),
        feature(colors, (n, channels)),
        feature(z, (n,), active_depth and not flags & Mode.RADE),
        feature(planes, (n, 3), active_depth and flags & Mode.RADE),
        feature(normals, (n, 3), flags & Mode.NORMAL),
        feature(background, (channels,)),
        feature(K, (3, 3)),
        offsets.contiguous(),
        ids.contiguous(),
        (w, h, spec_flags, backward_impl, bucket_options, flat_gradients, tile),
        *reduction,
    )
    return RasterResult(*result)
