"""Batched projection and indexed SH with a deferred, fused LiteGSAdam step."""
import ctypes as ct
from functools import lru_cache
from weakref import ref

import torch

from ._batch import check_batch
from ._tile import DEFAULT_TILE, tile_shape
from ._chained import _extension, project_encode
from ._rgb_training import extension as rgb_training_extension
from .backend import AdamGroup, P, ProjectionStep, check_launch, gpu_cc, library, pointer
from .optim import moment_format, rounding_seed
from .preprocess import _check_rows, _gather_geometry
from .projection import _outputs, _position_stats, _run, _sort_buffers


class BackwardAdam:
    """Bind this render to the optimizer's current groups (including restored or replaced parameters)."""
    geometry = ("means", "scales", "rotations", "opacities")
    colors = ("shs_dc", "shs_rest")

    def __init__(self, optimizers, bounds_updates, *, fused_gather=False, recompute_geometry=False,
                 fuse_tile_count=False, sh_direction_grad=False, selective_adam=False, native_rgb=False,
                 tile=DEFAULT_TILE, bucket_forward_strips=1, block32_sh=False):
        self.groups = {group["name"]: (opt, group) for opt in optimizers for group in opt.param_groups}
        self.bounds_updates = bounds_updates
        self._pending_geometry = self._pending_colors = None
        self._applied = False
        self.fused_gather = fused_gather or recompute_geometry
        self.recompute_geometry = recompute_geometry
        self.fuse_tile_count = fuse_tile_count
        self.sh_direction_grad = sh_direction_grad
        self.selective_adam = selective_adam
        self.density = None
        self.native_rgb = native_rgb
        self.tile = tile
        self.bucket_forward_strips = bucket_forward_strips
        self.block32_sh = block32_sh
        self._block_sh = None

    def prepare_block_sh(self, param, ids):
        if self.block32_sh and param.numel():
            from .sh_block32 import pack_sh

            if not getattr(ids, "_physical_block32", False):
                raise ValueError("Block-32 SH Adam requires projection rows from the physical cluster selector")

            opt, group = self.groups["shs_rest"]
            if group["params"][0] is not param:
                raise RuntimeError("Block-32 SH requires the current high-order SH Parameter")
            self._block_sh = getattr(param, "_block32_sh", None)
            if self._block_sh is None:
                state = opt.state[param]
                if "step" not in state:
                    state["step"] = torch.tensor(0.)
                self._block_sh = pack_sh(param, state)
        return self._block_sh

    def _queue_geometry(self, ctx, upstream, d_opacity, d_scale):
        if self._applied or self._pending_geometry is not None:
            raise RuntimeError("Expected one projection backward per fused Adam render")
        # Autograd releases saved_tensors when this callback returns.
        self._pending_geometry = (ctx.saved_tensors, ctx.spec, ctx.position_moment_state, upstream, d_opacity, d_scale)
        if self.recompute_geometry:
            self._geometry_versions = tuple(p._version for p in ctx.saved_tensors[12:])

    def _queue_colors(self, ids, dirs, gate, params, grad, degree):
        if self._applied or self._pending_colors is not None:
            raise RuntimeError("Expected one indexed SH backward per fused Adam render")
        self._pending_colors = (ids, dirs, gate, params, grad, degree)

    @torch.no_grad()
    def apply_pending_adam(self):
        """Consume this render's upstream gradients once, after backward and before densification."""
        if self._applied:
            return
        self._applied = True
        geometry, colors = self._pending_geometry, self._pending_colors
        self._pending_geometry = self._pending_colors = None
        # Reject a direct parameter loss before either kernel can change the model.
        if any(p.grad is not None for _, group in self.groups.values() for p in group["params"]):
            raise RuntimeError("fused_backward_adam received an additional raw parameter gradient. "
                               "Use ordinary LiteGSAdam for parameter regularizers.")
        if self._block_sh is not None and colors is not None:
            param = colors[3][1]
            current = self.groups["shs_rest"][1]["params"][0]
            if current is not param or getattr(param, "_block32_sh", None) is not self._block_sh:
                raise RuntimeError("SH rows were replaced or materialized between forward and fused Adam. "
                                   "Access dense high-order SH after the pending update.")
        if geometry is not None and self.recompute_geometry and self._geometry_versions != tuple(
                p._version for p in geometry[0][12:]):
            raise RuntimeError("Raw geometry changed before the recomputed fused Adam backward")
        if self.native_rgb and geometry is not None and colors is not None and self._apply_native_rgb(geometry, colors):
            return
        if self.density is not None:
            raise RuntimeError("PX2 density statistics require native RGB Adam")
        if self.sh_direction_grad and colors is not None and colors[-1]>0 and colors[1].requires_grad:
            if geometry is None:
                raise RuntimeError("SH direction gradients require a pending fused projection backward")
            # Read the old SH coefficients before either geometry or color parameters change.
            geometry_binding = self._geometry_binding(*geometry, pending_direction=True)
            color_binding = (None if self._block_sh is not None
                             else self._bind(self.colors, colors[3], (True, True)))
            direction = self._step_colors(*colors, binding=color_binding)
            saved, spec, state, upstream, d_opacity, d_scale = geometry
            upstream = list(upstream)
            upstream[4] = direction if upstream[4] is None else upstream[4] + direction.reshape_as(upstream[4])
            self._step_geometry(saved, spec, state, upstream, d_opacity, d_scale, binding=geometry_binding)
        else:
            if geometry is not None:
                self._step_geometry(*geometry)
            if colors is not None:
                self._step_colors(*colors)

    def _apply_native_rgb(self, geometry, colors):
        saved, spec, state, upstream, d_opacity, d_scale = geometry
        ids, dirs, gate, params, grad, degree = colors
        if (not self.recompute_geometry or not self.selective_adam or not self.sh_direction_grad
                or not dirs.requires_grad or saved[0] is not ids
                or spec[-1] != 0 or state or saved[11] is not None or d_scale is not None or d_opacity is None
                or upstream[1] is None or upstream[3] is None
                or any(g is not None for i,g in enumerate(upstream) if i not in (1,3))):
            return False
        packed = self._block_sh is not None
        if packed:
            groups, written = self._bind(self.geometry + self.colors[:1], (*saved[12:], params[0]),
                                         (True,) * 5, native=True)
            extension = rgb_training_extension(gpu_cc(ids.device), self.tile, self.bucket_forward_strips,
                                               block32_sh=True)
        else:
            groups, written = self._bind(self.geometry + self.colors, (*saved[12:], *params), (True,) * 6, native=True)
            extension = rgb_training_extension(gpu_cc(ids.device), self.tile, self.bucket_forward_strips)
        saved_inputs = [saved[3], saved[4], saved[6], saved[7], saved[8], saved[9], saved[10], *saved[12:]]
        grad_inputs = [upstream[1].contiguous(), upstream[3].contiguous(), d_opacity.contiguous()]
        color_inputs = [ids, dirs, gate, grad.contiguous()]
        if packed:
            block = self._block_sh
            seed = (block.state.get("sh32_seed", 0) + 1) & 0xffffffff
            group = self.groups["shs_rest"][1]
            extension.adam(saved_inputs, color_inputs, grad_inputs, groups, (block.values, block.moments),
                           (group["lr"], *group["betas"], group["eps"], seed), degree, block.capacity,
                           *spec[:4], *(self.density or (None, None)))
            if len(ids):
                block.state["sh32_seed"] = seed
                written.append(params[1])
        else:
            launch = extension.adam if self.density is None else extension.adam_density
            launch(saved_inputs, color_inputs, grad_inputs, groups, degree, *spec[:4], *(self.density or ()))
        self.density = None
        if len(ids):
            torch.autograd.graph.increment_version(written)
            self._record_bounds_update(saved[12:], ids, (True, True))
        return True

    def _bind(self, names, params, active, *, native=False):
        groups = [] if native else (AdamGroup * len(names))()
        written = []
        for i, (name, param, needed) in enumerate(zip(names, params, active)):
            if not needed:
                continue
            opt, group = self.groups[name]
            if len(group["params"]) != 1 or group["params"][0] is not param or not param.requires_grad:
                raise RuntimeError(f"Expected the current trainable {name} parameter")
            state = opt.row_state(param)
            first, second = state["exp_avg"], state["exp_avg_sq"]
            tensors = (param, first, second)
            settings = (group["lr"], *group["betas"], group["eps"])
            if native:
                seed = (rounding_seed(state, name, group.get("rounding_stream", "group"))
                        if first.dtype == torch.bfloat16 or param.dtype == torch.bfloat16 else 0)
                groups.append((*tensors, *settings, seed))
                if param.numel():
                    written.extend(tensors)
                continue
            fmt = moment_format(param, first, second)
            if name != "shs_rest" and (fmt >= 2 or param.dtype != torch.float32):
                raise ValueError(f"Unsupported compressed Adam layout for {name}")
            if name == "shs_dc" and fmt != 0:
                raise ValueError("SH DC uses FP32 Adam moments")
            seed = rounding_seed(state, name, group.get("rounding_stream", "group")) if fmt or param.dtype == torch.bfloat16 else 0
            groups[i] = AdamGroup(*map(pointer, tensors), *settings, fmt, param.dtype == torch.bfloat16, seed)
            if param.numel():
                written.extend(tensors)
        return groups, written

    def _step_colors(self, ids, dirs, gate, params, grad, degree, binding=None):
        if self._block_sh is not None:
            groups, written = self._bind(("shs_dc",), params[:1], (True,))
            direction = torch.empty_like(dirs) if self.sh_direction_grad and degree and dirs.requires_grad else None
            if len(ids):
                group = self.groups["shs_rest"][1]
                self._block_sh.step((ids, dirs, gate, grad.contiguous(), direction), groups[0],
                                    (group["lr"], *group["betas"], group["eps"]), ids, dirs, degree, self.selective_adam)
                torch.autograd.graph.increment_version((*written, params[1]))
            return direction
        groups, written = binding if binding is not None else self._bind(self.colors, params, (True, True))
        direction_enabled = self.sh_direction_grad and degree>0 and dirs.requires_grad
        direction = torch.empty_like(dirs) if direction_enabled else None
        if len(ids):
            grad = grad.contiguous()
            with torch.cuda.device(ids.device):
                kernel = library("cluster_preprocess", gpu_cc(ids.device)).colors_adam_ex
                buffers = (P * 5)(*map(pointer, (ids, dirs, gate, grad, direction)))
                check_launch(kernel(buffers, groups, len(ids), degree, 1 + params[1].shape[1],
                                    len(dirs) if dirs.ndim == 3 else 1,
                                    torch.cuda.current_stream().cuda_stream, direction_enabled, self.selective_adam))
            torch.autograd.graph.increment_version(written)
        return direction

    def _geometry_binding(self, saved_tensors, spec, moment_state, upstream, d_opacity, d_scale, *, pending_direction=False):
        params = saved_tensors[12:]
        comp = saved_tensors[11]
        projected_grad = pending_direction or any(g is not None for g in upstream) or (comp is not None and d_opacity is not None)
        active = (projected_grad, projected_grad or d_scale is not None, projected_grad, d_opacity is not None)
        return self._bind(self.geometry, params, active)

    def _step_geometry(self, saved_tensors, spec, moment_state, upstream, d_opacity, d_scale, binding=None):
        ids, alpha, length, *saved = saved_tensors
        inputs, (radii, conic, comp), params = saved[:6], saved[6:9], saved[9:]
        projected_grad = any(g is not None for g in upstream) or (comp is not None and d_opacity is not None)
        active = (projected_grad, projected_grad or d_scale is not None, projected_grad, d_opacity is not None)
        groups, written = binding if binding is not None else self._bind(self.geometry, params, active)
        d_opacity = d_opacity.contiguous() if d_opacity is not None else None
        d_scale = d_scale.contiguous() if d_scale is not None else None
        step = ProjectionStep(groups, *map(pointer, (ids, alpha, length, None, d_opacity, d_scale)), projected_grad)
        step.selective = self.selective_adam
        if self.recompute_geometry:
            step.raw = (P * 4)(*map(pointer, params))
            step.recompute = True
        stats = _position_stats(inputs[0], moment_state, len(inputs[3])) if projected_grad else ()
        outputs = (radii, None, None, conic, None, None, None, comp, None, None)
        _run(inputs, outputs, [g.contiguous() if g is not None else None for g in upstream],
             (), stats, spec, True, step)
        if len(ids):
            torch.autograd.graph.increment_version(written)
            self._record_bounds_update(params, ids, active)

    def _record_bounds_update(self, params, ids, active):
        row_ref = ref(ids)
        for name, param, updated in zip(self.geometry[:2], params, active):
            if updated:
                self.bounds_updates[name] = (ref(param), param._version - 1, param._version, row_ref)


@lru_cache(maxsize=8)
def _projection_reader(device, stream, opacity_aware_radius, cluster):
    module = _extension(gpu_cc(device), opacity_aware_radius, cluster)
    reader = module.ProjectionCountReader()
    return module, reader


def prepare_cached_projection(bounds, pre, raw, updates):
    """Bind the current cluster cache, camera and count reader for native submission."""
    means, scales = raw[:2]
    view, K, _, center = pre
    if not bounds.cached or not bounds.n or not bounds.matches(means, scales):
        raise ValueError("Cached projection requires matching cluster bounds on the current stream")
    if getattr(bounds, "_pending_projection_reader", None) is None:
        bounds._pending_projection_reader = _projection_reader(
            means.device, bounds.stream, bounds.opacity_aware_radius, bounds.size)
    dirty, refresh_count = bounds._refresh_range((means, scales), (means._version, scales._version), updates)
    camera = view.contiguous(), K.contiguous(), center.contiguous()
    cached = bounds.endpoints, bounds.max_scales, bounds.visible, bounds.counts, bounds.selected, bounds.count
    # The CUDA submission replaces selected clusters even if a later stage fails.
    bounds.versions = bounds.last_rows = None
    return camera, cached, dirty is not None, refresh_count


def project_pending_rgb(ctx, bounds, pre, raw, adam, spec, tile, updates, *, onesweep=False,
                        compact_box_mult=1., compensate=False, compensate_grad=True, interleave=False):
    """Run the direct RGB projection with device-side candidate row counts."""
    w, h, eps, clip, _ = spec
    if bounds.cached and adam.block32_sh:
        camera, cached, dirty, refresh_count = prepare_cached_projection(bounds, pre, raw, updates)
        module, reader = bounds._pending_projection_reader
        view, K, center = camera
        result = module.project_cached(raw, camera, cached, tile_shape(tile), bounds.size, refresh_count,
                                       w, h, eps, clip, compact_box_mult, dirty, onesweep, compensate,
                                       compensate_grad, interleave, reader)
    else:
        view, K, _, center = pre
        view, K, center = view.contiguous(), K.contiguous(), center.contiguous()
        clusters, count = bounds.visible_rows(pre, raw[0], raw[1], eps, updates, pending=True)
        result = _extension(gpu_cc(raw[0].device), bounds.opacity_aware_radius).project_pending(
            raw, view, K, center, clusters, count, bounds.size, w, h, eps, clip, tile_shape(tile),
            onesweep, compact_box_mult, compensate, compensate_grad, interleave)
    ids, scales, radii, xy, z, conic, dirs, opacity, *tail = result
    *isects, compensation = tail
    if adam.block32_sh:
        ids._physical_block32 = bounds.size % 32 == 0
    bounds.commit_pending_projection(raw, ids)
    empty = scales.new_empty(0)
    ctx.spec, ctx.adam = spec, adam
    ctx.position_moment_state = {}
    xy.position_moment_state = ctx.position_moment_state
    ctx.save_for_backward(ids, empty, empty, scales, scales, empty, view, K, center, radii, conic, compensation, *raw)
    return ids, (radii,xy,z,conic,dirs,None,None,compensation,None,None,opacity,scales,*isects)


class _ProjectAdam(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ids, means, log_scales, quats, logits, view, K, center, spec, compensate, adam,
                chained_isect, tile_size, sort, isect_sort, opacity_aware_radius=False, omit_keys=False,
                compact_box_mult=1., compensate_grad=True):
        ctx.set_materialize_grads(False)
        raw = means, log_scales, quats, logits
        if adam.fused_gather:
            if not all(t.is_contiguous() for t in raw):
                raise ValueError("Fused projection gathering requires contiguous raw Gaussian parameters")
            scales = log_scales.new_empty((len(ids),3))
            if adam.recompute_geometry:
                # Only activated scales are consumed by the renderer. The other
                # activated rows are recomputed from the saved raw parameters.
                pos = scales
                rot, alpha, length = (means.new_empty(0) for _ in range(3))
            else:
                pos, rot, alpha = (t.new_empty((len(ids), *t.shape[1:])) for t in (means, quats, logits))
                length = pos.new_empty(len(ids))
        else:
            (pos, scales, rot, alpha), length = _gather_geometry(ids, raw)
        inputs = pos, scales, rot, view, K, center
        outputs = _outputs(pos, spec[-1], compensate, len(view))
        opacity = pos.new_empty((len(view), len(ids)))
        if chained_isect is None:
            step = ProjectionStep(ids=pointer(ids), alpha=pointer(alpha), opacity=pointer(opacity))
            if adam.fused_gather:
                step.length = pointer(length)
                step.raw = (P * 4)(*map(pointer, raw))
                step.recompute = adam.recompute_geometry
            _run(inputs, outputs, (), (), (), spec, False, step, sort=sort, opacity_aware_radius=opacity_aware_radius)
            intersections = ()
        else:
            intersections = project_encode(inputs, outputs, spec, chained_isect, tile_size, alpha, opacity,
                                           sort=sort, isect_sort=isect_sort,
                                           raw=raw if adam.fused_gather else None, ids=ids, lengths=length,
                                           recompute=adam.recompute_geometry, fuse_count=adam.fuse_tile_count,
                                           opacity_aware_radius=opacity_aware_radius, omit_keys=omit_keys, compact_box_mult=compact_box_mult)
        ctx.spec, ctx.adam = spec, adam
        radii, xy, _, conic, _, _, _, comp = outputs[:8]
        ctx.save_for_backward(ids, alpha, length, *inputs, radii, conic, comp if compensate_grad else None, *raw)
        ctx.position_moment_state = {}
        xy.position_moment_state = ctx.position_moment_state
        return *outputs, opacity, scales, *intersections

    @staticmethod
    def backward(ctx, *grads):
        ctx.adam._queue_geometry(ctx, grads[:10], *grads[10:12])
        return (None,) * len(ctx.needs_input_grad)


def project_adam(pre, ids, means, scales, rotations, opacities, adam, *, eps, radius_clip,
                 compensate=False, planes=False, normals=False, legacy=False, isect_tile_size=None,
                 chained_isect=None, sort_direction=None, sort_keys=None, isect_sort="pairs",
                 opacity_aware_radius=False, omit_keys=False, compact_box_mult=1.):
    """Gather raw rows, project and return the opacity consumed by tile encoding and blending.

    With omit_keys, chained intersections return an empty int64 tensor in the keys slot.
    """
    if pre[0].shape[:1] != (1,):
        raise ValueError("Use lite_raster.multi.project_adam for a batch of cameras")
    full, plane, normal, opacity, scales_out, *tail = project_adam_batch(
        pre, ids, means, scales, rotations, opacities, adam, eps=eps, radius_clip=radius_clip,
        compensate=compensate, planes=planes, normals=normals, legacy=legacy,
        isect_tile_size=isect_tile_size, chained_isect=chained_isect, sort_direction=sort_direction,
        sort_keys=sort_keys, isect_sort=isect_sort, opacity_aware_radius=opacity_aware_radius, omit_keys=omit_keys,
        compact_box_mult=compact_box_mult)
    return (full, plane.squeeze(0) if plane is not None else None, normal.squeeze(0) if normal is not None else None,
            opacity.squeeze(0), scales_out, *tail)


def project_adam_batch(pre, ids, means, scales, rotations, opacities, adam, *, eps, radius_clip,
                       compensate=False, planes=False, normals=False, legacy=False, isect_tile_size=None,
                       chained_isect=None, sort_direction=None, sort_keys=None, isect_sort="pairs",
                       opacity_aware_radius=False, omit_keys=False, compact_box_mult=1.):
    """Batched projection with the same intersection return contract as project_adam."""
    _check_rows(ids, means)
    view, K, (w, h), center = pre
    n = len(means)
    b = len(view)
    check_batch(b, len(ids))
    if min(w, h) <= 0 or max(w, h) >= 2**31:
        raise ValueError("Invalid image dimensions")
    inputs = means, scales, rotations, opacities, view, K, center
    shapes = ((n, 3), (n, 3), (n, 4), (n, 1), (b, 4, 4), (b, 3, 3), (b, 3))
    if any(t.shape != shape or t.dtype != torch.float32 or t.device != means.device for t, shape in zip(inputs, shapes)):
        raise ValueError("Expected FP32 vanilla Gaussians and batched pinhole cameras")
    if legacy and (planes or normals):
        raise ValueError("Select basic normals or RaDe geometry")
    mode = int(planes) | (int(normals) << 1) | (int(legacy) << 2)
    if chained_isect is None and isect_tile_size is not None:
        chained_isect = "precise"
    if omit_keys and chained_isect is None:
        raise ValueError("Omitting keys requires chained intersection encoding")
    tile_size = 16 if isect_tile_size is None else isect_tile_size
    sort = _sort_buffers(sort_direction, sort_keys, means, b, len(ids))
    result = _ProjectAdam.apply(ids, *inputs[:4], *(t.detach().contiguous() for t in inputs[4:]),
                                (w, h, eps, radius_clip, mode), compensate, adam, chained_isect, tile_size, sort, isect_sort,
                                opacity_aware_radius, omit_keys, compact_box_mult)
    if chained_isect is not None:
        return result[:8], *result[8:12], result[12:]
    return result[:8], *result[8:]
