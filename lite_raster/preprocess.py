"""FP32 operations on unique, sorted Gaussian rows produced by cluster culling."""
import torch

from ._batch import check_batch
from .backend import P, check_launch, gpu_cc, library, pointer
from .sh_color import _launch as launch_sh


def _launch(name, reference, tensors, *args):
    with torch.cuda.device(reference.device):
        kernel = getattr(library("cluster_preprocess", gpu_cc(reference.device)), name)
        buffers = (P * len(tensors))(*map(pointer, tensors))
        check_launch(kernel(buffers, *args, torch.cuda.current_stream().cuda_stream))


def _row_gradient(ids, values, shape):
    if values is not None:
        return torch.sparse_coo_tensor(ids[None], values.contiguous(), shape, is_coalesced=True)


def _check_rows(ids, reference):
    if (not reference.is_cuda or ids.device != reference.device or ids.dtype != torch.long
            or ids.ndim != 1 or not ids.is_contiguous()):
        raise ValueError("Expected contiguous int64 row IDs on the input CUDA device")


def _gather_geometry(ids, inputs):
    outputs = [t.new_empty((len(ids), *t.shape[1:])) for t in inputs]
    lengths = inputs[0].new_empty(len(ids))
    buffers = (ids, *(t.contiguous() for t in inputs), *outputs, lengths)
    _launch("geometry", inputs[0], buffers, len(ids), False)
    return outputs, lengths


class _Geometry(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ids, means, log_scales, quats, logits):
        ctx.set_materialize_grads(False)
        inputs = means, log_scales, quats, logits
        outputs, lengths = _gather_geometry(ids, inputs)
        ctx.save_for_backward(ids, *outputs[1:], lengths)
        ctx.shapes = tuple(t.shape for t in inputs)
        return tuple(outputs)

    @staticmethod
    def backward(ctx, d_means, d_scales, d_quats, d_opacities):
        ids, scales, quats, opacities, lengths = ctx.saved_tensors
        upstream = [g.contiguous() if g is not None else None for g in (d_scales, d_quats, d_opacities)]
        grads = [torch.empty_like(g) if g is not None else None for g in upstream]
        _launch("geometry", scales, (scales, quats, opacities, lengths, *upstream, *grads), len(ids), True)
        return None, *(_row_gradient(ids, g, shape) for g, shape in zip((d_means, *grads), ctx.shapes))


def compact_geometry(ids, means, log_scales, quats, logits):
    """Gather model rows and apply exp, quaternion normalization and sigmoid."""
    _check_rows(ids, means)
    n = len(means)
    for tensor, width in zip((means, log_scales, quats, logits), (3, 3, 4, 1)):
        if tensor.shape != (n, width) or tensor.device != means.device or tensor.dtype != torch.float32:
            raise ValueError("Expected FP32 means, log scales, quaternions and logits on one CUDA device")
    return _Geometry.apply(ids, means, log_scales, quats, logits)


class _IndexedSH(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ids, dirs, visible, dc, rest, degree, adam, pack):
        px2 = pack is not None and len(pack) == 6 and pack[5] == "px2"
        colors = None if px2 else torch.empty_like(dirs)
        gate = ids.new_empty(dirs.shape[:-1], dtype=torch.uint8)
        block_sh = adam.prepare_block_sh(rest, ids) if adam is not None else getattr(rest, "_block32_sh", None)
        buffers = (dirs, dc.contiguous(), rest.contiguous() if block_sh is None else None, visible, colors, gate, ids)
        cameras = len(dirs) if dirs.ndim == 3 else 1
        if block_sh is not None:
            code = 0 if pack is None else 3 if px2 else 2 if len(pack) == 6 and pack[5] else 1
            block_sh.colors(buffers, dirs, degree, pack, code)
            if pack is not None:
                torch.autograd.graph.increment_version((visible, pack[3]))
        elif pack is None:
            _launch("colors_bf16" if rest.dtype == torch.bfloat16 else "colors", dirs, buffers,
                    len(ids), degree, 1 + rest.shape[1], cameras)
        else:
            with torch.cuda.device(dirs.device):
                lib = library("cluster_preprocess", gpu_cc(dirs.device))
                if px2:
                    kernel = lib.colors_pack_px2
                else:
                    kernel = lib.colors_pack_half2 if len(pack) == 6 and pack[5] else lib.colors_pack
                args = (P * 12)(*map(pointer, (*buffers, *pack[:5])))
                check_launch(kernel(args,len(ids),degree,1+rest.shape[1],cameras,
                                    torch.cuda.current_stream().cuda_stream,rest.dtype == torch.bfloat16))
            torch.autograd.graph.increment_version((visible,pack[3]))
        ctx.adam = adam
        ctx.save_for_backward(ids, dirs, gate, *((dc, rest) if adam is not None else ()))
        ctx.dc_shape, ctx.rest_shape, ctx.degree = dc.shape, rest.shape, degree
        ctx.rest_dtype = rest.dtype
        return colors

    @staticmethod
    def backward(ctx, d_colors):
        ids, dirs, gate, *params = ctx.saved_tensors
        if ctx.adam is not None:
            ctx.adam._queue_colors(ids, dirs, gate, params, d_colors, ctx.degree)
            return (None,) * 8
        dc = dirs.new_empty((len(ids), *ctx.dc_shape[1:]))
        rest = dirs.new_empty((len(ids), *ctx.rest_shape[1:]))
        launch_sh(dirs, dc, rest, None, d_colors.contiguous(), gate, ctx.degree, rest.shape[1] + 1, False, True)
        return None, None, None, _row_gradient(ids, dc, ctx.dc_shape), _row_gradient(ids, rest.to(ctx.rest_dtype), ctx.rest_shape), None, None, None


def indexed_sh_color(ids, dirs, visible, dc, rest, degree, *, adam=None, bucket_pack=None):
    """Evaluate active SH bands directly from the original coefficient tables."""
    _check_rows(ids, dirs)
    check_batch(len(dirs) if dirs.ndim == 3 else 1, len(ids))
    if (dirs.ndim not in (2, 3) or dirs.shape[-2:] != (len(ids), 3)
            or visible.shape != dirs.shape[:-1] or visible.dtype != torch.bool or visible.device != dirs.device or dc.shape != (len(rest), 1, 3) or rest.ndim != 3
            or rest.shape[2] != 3 or degree not in range(5) or (degree + 1) ** 2 > 1 + rest.shape[1]
            or any(t.device != dirs.device or t.dtype != torch.float32 for t in (dc, dirs))
            or rest.device != dirs.device or rest.dtype not in (torch.float32, torch.bfloat16)):
        raise ValueError("Invalid indexed SH inputs")
    if adam is None or not adam.sh_direction_grad:
        dirs = dirs.detach()
    if bucket_pack is not None:
        shapes = ((*dirs.shape[:-1],2), dirs.shape, dirs.shape[:-1], (dirs.numel()//3,12), dirs.shape[:-1])
        dtypes = (torch.float32,)*4+(torch.int32,)
        if (len(bucket_pack) not in (5, 6) or (len(bucket_pack) == 6 and not isinstance(bucket_pack[5], bool))
                or any(t.shape != shape or t.device != dirs.device or t.dtype != dtype or not t.is_contiguous()
                       for t,shape,dtype in zip(bucket_pack[:5],shapes,dtypes)) or not visible.is_contiguous()):
            raise ValueError("Invalid RGB bucket packing buffers")
    return _IndexedSH.apply(ids, dirs.contiguous(), visible.contiguous(), dc, rest, degree, adam, bucket_pack)


@torch.no_grad()
def try_update_density_stats(ids, tiles, radii, grad, scale, max_radii, accumulated, counts):
    """Update supported FP32 statistics in place. False lets other renderers use their native layout."""
    if grad.ndim not in (2, 3):
        return False
    n = grad.shape[-2]
    b = len(grad) if grad.ndim == 3 else 1
    check_batch(b, n)
    if scale is not None:
        if not isinstance(scale, torch.Tensor) or scale.dtype != torch.float32 or scale.device != grad.device:
            return False
        if scale.shape in ((2,), (1, 2)):
            scale = scale.reshape(1, 2).expand(b, 2)
        elif grad.ndim == 3 and scale.shape == (b, 1, 2):
            scale = scale[:, 0]
        elif scale.shape != (b, 2):
            return False
    total = len(max_radii)
    if (not grad.is_cuda or (ids is not None and len(ids) != n) or (ids is None and total != n)
            or grad.shape[-1] != 2 or tiles.shape != grad.shape[:-1] or radii.shape != tiles.shape
            or tiles.dtype != torch.int32 or radii.dtype != torch.int32
            or max_radii.shape != (total,) or accumulated.numel() != total or counts.numel() != total
            or not all(t.is_contiguous() for t in (max_radii, accumulated, counts))
            or any(t.device != grad.device for t in (tiles, radii, max_radii, accumulated, counts))
            or any(t.dtype != torch.float32 for t in (grad, max_radii, accumulated, counts))):
        return False
    if ids is not None:
        _check_rows(ids, grad)
    buffers = (ids, tiles.contiguous(), radii.contiguous(), grad.contiguous(),
               scale.contiguous() if scale is not None else None, max_radii, accumulated, counts)
    _launch("stats", grad, buffers, n, b)
    torch.autograd.graph.increment_version((max_radii, accumulated, counts))
    return True
