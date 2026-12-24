"""Sample the RGB error of removing each Gaussian from a LiteRaster view."""

import torch

from ._batch import broadcast, check_batch
from ._tile import raster_tile_shape
from .backend import check_launch, gpu_cc, library, pointer


@torch.no_grad()
def accumulate_rgb_removal(xy, conics, opacities, colors, offsets, ids, image, rows, scores, image_size, phase, *, tile_size=16):
    """Add removal scores for one phase of a 4×4 pixel grid into model rows."""
    w, h = image_size
    if xy.ndim not in (2, 3):
        raise ValueError("Expected xy [N,2] or [B,N,2]")
    prefix, n = xy.shape[:-2], xy.shape[-2]
    b = len(xy) if prefix else 1
    check_batch(b, n)
    if prefix:
        opacities = broadcast(opacities, b, (n,)).contiguous()
        colors = broadcast(colors, b, (n,3)).contiguous()
    tile = raster_tile_shape(tile_size)
    tiles = ((h - 1) // tile[1] + 1) * ((w - 1) // tile[0] + 1)
    if not xy.is_cuda or w <= 0 or h <= 0 or not 0 <= phase < 16:
        raise ValueError("RGB removal scores require CUDA and a valid image size and sampling phase.")
    for tensor, size, dtype in (
        (xy, (*prefix, n, 2), torch.float32), (conics, (*prefix, n, 3), torch.float32),
        (opacities, (*prefix, n), torch.float32), (colors, (*prefix, n, 3), torch.float32),
        (offsets, (b*tiles,), torch.int32), (ids, (ids.numel(),), torch.int32),
        (image, (*prefix, 3, h, w), torch.float32), (scores, (scores.numel(),), torch.float32),
    ):
        shape = (tensor.numel(),) if tensor is offsets else tensor.shape
        if shape != size or tensor.dtype != dtype or tensor.device != xy.device or not tensor.is_contiguous():
            raise ValueError(f"RGB removal inputs must be contiguous {dtype} tensors of shape {size} on {xy.device}.")
    if rows is not None:
        if rows.shape != (n,) or rows.dtype != torch.long or rows.device != xy.device or not rows.is_contiguous():
            raise ValueError("RGB removal row IDs must be contiguous CUDA int64, one per projection.")
    elif scores.numel() != n:
        raise ValueError("Dense RGB removal requires one score per projection.")
    if ids.numel() == 0:
        return
    with torch.cuda.device(xy.device):
        stream = torch.cuda.current_stream(xy.device).cuda_stream
        lib = library("rgb_removal", gpu_cc(xy.device), tile=tile)
        inputs = (xy, conics, opacities, colors, offsets, ids, image, rows, scores)
        check_launch(lib.rgb_removal(*(pointer(t) for t in inputs), w, h, ids.numel(), phase, b, n, stream))
