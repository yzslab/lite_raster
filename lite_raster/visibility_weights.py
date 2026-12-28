"""Batched FP32 visibility weighting for Gaussian importance scoring."""

import torch

from ._batch import check_batch
from ._tile import raster_tile_shape
from .backend import check_launch, gpu_cc, library, pointer


@torch.no_grad()
def rasterize_to_vis_aware_weights(means2d, conics, opacities, image_width, image_height, tile_size,
                                   isect_offsets, flatten_ids, pixel_weights, masks=None, *, return_hits=True):
    """Sum pixel weights times alpha compositing visibility into each [B, N] row.

    Projections and the [B, H, W] weights are dense FP32 CUDA tensors. Opacity
    may be shared across views as [N] or specified as [B, N]. Pass the encoder's
    sorted camera-major offsets and in-range flattened B*N row IDs. The CUDA
    kernel trusts this layout and requires each tile's rows to be from its view.
    An optional boolean tile mask skips whole tiles. Zero-weight pixels still
    contribute to the optional int32 hit counts. The outputs have no gradients.
    """
    if means2d.ndim != 3 or means2d.shape[-1] != 2 or not means2d.is_cuda:
        raise ValueError("Expected dense FP32 CUDA centers [B,N,2]")
    cameras, rows = means2d.shape[:2]
    check_batch(cameras, rows)
    tile = raster_tile_shape(tile_size)
    if min(image_width, image_height) < 1 or image_width * image_height > 2**31 - 1:
        raise ValueError("Image dimensions exceed the CUDA index range")
    tile_cols = (image_width - 1) // tile[0] + 1
    tile_rows = (image_height - 1) // tile[1] + 1
    offset_shape = (cameras, tile_rows, tile_cols)
    if cameras * tile_rows * tile_cols > 2**31 - 1 or flatten_ids.numel() > 2**31 - 1:
        raise ValueError("Tile or intersection count exceeds the CUDA index range")

    shared_opacity = opacities.shape in ((rows,), (1, rows))
    tensors = (
        (means2d, (cameras, rows, 2), torch.float32),
        (conics, (cameras, rows, 3), torch.float32),
        (opacities, opacities.shape if shared_opacity else (cameras, rows), torch.float32),
        (isect_offsets, offset_shape, torch.int32),
        (flatten_ids, (flatten_ids.numel(),), torch.int32),
        (pixel_weights, (cameras, image_height, image_width), torch.float32),
    )
    if masks is not None:
        tensors += ((masks, offset_shape, torch.bool),)
    if any(t.shape != shape or t.dtype != dtype or t.device != means2d.device for t, shape, dtype in tensors):
        raise ValueError("Invalid visibility weighting tensor shape, dtype or device")

    weights = means2d.new_zeros((cameras, rows))
    hits = means2d.new_zeros((cameras, rows), dtype=torch.int32) if return_hits else None
    if flatten_ids.numel():
        if not rows:
            raise ValueError("Nonempty intersections require projected rows")
        centers = means2d.contiguous()
        if pointer(centers) % 8:
            # A contiguous view can start at an odd FP32 offset; CUDA loads float2.
            centers = centers.clone()
        inputs = (centers, conics, opacities, isect_offsets, flatten_ids, pixel_weights, masks)
        inputs = tuple(t.contiguous() if t is not None else None for t in inputs)
        with torch.cuda.device(means2d.device):
            kernel = library("visibility_weights", gpu_cc(means2d.device), tile=tile).visibility_weights
            stream = torch.cuda.current_stream().cuda_stream
            check_launch(kernel(*map(pointer, (*inputs, weights, hits)), image_width, image_height,
                                rows, cameras, tile_cols, flatten_ids.numel(), shared_opacity, stream))
    return weights, hits
