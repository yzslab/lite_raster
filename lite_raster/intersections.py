"""Camera-major tile lists with a 64-bit tile and depth sort key."""
import ctypes as ct

import torch

from ._batch import check_batch
from ._tile import tile_shape
from .backend import TilePairs, check_launch, gpu_cc, library, pointer

_INT_MAX = 2**31 - 1


def _grid(image_size, tile_size, n):
    w, h = image_size
    tile_w, tile_h = tile_shape(tile_size)
    if min(w, h) <= 0 or max(w, h, n) > _INT_MAX:
        raise ValueError("Expected positive int32 image and tile dimensions and an int32 Gaussian count")
    width, height = (w-1)//tile_w+1, (h-1)//tile_h+1
    if width * height > _INT_MAX:
        raise OverflowError("Tile IDs exceed the int32 renderer layout")
    return (tile_w, tile_h), width, height


def _opacity(tensor, reference, n, b=1):
    if (tensor.device != reference.device or tensor.dtype != torch.float32 or
            tensor.shape not in ((n,), (1, n), (n, 1), (b, n))):
        raise ValueError("Expected one FP32 opacity per projected Gaussian on the projection device")
    if tensor.shape != (b, n):
        tensor = tensor.reshape(1, n).expand(b, n)
    return tensor.detach().contiguous()


def _sorted_list(counts, keys, ids, grid):
    b = counts.shape[0]
    _, width, height = grid
    lib = library("intersections", gpu_cc(counts.device))
    stream = torch.cuda.current_stream(counts.device).cuda_stream
    n = keys.numel()
    if n:
        alt_keys, alt_ids = torch.empty_like(keys), torch.empty_like(ids)
        size, selected = ct.c_size_t(), ct.c_int()
        args = (ct.byref(size), *map(pointer, (keys, alt_keys, ids, alt_ids)), n,
                32 + (b * width * height - 1).bit_length(), ct.byref(selected), stream)
        check_launch(lib.sort_pairs(None, *args))
        scratch = counts.new_empty(size.value, dtype=torch.uint8)
        check_launch(lib.sort_pairs(pointer(scratch), *args))
        if selected.value:
            keys, ids = alt_keys, alt_ids
    offsets = counts.new_empty((b, height, width))
    check_launch(lib.encode_offsets(pointer(keys), n, pointer(offsets), b*width*height, stream))
    return counts, keys, ids, offsets


def _buffers(counts, capacity):
    return counts.new_empty(capacity, dtype=torch.int64), counts.new_empty(capacity)


def _check_sort_keys(keys, reference, b, n):
    if (keys is None or keys.shape != (b, n) or keys.dtype != torch.int32
            or keys.device != reference.device or not keys.is_contiguous()):
        raise ValueError("Expected contiguous int32 sort_keys [B,N] on the projection device")


def _encode(pre, projection, opacity, tile_size, precise, sort_keys, isect_sort):
    radii, xy, z, conics = projection[:4]
    if radii.ndim != 2:
        raise ValueError("Expected radii [B,N]")
    b, n = radii.shape
    check_batch(b, n)
    grid = _grid(pre[2], tile_size, n)
    if b * grid[1] * grid[2] > _INT_MAX:
        raise OverflowError("Batched tile IDs exceed int32")
    if not radii.is_cuda or radii.dtype != torch.int32:
        raise ValueError("Expected dense int32 CUDA radii [B,N]")
    floats = [(xy, (b, n, 2)), (z, (b, n))]
    if precise:
        floats.append((conics, (b, n, 3)))
        opacity = _opacity(opacity, radii, n, b)
    if any(t.shape != shape or t.dtype != torch.float32 or t.device != radii.device for t, shape in floats):
        raise ValueError("Expected dense FP32 camera projection tensors on the radii device")
    if sort_keys is not None:
        _check_sort_keys(sort_keys, radii, b, n)
    inputs = [t.contiguous() for t in (xy, radii, z)]
    conics = conics.contiguous() if precise else None
    if isect_sort != "pairs":
        from ._chained import _extension, sort_option
        return _extension(gpu_cc(radii.device)).binning(inputs[1], inputs[0], inputs[2], conics,
                                                        opacity if precise else None, sort_keys,
                                                        *pre[2], grid[0], sort_option(isect_sort))
    with torch.cuda.device(radii.device):
        counts = torch.empty_like(radii, memory_format=torch.contiguous_format)
        keys, ids = _buffers(counts, 0)
        if n:
            lib = library("intersections", gpu_cc(radii.device))
            stream = torch.cuda.current_stream().cuda_stream
            args = (b*n, *map(pointer, inputs), pointer(conics))
            pairs = TilePairs(pointer(opacity), pointer(counts), None, None, *grid[0], *grid[1:], n, pointer(sort_keys), 1.)
            check_launch(lib.intersect_tiles(ct.byref(pairs), *args, None, stream))
            ends = counts.reshape(-1).cumsum(0, dtype=torch.int64)
            length = int(ends[-1].item())
            if length > _INT_MAX:
                raise OverflowError("Tile intersections exceed the renderer's int32 offsets")
            if length:
                keys, ids = _buffers(counts, length)
                pairs.keys, pairs.ids = pointer(keys), pointer(ids)
                check_launch(lib.intersect_tiles(ct.byref(pairs), *args, pointer(ends), stream))
        return _sorted_list(counts, keys, ids, grid)


def isect_encode_precise(preprocessed_camera, projection_results, opacities, tile_size=16, *, sort_keys=None,
                         isect_sort="pairs"):
    """Encode ellipse–tile intersections using effective opacity and optional projection sort_keys."""
    return _encode(preprocessed_camera, projection_results, opacities, tile_size, True, sort_keys, isect_sort)


def isect_encode(preprocessed_camera, projection_results, opacities=None, tile_size=16, *, sort_keys=None,
                 isect_sort="pairs"):
    """Encode radius bounding boxes using center depth or optional projection sort_keys."""
    return _encode(preprocessed_camera, projection_results, None, tile_size, False, sort_keys, isect_sort)
