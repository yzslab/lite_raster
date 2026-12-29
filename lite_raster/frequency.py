"""Optional PX2 frequency observer using the shared native sampling code."""

import ctypes as ct
from functools import lru_cache

import torch

from ._rgb._toolchain import compiled_path
from .backend import check_launch, gpu_cc, pointer

P = ct.c_void_p
_SPLAT_BYTES = 32


class Inputs(ct.Structure):
    _fields_ = [(name, P) for name in (
        "ids", "xy", "conic", "depth", "gradient", "view", "intrinsics",
        "scales", "rotations", "opacity", "inverse_scale", "hit", "pixel_gradient",
    )] + [("maps", P * 4), ("model_rows", ct.c_int64)]


class Outputs(ct.Structure):
    _fields_ = [(name, P) for name in (
        "views", "high", "low", "eta", "probe_seen", "probe_high", "probe_loss", "visible", "splats",
    )]


@lru_cache(None)
def library(cc):
    func = ct.CDLL(str(compiled_path("eager_frequency", cc))).eager_observe_frequency
    func.argtypes = [ct.POINTER(Inputs), ct.POINTER(Outputs), *([ct.c_int] * 5),
                     ct.c_uint, *([ct.c_float] * 5), P]
    func.restype = ct.c_int
    return func


def observe_frequency(ids, xy, conic, depth, gradient, views, intrinsics, scales, rotations, opacity,
                      frequency_inputs, statistics, maps, size, *, step, seed, gradient_threshold,
                      opacity_threshold, eta_high, eta_low, probe_radius):
    """Accumulate frequency and probe statistics for up to four same-size PX2 views.

    ids must be the unique model rows returned by the projection. Out-of-range
    rows are ignored. The observation consumes the PX2 hit buffer in-place.
    """
    hit, pixel_gradient, inverse_scale = frequency_inputs
    width, height = size
    cameras, rows = hit.shape
    if (len(maps) != cameras or not 1 <= cameras <= 4 or ids.shape != (rows,)
            or not ids.is_cuda or ids.dtype not in (torch.int32, torch.int64)
            or not rows <= len(scales) < 2**31 or min(width, height) < 1):
        raise ValueError("Incompatible PX2 frequency camera batch")
    if any(m is None or m.shape != (height, width) or m.dtype != torch.float16 or m.device != ids.device
           or not m.is_contiguous() for m in maps):
        raise ValueError("Missing contiguous half-precision target frequency maps")
    ids = ids.long().contiguous()
    if xy.ndim == 2 and cameras == 1:
        xy, gradient = xy.unsqueeze(0), gradient.unsqueeze(0)
    tensors = (ids, xy.contiguous(), conic.contiguous(), depth.contiguous(), gradient.contiguous(),
               views.contiguous(), intrinsics.contiguous(), scales, rotations, opacity,
               inverse_scale, hit, pixel_gradient)
    n = len(scales)
    shapes = ((rows,), (cameras, rows, 2), (cameras, rows, 3), (cameras, rows),
              (cameras, rows, 2), (cameras, 4, 4), (cameras, 3, 3), (n, 3), (n, 4), (n, 1),
              (), (cameras, rows), (cameras, 3, (height + 1) // 2, width, 2))
    dtypes = (torch.int64, *([torch.float32] * 11), torch.float16)
    if any(t.shape != shape or t.dtype != dtype or t.device != ids.device or not t.is_contiguous()
           for t, shape, dtype in zip(tensors, shapes, dtypes, strict=True)):
        raise ValueError("Invalid batched PX2 frequency input layout")
    shapes = ((n,), (n,), (n,), (n, 3), (n, 27), (n, 27), (n, 27))
    dtypes = (torch.float32, torch.float32, torch.float32, torch.float32, torch.int16, torch.int16, torch.float32)
    if any(t.shape != shape or t.dtype != dtype or t.device != ids.device or not t.is_contiguous()
           for t, shape, dtype in zip(statistics, shapes, dtypes, strict=True)):
        raise ValueError("Invalid model frequency statistics layout")
    scratch = ids.new_empty((cameras, rows, _SPLAT_BYTES), dtype=torch.uint8)
    mask = ids.new_empty(rows, dtype=torch.uint8)
    params = Inputs(*map(pointer, tensors), (P * 4)(*map(pointer, maps)), n)
    result = Outputs(*map(pointer, (*statistics, mask, scratch)))
    with torch.cuda.device(ids.device):
        call = library(gpu_cc(ids.device))
        check_launch(call(ct.byref(params), ct.byref(result), rows, cameras, width, height,
                          step, seed & 0xffffffff, gradient_threshold, opacity_threshold,
                          eta_high, eta_low, probe_radius, torch.cuda.current_stream().cuda_stream))
