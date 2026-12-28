"""Bucket replay specialization and checkpoint storage."""
import ctypes as ct
from typing import NamedTuple

import torch

from ._tile import DEFAULT_TILE, validate_bucket_forward_strips
from .backend import BucketArgs, check_launch, gpu_cc, library, pointer


class BucketOptions(NamedTuple):
    size: int = 128
    half2: bool = False
    half_cache: bool = False
    lpt: bool = True
    packed: torch.Tensor | None = None
    alpha_cap: float = .999
    forward_strips: int = 1
    packed_half2: bool = False
    vmm: bool = False

    def validate(self, tile=DEFAULT_TILE):
        if self.size not in (32, 64, 128):
            raise ValueError("bucket_size must be 32, 64 or 128")
        if self.alpha_cap not in (.99, .999):
            raise ValueError("bucket_alpha_cap must be .99 or .999")
        validate_bucket_forward_strips(self.forward_strips, tile)
        if self.packed_half2 and not self.half2:
            raise ValueError("Half2-packed coefficients require bucket_half2")


def rgb_specialization(channels, flags):
    # RGB, alpha and HIT share the fast two-pixel kernel. Other maps use the
    # full FP32 map replay, including when approximate RGB arithmetic is enabled.
    return channels == 3 and not flags & (2047 ^ (128 | 512))


def can_skip_alpha_adjoint(channels, flags):
    # RGB+expected-depth can return alpha for downstream use independently
    # of whether the loss differentiates through that image.
    return channels == 3 and bool(flags & 4) and bool(flags & 128)


def allocate(xy, ids, width, height, flags, channels, options, tile=DEFAULT_TILE):
    tile_w, tile_h = tile
    area = tile_w * tile_h
    tiles = ((width - 1) // tile_w + 1) * ((height - 1) // tile_h + 1) * (xy.shape[0] if xy.ndim == 3 else 1)
    slots = ids.numel() // options.size
    rgb = rgb_specialization(channels, flags)
    task_slots = slots + tiles
    if task_slots * 4 >= 2**31 - 512:
        raise ValueError("Bucket task table exceeds CUDA indexing limits")
    fields = 1 if channels > 8 else 1 + channels + bool(flags & 1) + bool(flags & 4) + 3 * bool(flags & 16)
    if flags & (2 | 64 | 256):
        fields += 1 + bool(flags & 2) + bool(flags & 64)
    states = torch.empty((slots, area, fields), device=xy.device,
                         dtype=torch.float16 if rgb and options.half_cache else torch.float32)
    tasks = torch.empty(task_slots, dtype=torch.int32, device=xy.device)
    packed = None
    if rgb:
        packed = options.packed if options.packed is not None else xy.new_empty((xy.numel() // 2, 12))
        if packed.shape != (xy.numel()//2,12) or packed.device != xy.device or packed.dtype != xy.dtype or not packed.is_contiguous():
            raise ValueError("Invalid prepacked RGB bucket attributes")
    order = torch.empty(tiles, dtype=torch.int32, device=xy.device) if options.lpt and tiles <= 32768 and ids.numel() >= 64*tiles else None
    exponents = torch.empty((slots,area), dtype=torch.int8, device=xy.device) if rgb and options.half_cache else None
    return states, tasks, packed, order, exponents


def launch(args, xy, channels, flags, cache, options, backward, tile=DEFAULT_TILE):
    states, tasks, packed, order, exponents = cache
    rgb = packed is not None
    rows = xy.numel() // 2 if not backward and options.packed is None else 0
    counter = torch.empty((), dtype=torch.int32, device=xy.device) if backward else None
    suffix = xy.new_empty(states.shape[:2]) if backward and channels>8 else None
    data = BucketArgs(args, pointer(states), pointer(tasks), pointer(packed), rows, pointer(order), pointer(exponents),
                      pointer(counter), pointer(suffix))
    source = "bucket_rgb" if rgb else "bucket_maps"
    if args.moments:
        flags |= 1 << 13
    if args.absgrad_candidates:
        flags |= 1 << 14
    variant = (options.size, rgb and options.half2, rgb and options.half_cache)
    if options.alpha_cap != .999:
        variant += (options.alpha_cap,)
    if rgb and options.packed_half2:
        variant += ("half2_conic",)
    if backward and can_skip_alpha_adjoint(channels, flags) and not args.upstream[1]:
        variant += ("skip_alpha_adjoint",)
    lib = library(source, gpu_cc(xy.device), channels, flags, variant, tile=tile,
                  forward_strips=options.forward_strips)
    check_launch(lib.bucket_launch(ct.byref(data), torch.cuda.current_stream().cuda_stream, backward))
