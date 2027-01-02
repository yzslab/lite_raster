"""Bucket replay specialization and checkpoint storage."""
import ctypes as ct
import threading
import weakref
from typing import NamedTuple

import torch

from ._capture_backend import fixed_pairs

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
    fixed_workspace: object = None

    def validate(self, tile=DEFAULT_TILE, *, full_maps=False):
        large = (full_maps and not self.half_cache and not self.half2 and self.forward_strips == 1
                 and self.size in (256, 512, 1024))
        if not large and self.size not in (32, 64, 128):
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


class _WorkspaceLease:
    __slots__ = ("workspace", "counter", "_released")

    def __init__(self, workspace, counter):
        self.workspace = workspace
        self.counter = counter
        self._released = False

    def __del__(self):
        self.release()

    def release(self):
        if not self._released:
            self._released = True
            self.workspace.release()


class _BucketWorkspace:
    """Single-in-flight reusable scratch storage for one (device, stream)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.in_flight = False
        self.buffers = {}
        self.counter = None

    def try_acquire(self):
        with self.lock:
            if self.in_flight:
                return False
            self.in_flight = True
            return True

    def __del__(self):
        self.release()

    def release(self):
        with self.lock:
            self.in_flight = False

    def reserve(self, key, numel, device, dtype, shape):
        buf = self.buffers.get(key)
        if buf is None or buf.dtype != dtype or buf.device != device or buf.numel() < numel:
            cap = max(numel, (buf.numel() + (buf.numel() >> 1)) if buf is not None and buf.dtype == dtype and buf.device == device else numel)
            cap = ((cap + 4095) // 4096) * 4096
            buf = torch.empty(cap, dtype=dtype, device=device)
            self.buffers[key] = buf
        return buf[:numel].view(shape)

    def get_counter(self, device):
        if self.counter is None or self.counter.device != device:
            self.counter = torch.empty((), dtype=torch.int32, device=device)
        return self.counter


_WORKSPACES = {}
_WORKSPACES_LOCK = threading.Lock()


def _get_workspace(device):
    stream = torch.cuda.current_stream(device)
    key = (device.index, stream.cuda_stream)
    with _WORKSPACES_LOCK:
        ws = _WORKSPACES.get(key)
        if ws is None:
            ws = _BucketWorkspace()
            _WORKSPACES[key] = ws
        return ws


def allocate(xy, ids, width, height, flags, channels, options, tile=DEFAULT_TILE, *, with_lease=False):
    tile_w, tile_h = tile
    area = tile_w * tile_h
    cameras = xy.shape[0] if xy.ndim == 3 else 1
    tiles = ((width - 1) // tile_w + 1) * ((height - 1) // tile_h + 1) * cameras
    slots = ids.numel() // options.size
    rgb = rgb_specialization(channels, flags)
    task_slots = slots + tiles
    if task_slots * 4 >= 2**31 - 512:
        raise ValueError("Bucket task table exceeds CUDA indexing limits")
    fields = 1 if channels > 8 else 1 + channels + bool(flags & 1) + bool(flags & 4) + 3 * bool(flags & 16)
    if flags & (2 | 64 | 256):
        fields += 1 + bool(flags & 2) + bool(flags & 64)
    state_dtype = torch.float16 if rgb and options.half_cache else torch.float32
    use_lpt = options.lpt and (rgb or cameras == 1) and tiles <= 32768 and ids.numel() >= 64 * tiles

    lease = None
    ws = None
    if with_lease and not torch.cuda.is_current_stream_capturing():
        candidate = _get_workspace(xy.device)
        if candidate.try_acquire():
            ws = candidate
            lease = _WorkspaceLease(ws, ws.get_counter(xy.device))

    try:
        if ws is not None:
            states = ws.reserve("states", slots * area * fields, xy.device, state_dtype, (slots, area, fields))
            tasks = ws.reserve("tasks", task_slots, xy.device, torch.int32, (task_slots,))
            order = ws.reserve("order", tiles, xy.device, torch.int32, (tiles,)) if use_lpt else None
            exponents = (ws.reserve("exponents", slots * area, xy.device, torch.int8, (slots, area))
                         if rgb and options.half_cache else None)
            if rgb:
                if options.packed is not None:
                    packed = options.packed
                else:
                    rows = xy.numel() // 2
                    packed = ws.reserve("packed", rows * 12, xy.device, xy.dtype, (rows, 12))
            else:
                packed = None
        else:
            states = torch.empty((slots, area, fields), device=xy.device, dtype=state_dtype)
            tasks = torch.empty(task_slots, dtype=torch.int32, device=xy.device)
            packed = (options.packed if options.packed is not None else xy.new_empty((xy.numel() // 2, 12))) if rgb else None
            order = torch.empty(tiles, dtype=torch.int32, device=xy.device) if use_lpt else None
            exponents = torch.empty((slots, area), dtype=torch.int8, device=xy.device) if rgb and options.half_cache else None
        if rgb and (packed.shape != (xy.numel() // 2, 12) or packed.device != xy.device
                    or packed.dtype != xy.dtype or not packed.is_contiguous()):
            raise ValueError("Invalid prepacked RGB bucket attributes")
    except BaseException:
        if lease is not None:
            lease.release()
        raise

    result = (states, tasks, packed, order, exponents)
    if with_lease:
        return result, lease
    return result


def launch(args, xy, channels, flags, cache, options, backward, tile=DEFAULT_TILE, *, counter=None):
    states, tasks, packed, order, exponents = cache
    rgb = packed is not None
    rows = xy.numel() // 2 if not backward and options.packed is None else 0
    if backward:
        counter = torch.empty((), dtype=torch.int32, device=xy.device) if counter is None else counter
    else:
        counter = None
    suffix = xy.new_empty(states.shape[:2]) if backward and channels > 8 else None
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
    workspace = options.fixed_workspace
    build = workspace.bucket_library if workspace is not None else library
    lib = build(source, gpu_cc(xy.device), channels, flags, variant, tile=tile,
                  forward_strips=options.forward_strips)
    check_launch(lib.bucket_launch(ct.byref(data), torch.cuda.current_stream().cuda_stream, backward))
