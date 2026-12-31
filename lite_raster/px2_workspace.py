"""Single-stream workspace for the private gradients consumed by direct PX2 Adam."""

from functools import lru_cache
import os

import torch

from ._native import host_extension
from ._toolchain import _compiler
from ._vmm import library as vmm_library
from .backend import gpu_cc


@lru_cache(None)
def _compression(cc):
    nvcc = _compiler()
    return host_extension("px2_workspace_cuda", cc, (vmm_library(nvcc),), ("vmm_allocator.h",), nvcc=nvcc)


class GradientWorkspace:
    def __init__(self, *, compression_only=False):
        self._storage = None
        self._owner = None
        self._in_use = False
        self.growths = 0
        self.compressed = False
        self._compression_only = compression_only
        self.unavailable = False

    @property
    def capacity_bytes(self):
        return 0 if self._storage is None else self._storage.nbytes

    def _grow(self, reference, size):
        # Geometric growth limits reallocations as density and batch size change.
        capacity = 1 << max(18, (size - 1).bit_length())
        storage = None
        if os.environ.get("LITE_RASTER_DISABLE_VMM_COMPRESSION") != "1":
            storage = _compression(gpu_cc(reference.device)).allocate(reference, capacity, self._owner.cuda_stream)
        self.compressed = storage is not None
        if self._compression_only and storage is None:
            self.unavailable = True
            self._storage = None
            return False
        self._storage = storage if self.compressed else reference.new_empty(capacity)
        self.growths += 1
        return True

    def prepare(self, points):
        """Reserve exactly the current logical footprint and queue its clear before the loss."""
        if self.unavailable or self._in_use or not points.numel() or torch.cuda.is_current_stream_capturing():
            return None
        owner = torch.cuda.current_stream(points.device)
        if self._owner is None:
            self._owner = owner
        if self._owner != owner:
            return None
        self._in_use = True
        size = points.numel() // 2 * 7
        try:
            if (self._storage is None or size > self._storage.numel()) and not self._grow(points, size):
                self.release()
                return None
            return self._storage[:size].zero_()
        except torch.OutOfMemoryError:
            # Let the existing exact-sized adjoint retry after freeing the old reserve.
            self._storage = None
            self.compressed = False
            self.release()
            return None
        except BaseException:
            self.release()
            raise

    def require_owner(self):
        if torch.cuda.current_stream(self._owner.device) != self._owner:
            raise RuntimeError("PX2 private gradients must be consumed on their owner stream")

    def release(self):
        """Release after Adam reads have been queued on the owner stream."""
        self._in_use = False
