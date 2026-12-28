"""Standalone access to the Fast RGB grouped-exponent Adam moment format."""

import ctypes as ct
from dataclasses import dataclass
from math import prod, sqrt

import torch

from .backend import check_launch, gpu_cc, library, pointer


@dataclass
class PlanarMoments:
    shape: tuple
    words: torch.Tensor
    exponents: torch.Tensor

    @classmethod
    def allocate(cls, shape, device, *, initialize):
        if not shape:
            raise ValueError("Grouped moments require a row axis")
        rows, channels = shape[0], prod(shape[1:])
        if rows >= 2**31 or channels >= 2**31 or gpu_cc(device) < 80:
            raise ValueError("Grouped moments require SM80+ and dimensions in the int32 range")
        create = torch.zeros if initialize else torch.empty
        return cls(tuple(shape), create((channels, rows), device=device, dtype=torch.int16),
                   create((channels, (rows + 31) // 32), device=device, dtype=torch.int16))

    @property
    def device(self):
        return self.words.device

    @property
    def rows(self):
        return self.words.shape[1]

    @property
    def channels(self):
        return self.words.shape[0]

    def _run(self, symbol, *args):
        with torch.cuda.device(self.device):
            module = library("planar_adam_ops", gpu_cc(self.device))
            check_launch(getattr(module, symbol)(*args, torch.cuda.current_stream().cuda_stream))

    def _same_layout(self, tensor, dtype=torch.float32):
        return (tensor.shape == self.shape and tensor.device == self.device and tensor.dtype == dtype
                and tensor.is_contiguous())

    @torch.no_grad()
    def update(self, param, grad, *, lr, beta1, beta2, epsilon, step, active_rows=None,
               compact_rows=None, bias_correction=True, _aligned_rows=None):
        """Update dense or indexed rows. Internally, ClusterBounds can supply complete aligned blocks."""
        if step < 1 or lr < 0 or epsilon < 0 or not (0 <= beta1 < 1 and 0 <= beta2 < 1):
            raise ValueError("Invalid Adam step or hyperparameters")
        indexed = compact_rows is not None or _aligned_rows is not None
        grad_shape = (len(grad), *self.shape[1:]) if indexed else self.shape
        if (param.dtype not in (torch.float32, torch.bfloat16) or not self._same_layout(param, param.dtype)
                or grad.device != self.device or grad.dtype != param.dtype or grad.shape != grad_shape
                or not grad.is_contiguous()):
            raise ValueError("Adam inputs require matching contiguous CUDA FP32 or BF16 tensors")
        if (active_rows is not None and (active_rows.shape != (self.rows,) or active_rows.device != self.device
                                        or active_rows.dtype != torch.bool or not active_rows.is_contiguous())):
            raise ValueError("Active rows must be contiguous same-device bool[N]")
        if compact_rows is not None and (active_rows is not None or compact_rows.shape != (self.rows,)
                or compact_rows.device != self.device or compact_rows.dtype != torch.int32
                or not compact_rows.is_contiguous()):
            raise ValueError("Compact row lookup must be contiguous same-device int32[N]")
        if _aligned_rows is not None and (
                active_rows is not None or compact_rows is not None or _aligned_rows.ndim != 1
                or _aligned_rows.device != self.device or _aligned_rows.dtype != torch.int64
                or not _aligned_rows.is_contiguous() or len(_aligned_rows) > self.rows
                or len(grad) not in (self.rows, len(_aligned_rows))):
            raise ValueError("Aligned rows require complete contiguous 32-row groups and matching gradients")
        adjusted_lr = lr / (1. - beta1 ** step) if bias_correction else lr
        inv_root_beta2 = 1. / sqrt(1. - beta2 ** step) if bias_correction else 1.
        moments = (pointer(self.words), pointer(self.exponents), self.rows, self.channels)
        schedule = (adjusted_lr, beta1, beta2, inv_root_beta2, epsilon, ct.c_uint32(step), param.dtype == torch.bfloat16)
        if _aligned_rows is None:
            self._run("planar_adam_update", pointer(param), pointer(grad), pointer(active_rows), pointer(compact_rows),
                      *moments, len(grad), *schedule)
        else:
            self._run("planar_adam_update_aligned", pointer(param), pointer(grad), pointer(_aligned_rows),
                      *moments, len(_aligned_rows), len(grad), *schedule)
        torch.autograd.graph.increment_version(param)

    def unpack(self):
        first = torch.empty(self.shape, device=self.device, dtype=torch.float32)
        second = torch.empty_like(first)
        self._run("planar_adam_unpack", pointer(self.words), pointer(self.exponents), pointer(first), pointer(second),
                  self.rows, self.channels)
        return first, second

    @classmethod
    def from_dense(cls, first, second, step):
        moments = cls.allocate(first.shape, first.device, initialize=False)
        if not moments._same_layout(first) or not moments._same_layout(second):
            raise ValueError("Packing requires contiguous same-device FP32 first and second moments")
        moments._run("planar_adam_pack", pointer(first), pointer(second), pointer(moments.words), pointer(moments.exponents),
                     moments.rows, moments.channels, ct.c_uint32(step))
        return moments

    def remap(self, source_rows, step):
        """Gather existing row indices and initialize -1 entries with zero moments."""
        if (source_rows.ndim != 1 or source_rows.dtype != torch.int64 or source_rows.device != self.device
                or not source_rows.is_contiguous()):
            raise ValueError("Moment remapping requires contiguous same-device int64 row indices")
        destination = self.allocate((len(source_rows), *self.shape[1:]), self.device, initialize=False)
        self._run("planar_adam_remap", pointer(self.words), pointer(self.exponents), self.rows,
                  pointer(destination.words), pointer(destination.exponents), destination.rows, self.channels,
                  pointer(source_rows), ct.c_uint32(step))
        return destination
