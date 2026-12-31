"""Persistent block-32 high-order SH and its grouped-exponent Adam state."""

import torch

from .backend import AdamGroup, P, check_launch, gpu_cc, library, pointer


class BlockSH:
    """INT8 RGB values and E4M3 RGB first moments plus a shared RGB variance root."""

    def __init__(self, param, state):
        self.shape = tuple(param.shape)
        self.state = state
        blocks = (len(param) + 31) // 32
        value_stride = ((self.capacity * 100 + 127) // 128) * 128
        moment_stride = ((self.capacity * 33 + 31) // 32) * 32
        self.values = param.new_empty((blocks, value_stride), dtype=torch.uint8)
        self.moments = param.new_empty((blocks, moment_stride), dtype=torch.int32)
        first = state.get("exp_avg")
        second = state.get("exp_avg_sq")
        if first is not None:
            first = first.float().contiguous() if first.numel() else None
        if second is not None:
            second = second.float().contiguous()
        self.convert(param, first, second, encode=True)
        # Keep the public Parameter and optimizer identities. While packed,
        # the logical tensor is just a shape- and dtype-carrying autograd leaf.
        param.data = param.new_zeros(()).expand(self.shape)
        state.pop("exp_avg", None)
        state.pop("exp_avg_sq", None)

    @property
    def capacity(self):
        return self.shape[1]

    @property
    def device(self):
        return self.values.device

    def _call(self, symbol, *args):
        with torch.cuda.device(self.device):
            func = getattr(library("sh_block32", gpu_cc(self.device)), symbol)
            check_launch(func(*args, torch.cuda.current_stream().cuda_stream))

    def convert(self, param, first, second, *, encode):
        row_second = second is not None and second.shape != self.shape
        self._call("sh32_convert", *map(pointer, (self.values, self.moments, param, first, second)),
                   self.shape[0], self.capacity, self.state.get("sh32_seed", 0),
                   encode, param.dtype == torch.bfloat16, row_second)

    def colors(self, buffers, dirs, degree, pack, code):
        packed = () if pack is None else pack[:5]
        args = (P * 12)(*map(pointer, (*buffers, *packed)))
        self._call("sh32_colors", args, pointer(self.values), dirs.shape[-2], degree, self.capacity,
                   dirs.shape[0] if dirs.ndim == 3 else 1, code)

    def gather_refinement(self, param, state, parents, child_slots):
        """Re-encode surviving SH rows and reset child moments in their new blocks."""
        if (param.device != self.device or param.shape[1:] != self.shape[1:]
                or any(t is None or t.device != self.device or t.dtype != torch.int64
                       or t.shape != (len(param),) or not t.is_contiguous() for t in (parents, child_slots))):
            raise ValueError("Packed SH refinement requires contiguous donor rows and child slots")
        updated = BlockSH.__new__(BlockSH)
        updated.shape, updated.state = tuple(param.shape), state
        blocks = (len(param) + 31) // 32
        updated.values = self.values.new_empty((blocks, self.values.shape[1]))
        updated.moments = self.moments.new_empty((blocks, self.moments.shape[1]))
        self._call("sh32_gather_refinement",
                   *map(pointer, (self.values, self.moments, updated.values, updated.moments, parents, child_slots)),
                   len(param), self.capacity, state.get("sh32_seed", 0), param.dtype == torch.bfloat16)
        return updated

    def step(self, buffers, dc, settings, ids, dirs, degree, selective):
        seed = (self.state.get("sh32_seed", 0) + 1) & 0xffffffff
        groups = (AdamGroup * 2)(dc, AdamGroup(None, None, None, *settings, 0, False, seed))
        self._call("sh32_step", (P * 5)(*map(pointer, buffers)), pointer(self.values), pointer(self.moments), groups,
                   len(ids), self.shape[0], degree, self.capacity, dirs.shape[0] if dirs.ndim == 3 else 1, selective)
        self.state["sh32_seed"] = seed


@torch.no_grad()
def pack_sh(param, state):
    packed = getattr(param, "_block32_sh", None)
    if packed is None and param.shape[1]:
        if param.dtype not in (torch.float32, torch.bfloat16) or not param.is_contiguous():
            raise ValueError("Block-32 SH requires contiguous FP32 or BF16 coefficients")
        packed = param._block32_sh = BlockSH(param, state)
    return packed


@torch.inference_mode(False)
@torch.no_grad()
def materialize_sh(param):
    """Restore the standard dense parameter and optimizer state at a public row operation."""
    packed = getattr(param, "_block32_sh", None)
    if packed is not None:
        values = torch.empty_like(param, memory_format=torch.contiguous_format)
        first = torch.empty(packed.shape, device=param.device, dtype=torch.float32)
        second = torch.empty_like(first)
        packed.convert(values, first, second, encode=False)
        param.data = values
        packed.state["exp_avg"] = first
        packed.state["exp_avg_sq"] = second
        del param._block32_sh
    return param
