"""Morton ordering and CUDA migration of contiguous Gaussian rows."""

from collections import defaultdict
from math import prod

import torch

from .backend import DensityTransfer, check_launch, gpu_cc, library, pointer


GROUPED_MIN_ROWS = 500_000
MAX_ROWS = (1 << 31) - 1


def _morton_keys(positions, keep=None, child=None):
    if positions.ndim != 2 or positions.shape[1] != 3 or positions.dtype != torch.float32 or not positions.is_cuda:
        raise ValueError("Morton ordering requires CUDA float32 positions of shape [N, 3]")
    kept = len(positions) if keep is None else len(keep)
    rows = kept + (len(child) if child is not None else 0)
    if rows > MAX_ROWS:
        raise ValueError("Morton input rows exceed CUDA indexing limits")
    keys = positions.new_empty(rows, dtype=torch.int64)
    if not rows:
        return keys
    state = positions.new_empty(7, dtype=torch.int32)
    lib = library("density_rows", gpu_cc(positions.device))
    with torch.cuda.device(positions.device):
        check_launch(lib.density_morton_keys(*map(pointer, (positions, keep, child)), kept, rows,
                                            pointer(state), pointer(keys), torch.cuda.current_stream().cuda_stream))
    return keys


def morton_sort_keys(positions):
    """Return sortable Morton keys with a sentinel above every finite key."""
    return _morton_keys(positions.contiguous())


def morton_order(positions):
    """Sort finite rows by their Morton key and append non-finite rows in input order."""
    return morton_sort_keys(positions).argsort(stable=True)


def morton_refinement(positions, keep, child_ids, child):
    """Map final sorted rows to donor rows and child slots without joining positions."""
    if any(ids.ndim != 1 or ids.dtype != torch.int64 or ids.device != positions.device
           for ids in (keep, child_ids)):
        raise ValueError("Morton refinement requires int64 row indices on the positions device")
    if child.shape != (len(child_ids), 3) or child.dtype != positions.dtype or child.device != positions.device:
        raise ValueError("Morton refinement requires one position for each child")
    keep, child_ids = keep.contiguous(), child_ids.contiguous()
    order = _morton_keys(positions.contiguous(), keep, child.contiguous()).argsort(stable=True)
    parents, slots = torch.empty_like(order), torch.empty_like(order)
    if order.numel():
        lib = library("density_rows", gpu_cc(positions.device))
        with torch.cuda.device(positions.device):
            check_launch(lib.density_morton_parents(*map(pointer, (keep, child_ids, order)), len(keep), len(order),
                                                    pointer(parents), pointer(slots),
                                                    torch.cuda.current_stream().cuda_stream))
    return parents, slots


def gather_density_rows(transfers, parents, slots, rows, kept):
    """Copy equal-width fields together. The caller supplies valid, disjoint destination buffers."""
    if (not parents.is_cuda or parents.ndim != 1 or parents.dtype != torch.int64 or not parents.is_contiguous()
            or not 0 <= kept <= rows <= MAX_ROWS or len(parents) != (rows if slots is not None else kept)
            or (slots is not None and (slots.shape != parents.shape or slots.device != parents.device
                                      or slots.dtype != parents.dtype or not slots.is_contiguous()))):
        raise ValueError("Invalid CUDA donor rows or child slots")
    batches = defaultdict(list)
    for old, child, result, clear_children in transfers:
        width = prod(old.shape[1:])
        if (old.device != parents.device or result.device != parents.device or old.dtype != result.dtype
                or result.shape != (rows, *old.shape[1:]) or rows * width > MAX_ROWS
                or not (old.is_contiguous() and result.is_contiguous()) or old.element_size() not in (2, 4)
                or (child is not None and (child.device != parents.device or child.dtype != old.dtype
                                          or child.shape != (rows - kept, *old.shape[1:])
                                          or not child.is_contiguous()))):
            raise ValueError("Invalid contiguous CUDA density row buffers")
        if width:
            batches[width, old.element_size()].append(DensityTransfer(*map(pointer, (old, child, result)), clear_children))
    if not rows or not batches:
        return
    max_fields = 8 if rows >= GROUPED_MIN_ROWS else 1
    lib = library("density_rows", gpu_cc(parents.device))
    with torch.cuda.device(parents.device):
        stream = torch.cuda.current_stream().cuda_stream
        for (width, size), fields in batches.items():
            for start in range(0, len(fields), max_fields):
                batch = fields[start:start + max_fields]
                descriptors = (DensityTransfer * len(batch))(*batch)
                check_launch(lib.density_gather_fields(descriptors, len(batch), pointer(parents), pointer(slots),
                                                      rows, width, size, kept, stream))
