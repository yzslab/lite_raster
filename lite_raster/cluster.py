"""Cull Morton clusters and compact differentiable Gaussian rows for dense kernels."""
import torch

from ._batch import check_batch
from .backend import check_launch, gpu_cc, library, pointer


@torch.no_grad()
def visible_rows(pre, means, scales, order, row_clusters, size, eps, *, opacity_aware_radius=False):
    """Return unique global row IDs in the original order, preserving equal-depth ties."""
    view, intrinsics, (width, height), _ = pre
    n = means.shape[0]
    b = len(view)
    check_batch(b, n)
    if n == 0:
        return order
    if not (means.is_cuda and scales.shape == means.shape == (n, 3)
            and means.dtype == scales.dtype == view.dtype == intrinsics.dtype == torch.float32
            and order.shape == row_clusters.shape == (n,) and order.dtype == torch.int64
            and row_clusters.dtype == torch.int32 and view.shape == (b, 4, 4)
            and intrinsics.shape == (b, 3, 3) and size > 0
            and all(t.device == means.device for t in (scales, order, row_clusters, view, intrinsics))):
        raise ValueError("Invalid dense cluster inputs")
    buffers = [t.contiguous() for t in (means, scales, order, view, intrinsics)]
    visible = means.new_empty((1 + (n - 1) // size,), dtype=torch.bool)
    with torch.cuda.device(means.device):
        cull = library("cluster_cull", gpu_cc(means.device),
                       variant=("opacity_aware",) if opacity_aware_radius else ()).cluster_cull
        check_launch(cull(*map(pointer, buffers), n, size, width, height, b, eps, pointer(visible),
                          torch.cuda.current_stream().cuda_stream))
    # Materializing the exact size incurs one device-to-host size synchronization.
    return visible.index_select(0, row_clusters).nonzero(as_tuple=True)[0]


class _Compact(torch.autograd.Function):
    @staticmethod
    def forward(ctx, data, ids, sparse_grad):
        ctx.shape = data.shape
        ctx.sparse_grad = sparse_grad
        ctx.save_for_backward(ids)
        return data.index_select(0, ids)

    @staticmethod
    def backward(ctx, grad):
        ids, = ctx.saved_tensors
        # IDs are unique. Scatter straight into the model gradient without atomic adds.
        if ctx.sparse_grad:
            sparse = torch.sparse_coo_tensor(ids.unsqueeze(0), grad.contiguous(), ctx.shape, is_coalesced=True)
            return sparse, None, None
        dense = grad.new_zeros(ctx.shape)
        return dense.index_copy_(0, ids, grad), None, None


def compact_rows(data, ids, sparse_grad=False):
    """Gather IDs produced by visible_rows (unique and in ascending order)."""
    if ids is None or len(ids) == len(data):
        return data
    return _Compact.apply(data, ids, sparse_grad)


class ClusterBounds:
    """Exact bounds for physical, consecutive 128-row clusters on one CUDA stream."""
    size = 128

    def __init__(self, means, scales, *, size=None, cached=False, opacity_aware_radius=False):
        import weakref
        if size is not None:
            self.size = size
        if self.size not in (32,64,128) or (self.size != 128 and not cached):
            raise ValueError("Smaller cluster widths require the cached bounds implementation")
        self.cached = cached
        self.opacity_aware_radius = opacity_aware_radius
        self.model = (weakref.ref(means), weakref.ref(scales))
        self.n = len(means)
        self.device = means.device
        self.stream = torch.cuda.current_stream(means.device).cuda_stream
        self.blocks = (self.n + self.size - 1) // self.size
        self.endpoints = means.new_empty((2 * self.blocks, 3))
        self.max_scales = torch.empty_like(self.endpoints)
        self.order = torch.arange(2 * self.blocks, device=means.device)
        self.visible = means.new_empty(self.blocks, dtype=torch.bool)
        self.selected = means.new_empty(self.blocks, dtype=torch.int32)
        self.count = means.new_empty((), dtype=torch.int32)
        self.counts = means.new_empty(((self.blocks+255)//256,), dtype=torch.int32) if cached else None
        self.versions = None
        self.last_rows = None

    def matches(self, means, scales):
        return (self.model[0]() is means and self.model[1]() is scales and self.n == len(means)
                and means.device == self.device and torch.cuda.current_stream(means.device).cuda_stream == self.stream)

    def commit_pending_projection(self, raw, ids):
        # The bounds describe the versions used for projection, before the caller
        # records any optimizer writes.
        self.versions = raw[0]._version, raw[1]._version
        self.last_rows = ids

    def _refresh_range(self, params, versions, updates):
        # Only trust a single, observed optimizer update from the cached version
        # to the current version, and only for the exact rows last selected here.
        if self.versions is None:
            return None, self.blocks
        if self.versions == versions:
            return None, 0
        for param, old, new, update in zip(params, self.versions, versions, updates):
            if old == new:
                continue
            if (update is None or update[0]() is not param or update[1:3] != (old, new)
                    or update[3]() is not self.last_rows):
                return None, self.blocks
        return self.selected, (len(self.last_rows) + self.size - 1) // self.size

    @torch.no_grad()
    def visible_rows(self, pre, means, scales, eps, updates=(None, None), *, pending=False):
        """scales are raw logs. Unrecognized changes trigger a full bounds rebuild."""
        view, intrinsics, (width, height), _ = pre
        b = len(view)
        check_batch(b, self.n)
        if (not self.matches(means, scales) or not means.is_cuda or means.shape != scales.shape
                or means.shape != (self.n, 3) or view.shape != (b, 4, 4) or intrinsics.shape != (b, 3, 3)
                or any(t.device != means.device or t.dtype != torch.float32 for t in (means, scales, view, intrinsics))):
            raise ValueError("Invalid contiguous-cluster bounds inputs")
        if self.n == 0:
            return self.order
        versions = (means._version, scales._version)
        dirty, refresh_count = self._refresh_range((means, scales), versions, updates)
        with torch.cuda.device(means.device):
            variant = ("opacity_aware",) if self.opacity_aware_radius else ()
            lib = (library("cluster_bounds_cached", gpu_cc(means.device), 0, self.size, variant) if self.cached else
                   library("cluster_bounds", gpu_cc(means.device), variant=variant))
            if refresh_count:
                positions, log_scales = means.contiguous(), scales.contiguous()
                refresh = lib.cached_refresh if self.cached else lib.refresh_bounds
                check_launch(refresh(pointer(positions), pointer(log_scales), self.n,
                                                pointer(dirty), refresh_count, pointer(self.endpoints),
                                                pointer(self.max_scales), self.stream))
            matrices = (view.contiguous(), intrinsics.contiguous())
            if self.cached:
                check_launch(lib.cached_cull(*map(pointer, (self.endpoints, self.max_scales, *matrices)),
                                             self.blocks, width, height, b, eps, pointer(self.visible),
                                             pointer(self.counts), self.stream))
                check_launch(lib.cached_select(pointer(self.visible), self.blocks, self.n, pointer(self.counts),
                                               pointer(self.selected), pointer(self.count), self.stream))
            else:
                check_launch(lib.cluster_cull(*map(pointer, (self.endpoints, self.max_scales, self.order, *matrices)),
                                              2 * self.blocks, 2, width, height, b, eps, pointer(self.visible), self.stream))
                check_launch(lib.select_blocks(pointer(self.visible), self.blocks, self.n, pointer(self.selected),
                                              pointer(self.count), self.stream))
            if pending:
                self.versions, self.last_rows = versions, None
                return self.selected, self.count
            rows = means.new_empty(int(self.count.item()), dtype=torch.long)
            check_launch(lib.expand_rows(pointer(self.selected), len(rows), pointer(rows), self.stream))
        self.versions, self.last_rows = versions, rows
        return rows
