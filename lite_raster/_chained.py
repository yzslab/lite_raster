"""Host extension for submitting the existing projection and tile kernels in one call."""
import functools

from ._native import host_extension
from ._tile import tile_shape
from ._toolchain import compiled_path
from .backend import gpu_cc
from .intersections import _opacity


@functools.lru_cache(None)
def _extension(cc, opacity_aware_radius=False, cluster=0):
    variant = ("opacity_aware",) if opacity_aware_radius else ()
    projection = compiled_path("fused_projection", cc, variant=variant)
    intersections = compiled_path("intersections", cc)
    libraries = projection, intersections
    defines = ()
    if cluster:
        libraries += (compiled_path("cluster_bounds_cached", cc, flags=cluster, variant=variant),)
        defines = (f"-DLITE_RASTER_CACHED_CLUSTER={cluster}",)
    return host_extension("project_encode", cc, libraries,
                          ("projection_api.h", "packed_sort_host.h", "two_stage_sort_host.h",
                           "project_encode_front.h", "pending_sort_host.h"), defines)


def sort_option(implementation):
    try:
        return ("pairs", "packed", "two_stage", "auto", "onesweep").index(implementation)
    except ValueError:
        raise ValueError("isect_sort must be 'pairs', 'packed', 'two_stage', 'auto' or 'onesweep'") from None


def project_encode(inputs, outputs, spec, kind, tile, alpha, adam_opacity=None, *, sort=(None, None),
                   isect_sort="pairs", raw=None, ids=None, lengths=None, recompute=False, fuse_count=False,
                   opacity_aware_radius=False, omit_keys=False, compact_box_mult=1., reproducible=False):
    if kind not in ("precise", "bbox"):
        raise ValueError("chained_isect must be 'precise' or 'bbox'")
    if kind == "precise" and adam_opacity is None:
        if alpha is None:
            raise ValueError("Precise chained tile encoding requires activated isect_opacities")
        alpha = _opacity(alpha, inputs[0], len(inputs[0]), len(inputs[3]))
    module = _extension(gpu_cc(inputs[0].device), opacity_aware_radius)
    launch = module.precise if kind == "precise" else module.bbox
    if reproducible:
        if kind != "precise" or isect_sort != "pairs" or adam_opacity is not None or omit_keys:
            raise ValueError("Reproducible projection requires regular precise pairs encoding")
        launch = module.precise_reproducible
    return launch(inputs, outputs, alpha, adam_opacity, *sort, *spec, tile_shape(tile), sort_option(isect_sort),
                  raw, ids, lengths, recompute, fuse_count, omit_keys, compact_box_mult)
