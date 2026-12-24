"""Host extension for submitting the existing projection and tile kernels in one call."""
import functools

from ._native import host_extension
from ._tile import tile_shape
from ._toolchain import compiled_path
from .backend import gpu_cc
from .intersections import _opacity


@functools.lru_cache(None)
def _extension(cc, opacity_aware_radius=False):
    projection = compiled_path("fused_projection", cc, variant=("opacity_aware",) if opacity_aware_radius else ())
    intersections = compiled_path("intersections", cc)
    return host_extension("project_encode", cc, (projection, intersections),
                          ("projection_api.h", "packed_sort_host.h", "two_stage_sort_host.h"))


def sort_option(implementation):
    try:
        return ("pairs", "packed", "two_stage", "auto").index(implementation)
    except ValueError:
        raise ValueError("isect_sort must be 'pairs', 'packed', 'two_stage' or 'auto'") from None


def project_encode(inputs, outputs, spec, kind, tile, alpha, adam_opacity=None, *, sort=(None, None),
                   isect_sort="pairs", raw=None, ids=None, lengths=None, recompute=False, fuse_count=False,
                   opacity_aware_radius=False, omit_keys=False):
    if kind not in ("precise", "bbox"):
        raise ValueError("chained_isect must be 'precise' or 'bbox'")
    if kind == "precise" and adam_opacity is None:
        if alpha is None:
            raise ValueError("Precise chained tile encoding requires activated isect_opacities")
        alpha = _opacity(alpha, inputs[0], len(inputs[0]), len(inputs[3]))
    if omit_keys and (isect_sort != "auto" or raw is None):
        raise ValueError("Omitting unused keys requires fused raw projection and automatic sorting")
    module = _extension(gpu_cc(inputs[0].device), opacity_aware_radius)
    launch = module.precise if kind == "precise" else module.bbox
    return launch(inputs, outputs, alpha, adam_opacity, *sort, *spec, tile_shape(tile), 4 if omit_keys else sort_option(isect_sort),
                  raw, ids, lengths, recompute, fuse_count)
