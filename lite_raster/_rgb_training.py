"""Shared host submission for the direct RGB Half2 training path."""

import functools

from ._native import host_extension
from ._toolchain import compiled_path
from ._tile import DEFAULT_TILE, tile_defines


@functools.lru_cache(None)
def extension(cc, tile=DEFAULT_TILE, forward_strips=1):
    libraries = (
        compiled_path("cluster_preprocess", cc),
        compiled_path("bucket_rgb", cc, 3, 0, (128, True, False, .99, "half2_conic"),
                      tile=tile, forward_strips=forward_strips),
        compiled_path("joint_loss", cc, flags=0),
        compiled_path("fused_projection", cc, variant=("opacity_aware",)),
    )
    defines = tile_defines(tile) if tile != DEFAULT_TILE else ()
    if forward_strips == 4:
        defines += ("-DBUCKET_FORWARD_STRIPS=4",)
    return host_extension("rgb_training", cc, libraries, ("bucket_api.cuh", "raster_args.cuh", "projection_api.h"),
                          defines)
