"""Native grouped Bucket RGB render, 11x11 loss and adjoint."""

from functools import lru_cache

from ._native import host_extension
from ._toolchain import _compiler, compiled_path


@lru_cache(None)
def extension(cc, loss_mode=0):
    nvcc = _compiler()
    libraries = (compiled_path("sh_block32", cc), compiled_path("joint_loss", cc, flags=loss_mode))
    headers = ("target_prefetch.h", "bucket_api.cuh", "raster_args.cuh")
    return host_extension("bucket_staged", cc, libraries, headers, link_flags=("-ldl",), nvcc=nvcc)

