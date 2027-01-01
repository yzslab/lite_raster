"""Native grouped RGB render, 11×11 loss and adjoint."""

from functools import lru_cache

from ._native import host_extension
from ._rgb._toolchain import compiled_path as rgb_path
from ._toolchain import _compiler, compiled_path


@lru_cache(None)
def extension(cc, loss_mode=0):
    nvcc = _compiler()
    libraries = tuple(rgb_path(name, cc, nvcc=nvcc) for name in
                      ("px2_autograd_forward", "px2_autograd_backward", "px2_bridge_io"))
    libraries += (compiled_path("sh_block32", cc), compiled_path("joint_loss", cc, flags=loss_mode))
    headers = ("target_prefetch.h", "px2_raster_host.h", "px2_bridge.h", "px2_common.cuh")
    return host_extension("px2_staged", cc, libraries, headers,
                          defines=("-DLITE_RASTER_PX2_AUTOGRAD",), nvcc=nvcc)
