"""Build and create a standalone native RGB training session."""
import functools

import torch

from .._native import host_extension
from .._vmm import library
from ..backend import gpu_cc
from ._toolchain import HERE, compiled_path, rgb_compiler


@functools.lru_cache(None)
def _extension(cc, nvcc=None, image_pipeline=False, keep_positive_variance=False):
    nvcc = nvcc or rgb_compiler()
    intersections = compiled_path("intersections", cc, nvcc=nvcc)
    fwd = compiled_path("rgb_px2_forward", cc, nvcc=nvcc)
    bwd = compiled_path("rgb_px2_backward", cc, nvcc=nvcc)
    fast = compiled_path("fast_rgb_kernels", cc, nvcc=nvcc, keep_positive_variance=keep_positive_variance)
    libraries = (intersections, fwd, bwd, fast, library(nvcc))
    headers = (
        "fast_session_api.h", "sh_blocks.h", "../../csrc/px2_common.cuh", "training_workspace.h",
        "fast_graph_runner_impl.h", "../../csrc/vmm_allocator.h",
    )
    name = "fast_session"
    if image_pipeline:
        name = "fast_session_image"
        headers += ("fast_session.cpp",)
        libraries += (
            compiled_path("fast_image_io", cc, nvcc=nvcc),
            compiled_path("fast_image_loss", cc, nvcc=nvcc),
        )
    return host_extension(
        name, cc, libraries, headers,
        defines=(
            "-DLITE_PARITY_COMPRESS_PROJECTED_GRADIENTS",
            "-DLITE_PARITY_LINEAR_STRUCTURE_RESET",
            "-DLITE_PARITY_PUBLISH_RESETS_COUNTERS",
            "-DLITE_PARITY_STABLE_PROBE_SLOTS",
            "-DLITE_PARITY_PROJECT_STEP_CONTROL",
        ),
        source_dir=HERE,
        link_flags=("-l:libcuda.so.1",),
        nvcc=nvcc,
    )


def create_session(capacity: int, max_W: int, max_H: int, init_pair_cap: int = 2097152,
                   device=None, *, image_pipeline: bool = False, max_views: int = 4, keep_positive_variance: bool = False):
    """Create a native RGB session on the current, visible CUDA device 0.

    The caller owns the training schedule and validates the workload before
    exporting. The optional image API exposes a regular FP32 render and consumes
    its FP32 adjoint. With deferred capacity checks, export is valid only after
    checking the final capacity latch.
    """
    if isinstance(device, int):
        device = torch.device("cuda", device)
    else:
        device = torch.device("cuda" if device is None else device)
    if device.type != "cuda" or device.index not in (None, 0) or torch.cuda.current_device() != 0:
        raise ValueError("FastRgbSession requires current CUDA device 0. Select the GPU with CUDA_VISIBLE_DEVICES.")
    ext = _extension(gpu_cc(0), rgb_compiler(), image_pipeline, keep_positive_variance)
    return ext.FastRgbSession(int(capacity), int(max_W), int(max_H), int(init_pair_cap), int(max_views))
