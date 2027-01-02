"""Build the native RGB session with the validated CUDA profile."""

import hashlib
import os
import platform
import re
import subprocess
from pathlib import Path

from .._toolchain import HERE as SHARED_CSRC, _glm_include, _publish, _version


HERE = Path(__file__).resolve().parent / "csrc"
_SYSTEM_CUDA_DIR = Path("/usr/local")
_CUDA_MIN = (12, 3)
_CUDA_LIMIT = (13, 0)

_HEADERS = {
    "fast_image_io": (),
    "fast_image_loss": (),
    "intersections": (
        SHARED_CSRC / "intersections_exact.cuh",
        SHARED_CSRC / "tile_intersections.cuh",
        HERE / "projection_api.h",
        SHARED_CSRC / "packed_sort.cuh",
        SHARED_CSRC / "two_stage_sort.cuh",
        SHARED_CSRC / "quantized_sort.cuh",
        SHARED_CSRC / "radix_agents.cuh",
    ),
    "eager_frequency": (HERE / "fast_frequency_impl.cuh", HERE / "fast_session_api.h", HERE / "sh_blocks.h",
                        SHARED_CSRC / "px2_common.cuh", SHARED_CSRC / "pinhole.cuh"),
    "rgb_px2_forward": (SHARED_CSRC / "px2_common.cuh",),
    "px2_autograd_forward": (SHARED_CSRC / "px2_common.cuh",),
    "px2_autograd_backward": (SHARED_CSRC / "px2_common.cuh", SHARED_CSRC / "px2_w2.cuh"),
    "px2_bridge_io": (SHARED_CSRC / "px2_common.cuh", SHARED_CSRC / "px2_bridge.h"),
    "rgb_px2_backward": (SHARED_CSRC / "px2_common.cuh", SHARED_CSRC / "px2_w2.cuh"),
    "fast_rgb_kernels": (SHARED_CSRC / "pinhole.cuh", SHARED_CSRC / "tile_intersections.cuh") + (SHARED_CSRC / "planar_adam.cuh", SHARED_CSRC / "grouped_geometry_adam.cuh") + (SHARED_CSRC / "large_splat_walk.cuh", SHARED_CSRC / "px2_common.cuh") + tuple(
        HERE / name for name in (
            "projection_api.h",
            "fast_session_api.h", "sh_blocks.h", "fast_project_impl.cuh", "fast_clear_impl.cuh", "fast_rgb_loss_impl.cuh", "fast_joint_adam_impl.cuh", "fast_frequency_impl.cuh", "fast_workload_impl.cuh", "fast_rebind_impl.cuh",
        )
    ),
}

# Keep these definitions together with the native RGB build. The generic
# renderer and user environment do not select the old benchmark ablations.
_CUDA_OPTIONS = {
    "fast_image_io": (),
    "fast_image_loss": (),
    "eager_frequency": ("-I" + str(SHARED_CSRC),),
    "px2_autograd_forward": ("-DLITE_RASTER_PX2_AUTOGRAD",),
    "px2_autograd_backward": ("-DLITE_RASTER_PX2_AUTOGRAD", "-DLITE_PARITY_BACKWARD_SHARED_HALF_INPUTS"),
    "px2_bridge_io": ("-DLITE_RASTER_PX2_AUTOGRAD",),
    "intersections": (
        "-DLITE_PARITY_MATCH_TIE_RANK",
        "-DLITE_PARITY_TILED_SORT_HISTOGRAM",
        "-DLITE_PARITY_CACHED_TIE_KEYS",
        "-DLITE_PARITY_FUSE_RANGE_TIE_TEST",
        "-DLITE_PARITY_SORT_EPOCH_STATES",
        "-DLITE_PARITY_RESIDENT_ORDER_FREE_PASS",
        "-DLITE_PARITY_RANK_COMPACT_WORKSPACE",
        "-DLITE_PARITY_RANK_STATIC_TILE_BITS",
    ),
    "rgb_px2_forward": (
        "-DLITE_PARITY_HISTOGRAM_TILE_ORDER",
    ),
    "rgb_px2_backward": (
        "-lineinfo",
        "-DLITE_PARITY_LOG_CONIC_ADJOINT",
        "-DLITE_PARITY_BACKWARD_LAUNCH_BOUND",
        "-DLITE_PARITY_BACKWARD_BUCKET_ADDRESSES",
        "-DLITE_PARITY_BACKWARD_FIRST_PAIR_INIT",
        "-DLITE_PARITY_BACKWARD_SHARED_HALF_INPUTS",
    ),
    "fast_rgb_kernels": (
        "-lineinfo",
        "-DLITE_PARITY_ADAM_RESIDENT_BLOCKS=5",
        "-DLITE_PARITY_ADAM_B2_RESIDENT_BLOCKS=6",
        "-DLITE_PARITY_ADAM_LARGE_CARVEOUT",
        "-DLITE_PARITY_LOSS_LOOKAHEAD",
        "-DLITE_PARITY_RESIDENT_LARGE_WALK",
        "-DLITE_PARITY_SINGLE_VIEW_PACKED_PROJECT",
        "-DLITE_PARITY_PROJECT_STEP_CONTROL",
        "-DLITE_PARITY_INTERLEAVED_PROJECTION",
        "-DLITE_PARITY_AXIS_PROBE_CLEAR",
        "-DLITE_PARITY_ADAM_WARP_SH_PREFETCH_ONLY",
        "-DLITE_PARITY_ADAM_APPROX_RCP",
        "-DLITE_PARITY_CACHE_COVARIANCE_ACTIVATIONS",
    ),
}


def _cuda_release(nvcc):
    try:
        version = _version(str(nvcc))
    except (OSError, subprocess.CalledProcessError):
        return None
    release = re.search(rb"\brelease (\d+)\.(\d+)", version)
    return tuple(map(int, release.groups())) if release else None


def rgb_compiler():
    """Find an NVCC compatible with the RGB sorter's CUB 2.x interfaces."""
    explicit = os.environ.get("LITE_RASTER_NVCC")
    if explicit:
        path = Path(explicit).expanduser().resolve()
        release = _cuda_release(path)
        if release and _CUDA_MIN <= release < _CUDA_LIMIT:
            return str(path)
        version = ".".join(map(str, release)) if release else "unknown"
        raise ValueError(
            f"RGB Graph requires NVCC from CUDA 12.3–12.9. "
            f"LITE_RASTER_NVCC={explicit!r} has CUDA version {version}. "
            "Set LITE_RASTER_NVCC to a compatible bin/nvcc, preferably CUDA 12.9 or 12.8."
        )

    configured = [
        Path(os.environ[name]).expanduser() / "bin" / "nvcc"
        for name in ("CUDA_HOME", "CUDA_PATH") if os.environ.get(name)
    ]
    configured.extend(Path(directory) / "nvcc" for directory in os.get_exec_path())
    configured.append(_SYSTEM_CUDA_DIR / "cuda" / "bin" / "nvcc")

    checked = {}
    for candidate in configured:
        if not candidate.is_file():
            continue
        path = candidate.resolve()
        if path not in checked:
            checked[path] = _cuda_release(path)
        release = checked[path]
        if release and _CUDA_MIN <= release < _CUDA_LIMIT:
            return str(path)

    installed = []
    for candidate in sorted(_SYSTEM_CUDA_DIR.glob("cuda-*/bin/nvcc")):
        if not candidate.is_file():
            continue
        path = candidate.resolve()
        if path not in checked:
            checked[path] = _cuda_release(path)
        release = checked[path]
        if release and _CUDA_MIN <= release < _CUDA_LIMIT:
            installed.append((release, path))
    if installed:
        return str(max(installed)[1])

    found = ", ".join(f"{path} ({'.'.join(map(str, version)) if version else 'unknown'})"
                      for path, version in checked.items())
    raise ValueError(
        "RGB Graph requires NVCC from CUDA 12.3–12.9. "
        f"Found {found or 'no NVCC'}. "
        "Set LITE_RASTER_NVCC to a compatible bin/nvcc, preferably CUDA 12.9 or 12.8."
    )


def compiled_path(source, cc, *, nvcc=None, keep_positive_variance=False):
    nvcc = nvcc or rgb_compiler()
    options = ["-std=c++17", "-O3", "--shared", "-Xcompiler", "-fPIC", "--cudart", "shared",
               "-Xlinker", "-rpath", "-Xlinker", str(Path(nvcc).parents[1] / "lib64"),
               f"-arch=sm_{cc}", "-DCHANNELS=0", "-DFLAGS=0"]
    compiler = os.environ.get("LITE_RASTER_CXX") or os.environ.get("CXX") or os.environ.get("NVCC_CCBIN")
    if compiler:
        options += ["-ccbin", compiler]
    host = Path(compiler or "gcc")
    if host.is_dir():
        host = host / "gcc"

    digest = hashlib.sha256()
    digest.update(_version(nvcc))
    digest.update(_version(str(host)))
    if source not in ("fast_image_io", "fast_image_loss"):
        options.append("--use_fast_math")
    options.extend(_CUDA_OPTIONS[source])
    if keep_positive_variance:
        options.append("-DLITE_RASTER_KEEP_POSITIVE_VARIANCE")
    if cc != 89 and source in ("intersections", "fast_rgb_kernels", "rgb_px2_backward", "px2_autograd_backward"):
        options.append("-DLITE_RASTER_RGB_PORTABLE_GPU")
    if cc == 90 and source == "intersections":
        options.append("-DLITE_RASTER_RGB_PORTABLE_LEGACY_RANK")
    if source in ("fast_rgb_kernels", "eager_frequency"):
        glm = _glm_include()
        digest.update((glm / "glm/detail/setup.hpp").read_bytes())
        options += ["--expt-relaxed-constexpr", "-I" + str(glm)]

    names = {"px2_autograd_forward": "rgb_px2_forward", "px2_autograd_backward": "rgb_px2_backward"}
    file_name = names.get(source, source)
    source_dir = SHARED_CSRC if file_name in ("rgb_px2_forward", "rgb_px2_backward", "px2_bridge_io") else HERE
    source_file = source_dir / (file_name + ".cu")
    for path in (source_file, *_HEADERS[source]):
        digest.update(path.read_bytes())
    env_flags = tuple(os.environ.get(name) for name in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"))
    digest.update(repr((platform.machine(), nvcc, options, env_flags)).encode())
    cache = Path(os.getenv("LITE_RASTER_CACHE_DIR") or
                 Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "lite_raster").absolute()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"{source}_sm{cc}_0_0_{digest.hexdigest()[:24]}.so"
    _publish(target, [nvcc, *options, str(source_file)])
    return target
