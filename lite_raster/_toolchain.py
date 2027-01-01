"""Compile one CUDA specialization into the shared on-demand cache."""
from contextlib import contextmanager, suppress
import errno
import functools
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


from ._tile import DEFAULT_TILE, tile_defines, validate_bucket_forward_strips


HERE = Path(__file__).resolve().parent / "csrc"

RASTER_LIBRARIES = ("raster", "warp_backward", "chunk_backward")
BUCKET_LIBRARIES = ("bucket_maps", "bucket_rgb")
CHUNK_MAX_TRANSMITTANCE = 1 << 11
CHUNK_BLEND_WEIGHT = 1 << 12
_LOCK_WAIT_SECONDS = 60
# Local includes that affect each translation unit. Some .cu files are included as headers.
_INCLUDES = {
    "sh_block32": ("sh_color.cu", "sh_direction.cuh", "adam.cuh", "rounding.cuh",
                   "projection_api.h", "bucket_packed.cuh", "px2_common.cuh"),
    "planar_adam_ops": ("planar_adam.cuh", "rounding.cuh"),
    "handhold_geometry_loss": (),
    "training_detail": (),
    "training_edge": (),
    "training_geometry": (),
    "training_scale": (),
    "training_stats": (),
    "plane_ncc": (),
    "visibility_weights": (),
    "stable_sampling": (),
    "raster": ("raster_args.cuh", "bucket_order.cuh"),
    "warp_backward": ("raster_args.cuh",),
    "chunk_backward": ("raster_args.cuh", "chunk_maps.cuh", "raster_replay.cuh"),
    "bucket_maps": ("raster_args.cuh", "chunk_maps.cuh", "raster_replay.cuh", "bucket_api.cuh",
                    "bucket_order.cuh", "bucket_packed.cuh", "bucket_tasks.cuh", "bucket_occupancy.cuh"),
    "bucket_rgb": ("raster_args.cuh", "bucket_api.cuh", "bucket_order.cuh", "bucket_packed.cuh",
                   "bucket_tasks.cuh", "bucket_occupancy.cuh"),
    "density_rows": (),
    "fused_projection": ("pinhole.cuh", "rade_geometry.cuh", "adam.cuh", "rounding.cuh", "projection_api.h", "tile_intersections.cuh", "smg_window.cuh", "dense_projection.cuh"),
    "dense_sh": ("sh_color.cu",),
    "intersections": ("intersections_exact.cuh", "tile_intersections.cuh", "projection_api.h", "packed_sort.cuh", "two_stage_sort.cuh", "radix_agents.cuh", "stable_tile_sort.cuh", "pending_sort.cuh"),
    "tile_loss": ("rgb_error.cuh",),
    "joint_loss": ("rgb_error.cuh",),
    "rgb_removal": ("raster_args.cuh",),
    "cluster_preprocess": ("sh_color.cu", "sh_direction.cuh", "adam.cuh", "rounding.cuh", "projection_api.h", "bucket_packed.cuh", "px2_common.cuh"),
    "cluster_bounds": ("cluster_cull.cu",),
    "cluster_bounds_cached": ("cluster_bounds.cu", "cluster_cull.cu"),
    "cluster_cull": (), "cluster_adam": ("adam.cuh", "rounding.cuh", "projection_api.h"), "sh_color": (), "depth_normal": (),
    "mcmc_perturb": (),
}


def _compiler():
    nvcc = os.environ.get("LITE_RASTER_NVCC") or shutil.which("nvcc")
    if not nvcc:
        root = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
        nvcc = str(Path(root) / "bin/nvcc")
    if not Path(nvcc).is_file():
        raise RuntimeError("Building lite_raster requires nvcc. Set CUDA_HOME or LITE_RASTER_NVCC.")
    return str(Path(nvcc).resolve())


def _glm_include():
    explicit = os.environ.get("LITE_RASTER_GLM_INCLUDE")
    root = Path(explicit) if explicit else HERE / "third_party" / "glm"
    if (root / "glm/gtc/type_ptr.hpp").is_file() and (root / "glm/detail/setup.hpp").is_file():
        return root
    if explicit:
        raise RuntimeError(f"LITE_RASTER_GLM_INCLUDE={explicit!r} must point to the directory containing glm/.")
    raise RuntimeError(
        f"GLM headers are missing from {root}. Initialize the GLM submodule with "
        "'git submodule update --init -- lite_raster/csrc/third_party/glm' from the LiteRaster checkout, "
        "or set LITE_RASTER_GLM_INCLUDE to the directory containing glm/."
    )


@functools.lru_cache(None)
def _version(compiler):
    return subprocess.check_output([compiler, "--version"])


@contextmanager
def _build_lock(target):
    """Use atomic mkdir across both NFS clients and local access on the server."""
    marker = target.with_suffix(".building")
    deadline = time.monotonic() + _LOCK_WAIT_SECONDS
    owned = False
    waiting = False
    while True:
        try:
            marker.mkdir()
            owned = True
            break
        except FileExistsError:
            if target.is_file() or time.monotonic() >= deadline:
                break
            if not waiting:
                print(f"[lite_raster] Waiting for another process to compile {target.name}...",
                      file=sys.stderr, flush=True)
                waiting = True
            time.sleep(0.2)
        except OSError:
            break
    try:
        yield
    finally:
        if owned:
            with suppress(OSError):
                marker.rmdir()


def _publish(target, command):
    if target.is_file():
        return
    with _build_lock(target):
        if target.is_file():
            return
        # Only the owner cleans this directory. Even two nodes that both believe
        # they hold the lock use separate NVCC intermediates and linker outputs.
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".build-") as directory:
            output = Path(directory) / target.name
            print(f"[lite_raster] Compiling extension {target.name} (this may take a while)...",
                  file=sys.stderr, flush=True)
            try:
                subprocess.run([*command, "-o", str(output)], check=True, env={**os.environ, "TMPDIR": directory})
            except subprocess.CalledProcessError:
                if target.is_file():
                    return
                raise
            try:
                # Same-filesystem link creates the final name only once. Losing
                # this race is a successful cache hit.
                os.link(output, target)
            except FileExistsError:
                pass
            except OSError as exc:
                if target.is_file():
                    return
                if exc.errno not in (errno.EOPNOTSUPP, errno.ENOSYS, errno.EPERM):
                    raise
                # Filesystems without hard links can atomically replace one
                # complete binary with another for the same specialization.
                os.replace(output, target)


def compiled_path(source, cc, channels=0, flags=0, variant=(), *, tile=DEFAULT_TILE, forward_strips=1):
    if source not in _INCLUDES:
        raise ValueError(f"Unknown lite_raster operation: {source}")
    if source in RASTER_LIBRARIES:
        max_flags = 2 * CHUNK_BLEND_WEIGHT if source == "chunk_backward" else CHUNK_MAX_TRANSMITTANCE
        if not 0 <= channels <= 513 or not 0 <= flags < max_flags:
            raise ValueError(f"Unsupported raster specialization: channels={channels}, flags={flags}")
    elif source in BUCKET_LIBRARIES:
        if not 0 <= channels <= 513 or not 0 <= flags < (1 << 15):
            raise ValueError(f"Unsupported bucket specialization: channels={channels}, flags={flags}")
    elif source == "training_geometry":
        if flags not in range(1, 8):
            raise ValueError("Expected a non-empty depth/derived-normal/normal bit mask")
        channels = 0
    elif source == "cluster_bounds_cached":
        if flags not in (32,64,128):
            raise ValueError("Unsupported cached cluster width")
        channels = 0
    elif source in ("joint_loss", "tile_loss"):
        if flags not in (0, 1, 2):
            raise ValueError(f"Unknown lite_raster loss mode: {flags}")
        channels = 0
    else:
        channels = flags = 0
    nvcc = _compiler()
    options = ["-std=c++17", "-O3", "--shared", "-Xcompiler", "-fPIC", "--cudart", "shared",
               "-Xlinker", "-rpath", "-Xlinker", str(Path(nvcc).parents[1] / "lib64"),
               f"-arch=sm_{cc}", f"-DCHANNELS={channels}", f"-DFLAGS={flags}"]
    if tile != DEFAULT_TILE:
        options.extend(tile_defines(tile))
    if source in BUCKET_LIBRARIES:
        validate_bucket_forward_strips(forward_strips, tile)
        if forward_strips == 4:
            options.append("-DBUCKET_FORWARD_STRIPS=4")
        size, half, compressed, *alpha = variant
        if alpha and alpha[-1] == "skip_alpha_adjoint":
            if source != "bucket_maps":
                raise ValueError("Skipping the alpha adjoint requires bucket_maps")
            alpha.pop()
            options.append("-DBUCKET_SKIP_ALPHA_ADJOINT=1")
        if alpha and alpha[-1] == "half2_conic":
            if source != "bucket_rgb" or not half:
                raise ValueError("Precomputed conics require the Half2 RGB bucket")
            alpha.pop()
            options.append("-DPACK_HALF2_CONIC=1")
        if alpha and (len(alpha) != 1 or alpha[0] not in (.99, .999)):
            raise ValueError("Unsupported bucket alpha cap")
        options += [f"-DBUCKET_SIZE={size}", f"-DHALF_MODE={5 if half else 0}",
                    f"-DHALF_CACHE={2 if compressed else 0}", "-DLOG_GRAD=1",
                    "-DFAST_RCP=1", "-DREGION_MASK=1"]
        if source == "bucket_rgb" and not half and cc >= 80 and tile == DEFAULT_TILE:
            options.append("-DWARP_GROUP=2")
        if alpha and alpha[0] != .999:
            options.append(f"-DLITE_RASTER_ALPHA_CAP={alpha[0]}f")
    elif source == "joint_loss" and variant == ("ssim3",):
        options.append("-DLITE_RASTER_SSIM3=1")
    elif source == "chunk_backward" and variant == ("reproducible",) and channels == 3 and not flags:
        options.append("-DLITE_RASTER_REPRODUCIBLE=1")
    elif variant:
        if source not in ("fused_projection", "cluster_cull", "cluster_bounds", "cluster_bounds_cached") or variant != ("opacity_aware",):
            raise ValueError(f"Unsupported specialization for {source}: {variant}")
        options.append("-DOPACITY_AWARE_RADIUS=1")
    if source == "cluster_bounds_cached":
        options += [f"-DCLUSTER_THREADS={flags}", f"-DCACHE_CLUSTER_WIDTH={flags}"]
    if source == "chunk_backward" and cc == 86 and channels == 3 and not flags and tile == DEFAULT_TILE:
        options.append("-DLITE_RASTER_CHUNK_MOMENT_MIN_BLOCKS=9")
    compiler = os.environ.get("LITE_RASTER_CXX") or os.environ.get("CXX") or os.environ.get("NVCC_CCBIN")
    if compiler:
        options += ["-ccbin", compiler]
    host = Path(compiler or "gcc")
    if host.is_dir():
        host = host / "gcc"
    digest = hashlib.sha256()
    digest.update(_version(nvcc))
    digest.update(_version(str(host)))
    if source in ("fused_projection", "intersections", "joint_loss", "plane_ncc"):
        options.append("--use_fast_math")
    if source in ("depth_normal", "handhold_geometry_loss", "training_geometry"):
        options.append("--fmad=false")
    if source in ("fused_projection", "mcmc_perturb"):
        glm = _glm_include()
        digest.update((glm / "glm/detail/setup.hpp").read_bytes())
        options += ["--expt-relaxed-constexpr", "-I" + str(glm)]
    source_file = HERE / (source + ".cu")
    for filename in (source_file.name, *_INCLUDES[source]):
        digest.update((HERE / filename).read_bytes())
    env_flags = tuple(os.environ.get(name) for name in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"))
    digest.update(repr((platform.machine(), nvcc, options, env_flags)).encode())
    cache = Path(os.getenv("LITE_RASTER_CACHE_DIR") or
                 Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "lite_raster").absolute()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"{source}_sm{cc}_{channels}_{flags}_{digest.hexdigest()[:24]}.so"
    _publish(target, [nvcc, *options, str(source_file)])
    return target
