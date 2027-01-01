"""Load on-demand CUDA specializations and launch on the calling torch stream."""

import ctypes as ct
import functools

import torch
from ._tile import DEFAULT_TILE
from ._toolchain import HERE, RASTER_LIBRARIES, BUCKET_LIBRARIES, _compiler, compiled_path

P = ct.c_void_p


class Args(ct.Structure):
    _fields_ = [
        ("inputs", P * 11),
        ("outputs", P * 9),
        ("cache", P * 7),
        ("upstream", P * 9),
        ("grads", P * 8),
        ("absgrad", P),
        ("moments", P),
        ("absgrad_candidates", P),
        ("width", ct.c_int),
        ("height", ct.c_int),
        ("count", ct.c_int),
        ("max_transmittance", P),
        ("blend_weight", P), ("cameras", ct.c_int),
    ]


class AdamGroup(ct.Structure):
    _fields_ = [(name, P) for name in ("param", "first", "second")] + [
        (name, ct.c_float) for name in ("lr", "beta1", "beta2", "eps")] + [
        ("moment_format", ct.c_int), ("parameter_bf16", ct.c_bool), ("seed", ct.c_uint32)]


class BucketArgs(ct.Structure):
    _fields_ = [("raster", Args), ("states", P), ("tasks", P), ("packed", P),
                ("rows", ct.c_int), ("order", P), ("state_exponents", P), ("counter", P), ("wide_suffix", P)]


class DensityTransfer(ct.Structure):
    _fields_ = [("old", P), ("child", P), ("out", P), ("clear_children", ct.c_bool)]


class ProjectionWindow(ct.Structure):
    _fields_ = [(name, P) for name in ("active", "absolute", "scale", "magnitude", "views",
                                       "first", "second", "samples")] + [
        ("loss_inverse", ct.c_double), ("moment_inverse", ct.c_double),
    ]


class ProjectionStep(ct.Structure):
    _fields_ = [("groups", AdamGroup * 4)] + [
        (name, P) for name in ("ids", "alpha", "length", "opacity", "d_opacity", "d_scale")
    ] + [("geometry_grad", ct.c_bool), ("raw", P * 4), ("recompute", ct.c_bool), ("selective", ct.c_bool)]


class TilePairs(ct.Structure):
    _fields_ = [(name, P) for name in ("opacity", "counts", "keys", "ids")] + [
        (name, ct.c_int) for name in ("tile_width_px", "tile_height_px", "width", "height", "points_per_camera")] + [("sort_keys", P), ("compact_box_mult", ct.c_float)]


class ProjectionArgs(ct.Structure):
    _fields_ = [
        ("inputs", P * 6), ("outputs", P * 10), ("upstream", P * 10),
        ("grads", P * 4), ("stats", P * 4),
        ("n", ct.c_int), ("width", ct.c_int), ("height", ct.c_int),
        ("eps", ct.c_float), ("radius_clip", ct.c_float), ("cameras", ct.c_int),
        ("sort_direction", P), ("sort_keys", P), ("tile_counts", P), ("tile_width_px", ct.c_int), ("tile_height_px", ct.c_int),
        ("compact_box_mult", ct.c_float),
    ]


@functools.lru_cache(None)
def library(source, cc, channels=0, flags=0, variant=(), *, tile=DEFAULT_TILE, forward_strips=1):
    lib = ct.CDLL(str(compiled_path(source, cc, channels, flags, variant, tile=tile,
                                   forward_strips=forward_strips)))
    if source == "chunk_backward" and variant == ("reproducible",):
        lib.launch_reproducible.argtypes = [ct.POINTER(Args), P, P, P, ct.c_int, P]
    elif source in RASTER_LIBRARIES:
        lib.launch.argtypes = [ct.POINTER(Args), P, ct.c_bool]
        if source in ("raster", "chunk_backward") and channels == 3 and not flags and tile == DEFAULT_TILE:
            lib.chunk_rgb_ordered.argtypes = [ct.POINTER(Args), P, ct.c_int, P]
            if source == "raster":
                lib.chunk_rgb_tile_order.argtypes = [P, P, ct.c_int, ct.c_int, P]
    elif source in BUCKET_LIBRARIES:
        lib.bucket_launch.argtypes = [ct.POINTER(BucketArgs), P, ct.c_bool]
    elif source == "density_rows":
        lib.density_morton_keys.argtypes = lib.density_morton_parents.argtypes = [P] * 3 + [ct.c_int] * 2 + [P] * 3
        lib.density_gather_fields.argtypes = [ct.POINTER(DensityTransfer), ct.c_int, P, P] + [ct.c_int] * 4 + [P]
    elif source == "fused_projection":
        lib.projection.argtypes = [ct.POINTER(ProjectionArgs), ct.c_int, P, ct.c_bool]
        lib.projection_smg_window.argtypes = [ct.POINTER(ProjectionArgs), ct.POINTER(ProjectionWindow), P]
        lib.projection_adam.argtypes = [*lib.projection.argtypes, ct.POINTER(ProjectionStep)]
        lib.dense_projection_vjp.argtypes = [ct.POINTER(ProjectionArgs)] + [P] * 5
        lib.dense_projection_exact_vjp.argtypes = [ct.POINTER(ProjectionArgs)] + [P] * 4 + [ct.c_uint, P]
    elif source == "dense_sh":
        lib.add_sh_rest.argtypes = [ct.POINTER(P)] + [ct.c_int] * 4 + [P]
    elif source == "intersections":
        lib.intersect_tiles.argtypes = [ct.POINTER(TilePairs), ct.c_int, P, P, P, P, P, P]
        lib.sort_pairs.argtypes = [P, ct.POINTER(ct.c_size_t), P, P, P, P, ct.c_int, ct.c_int,
                                   ct.POINTER(ct.c_int), P]
        lib.encode_offsets.argtypes = [P, ct.c_int, P, ct.c_int, P]
    elif source == "handhold_geometry_loss":
        lib.handhold_pixel_loss.argtypes = [P] * 8 + [ct.c_int] + [ct.c_float] * 3 + [ct.c_bool, ct.c_bool, P]
    elif source == "plane_ncc":
        lib.fast_plane_ncc_fwd.argtypes = [
            *([P] * 13), ct.c_int, ct.c_int, ct.c_int, ct.c_int,
            ct.c_float, ct.c_float, ct.c_int, ct.c_int, ct.c_int, ct.c_int, P,
        ]
        lib.fast_plane_ncc_fwd.restype = ct.c_int
        lib.fast_plane_ncc_bwd.argtypes = [*([P] * 5), ct.c_int, ct.c_int, P]
        lib.fast_plane_ncc_bwd.restype = ct.c_int
        lib.fast_plane_ncc_fwd_stride2.argtypes = [
            *([P] * 14), ct.c_int, ct.c_int, ct.c_int, ct.c_int,
            ct.c_float, ct.c_float, ct.c_int, ct.c_int, ct.c_int, ct.c_int, P,
        ]
        lib.fast_plane_ncc_fwd_stride2.restype = ct.c_int
        lib.fast_plane_ncc_bwd_stride2.argtypes = [*([P] * 6), ct.c_int, ct.c_int, P]
        lib.fast_plane_ncc_bwd_stride2.restype = ct.c_int
    elif source == "visibility_weights":
        lib.visibility_weights.argtypes = [P] * 9 + [ct.c_int] * 6 + [ct.c_bool, P]
    elif source == "stable_sampling":
        lib.launch_sample.argtypes = [P, P, P, ct.c_int, ct.c_uint64, ct.c_uint64, P]
        lib.launch_children.argtypes = [P, P, P, ct.c_int, ct.c_uint64, P]
    elif source == "joint_loss":
        if "ssim3" in variant:
            lib.joint_loss_px2.argtypes = [ct.POINTER(P), *([ct.c_int] * 3), *([ct.c_float] * 4), P]
        lib.joint_loss_px2_adjoint.argtypes = [ct.POINTER(P), ct.c_int, ct.c_int, ct.c_int,
                                               ct.c_float, ct.c_float, ct.c_float, P]
        lib.joint_loss.argtypes = [ct.POINTER(P), ct.c_int, ct.c_int, ct.c_int, ct.c_float, ct.c_float, ct.c_bool, P]
        if "ssim3" not in variant:
            lib.joint_loss_u8.argtypes = lib.joint_loss.argtypes
            lib.joint_loss_px2_adjoint_u8.argtypes = lib.joint_loss_px2_adjoint.argtypes
    elif source == "rgb_removal":
        lib.rgb_removal.argtypes = [P] * 9 + [ct.c_int] * 6 + [P]
    elif source == "tile_loss":
        lib.tile_loss.argtypes = [ct.POINTER(P), ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                                  ct.c_float, ct.c_float, ct.c_bool, P]
    elif source == "depth_normal":
        lib.launch_depth_normal.argtypes = [P, P, P, ct.c_int, ct.c_int, P, ct.c_int, P]
    elif source == "sh_block32":
        lib.sh32_convert.argtypes = [P] * 5 + [ct.c_int] * 2 + [ct.c_uint32] + [ct.c_bool] * 3 + [P]
        lib.sh32_colors.argtypes = [ct.POINTER(P), P] + [ct.c_int] * 5 + [P]
        lib.sh32_step.argtypes = [ct.POINTER(P), P, P, ct.POINTER(AdamGroup)] + [ct.c_int] * 5 + [ct.c_bool, P]
        lib.sh32_gather_refinement.argtypes = [P] * 6 + [ct.c_int] * 2 + [ct.c_uint32, ct.c_bool, P]
    elif source == "planar_adam_ops":
        lib.planar_adam_update.argtypes = [P] * 6 + [ct.c_int] * 3 + [ct.c_float] * 5 + [ct.c_uint32, ct.c_bool, P]
        lib.planar_adam_update_aligned.argtypes = [P] * 5 + [ct.c_int] * 4 + [ct.c_float] * 5 + [ct.c_uint32, ct.c_bool, P]
        lib.planar_adam_unpack.argtypes = [P] * 4 + [ct.c_int] * 2 + [P]
        lib.planar_adam_pack.argtypes = [P] * 4 + [ct.c_int] * 2 + [ct.c_uint32, P]
        lib.planar_adam_remap.argtypes = [P, P, ct.c_int, P, P, ct.c_int, ct.c_int, P, ct.c_uint32, P]
    elif source == "cluster_adam":
        lib.cluster_adam.argtypes = [P] * 5 + [ct.c_int64, ct.c_int64, ct.c_int, ct.c_bool] + [ct.c_float] * 4 + [P]
        lib.cluster_adam_ex.argtypes = [ct.POINTER(AdamGroup), P, P, ct.c_int64, ct.c_int64, ct.c_int, ct.c_bool, ct.c_int, P]
    elif source == "mcmc_perturb":
        lib.mcmc_perturb.argtypes = [P] * 5 + [ct.c_int64, ct.c_float, ct.c_float, P]
    elif source in ("cluster_cull", "cluster_bounds", "cluster_bounds_cached"):
        lib.cluster_cull.argtypes = [P] * 5 + [ct.c_int] * 5 + [ct.c_float, P, P]
        if source in ("cluster_bounds", "cluster_bounds_cached"):
            lib.refresh_bounds.argtypes = [P, P, ct.c_int, P, ct.c_int, P, P, P]
            lib.select_blocks.argtypes = [P, ct.c_int, ct.c_int, P, P, P]
            lib.expand_rows.argtypes = [P, ct.c_int, P, P]
        if source == "cluster_bounds_cached":
            lib.cached_refresh.argtypes = lib.refresh_bounds.argtypes
            lib.cached_cull.argtypes = [P] * 4 + [ct.c_int] * 4 + [ct.c_float, P, P, P]
            lib.cached_select.argtypes = [P, ct.c_int, ct.c_int, P, P, P, P]
    elif source == "cluster_preprocess":
        lib.geometry.argtypes = [ct.POINTER(P), ct.c_int, ct.c_bool, P]
        lib.colors.argtypes = [ct.POINTER(P), ct.c_int, ct.c_int, ct.c_int, ct.c_int, P]
        lib.colors_bf16.argtypes = lib.colors.argtypes
        lib.colors_pack.argtypes = [*lib.colors.argtypes, ct.c_bool]
        lib.colors_pack_half2.argtypes = lib.colors_pack.argtypes
        lib.colors_pack_px2.argtypes = lib.colors_pack.argtypes
        lib.colors_adam.argtypes = [ct.POINTER(P), ct.POINTER(AdamGroup), ct.c_int, ct.c_int, ct.c_int, ct.c_int, P]
        lib.colors_adam_ex.argtypes = [*lib.colors_adam.argtypes, ct.c_bool, ct.c_bool]
        lib.stats.argtypes = [ct.POINTER(P), ct.c_int, ct.c_int, P]
    else:
        lib.sh_color.argtypes = [ct.POINTER(P), ct.c_int, ct.c_int, ct.c_int, ct.c_bool, P, ct.c_bool, ct.c_int]
    return lib


def pointer(t):
    return t.data_ptr() if t is not None else None


def gpu_cc(device):
    a, b = torch.cuda.get_device_capability(device)
    return 10 * a + b


def check_launch(err):
    if err:
        raise RuntimeError(f"lite_raster CUDA launch failed with cudaError_t={err}")
