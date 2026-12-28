"""Dense multi-camera entry points. Camera-dependent inputs and outputs lead with B.

Cameras share an image size and a Gaussian table. Tile IDs and Gaussian IDs
index the flattened camera-major grids and rows. See README for layouts.
"""

from .projection import project_batch as project
from .raster import Mode, RasterResult, rasterize_batch as rasterize
from .intersections import isect_encode, isect_encode_precise
from .sh_color import sh_color
from .depth_normal import depth_to_normal
from .loss import fused_l1_ssim, fused_tile_l1_ssim
from .fused_adam import BackwardAdam, project_adam_batch as project_adam
from .cluster import ClusterBounds, compact_rows, visible_rows
from .preprocess import compact_geometry, indexed_sh_color, try_update_density_stats
from .removal import accumulate_rgb_removal
from .optim import update_rows
from .visibility_weights import rasterize_to_vis_aware_weights

__all__ = [
    "project",
    "rasterize",
    "rasterize_to_vis_aware_weights",
    "Mode",
    "RasterResult",
    "isect_encode",
    "isect_encode_precise",
    "sh_color",
    "depth_to_normal",
    "fused_l1_ssim",
    "fused_tile_l1_ssim",
    "BackwardAdam",
    "project_adam",
    "ClusterBounds",
    "compact_rows",
    "visible_rows",
    "compact_geometry",
    "indexed_sh_color",
    "try_update_density_stats",
    "accumulate_rgb_removal",
    "update_rows",
]
