"""Screen tile dimensions in width, height order."""

from operator import index


DEFAULT_TILE = (16, 16)


def tile_shape(size):
    try:
        if isinstance(size, (tuple, list)):
            width, height = map(index, size)
        else:
            width = height = index(size)
    except (TypeError, ValueError):
        raise ValueError("Expected a tile size or a (width, height) pair") from None
    if not (0 < width < 2**31 and 0 < height < 2**31):
        raise ValueError("Tile dimensions must be positive int32 values")
    return width, height


def raster_tile_shape(size):
    width, height = tile_shape(size)
    if width not in (8, 16) or height not in (8, 16):
        raise ValueError("LiteRaster supports tile widths and heights of 8 or 16 pixels")
    return width, height


def tile_defines(size):
    width, height = raster_tile_shape(size)
    return (f"-DLR_TILE_W={width}", f"-DLR_TILE_H={height}")


def validate_bucket_forward_strips(strips, tile):
    if strips not in (1, 4):
        raise ValueError("bucket_forward_strips must be 1 or 4")
    if strips == 4 and tile != DEFAULT_TILE:
        raise ValueError("Four Bucket forward strips require a 16x16 tile")
