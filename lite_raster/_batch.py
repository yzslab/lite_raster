"""Layout and CUDA grid constraints shared by the dense camera operators."""


def check_batch(b, n):
    if not 1 <= b <= 65535 or n < 0 or b * n > 2**31 - 1:
        raise ValueError("Camera count or number of projected rows exceeds the CUDA layout")


def broadcast(tensor, batch, shape):
    """Broadcast a camera-independent tensor while preserving its autograd reduction."""
    if tensor is not None and tensor.shape == shape:
        return tensor.expand(batch, *shape)
    return tensor
