"""Private graph-capture hooks scoped to one context, including its backward pass."""
from contextlib import contextmanager
from contextvars import ContextVar

fixed_pairs = ContextVar("lite_raster_fixed_pairs", default=None)


@contextmanager
def capture_pairs(workspace):
    token = fixed_pairs.set(workspace)
    try:
        yield
    finally:
        fixed_pairs.reset(token)
