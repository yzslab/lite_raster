"""Opt-in CUDA Graph training for standalone RGB workloads."""
from ._rgb.fast_session import create_session

__all__ = ["create_session"]
