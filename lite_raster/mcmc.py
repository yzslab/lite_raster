"""Covariance-weighted MCMC position perturbation on the calling CUDA stream."""

from functools import lru_cache
from subprocess import CalledProcessError
import warnings

import torch

from .backend import check_launch, gpu_cc, library, pointer


@lru_cache(None)
def _launcher(cc):
    try:
        return library("mcmc_perturb", cc).mcmc_perturb
    except (AttributeError, OSError, RuntimeError, CalledProcessError) as exc:
        warnings.warn(f"LiteRaster MCMC perturbation is unavailable, using PyTorch: {exc}", stacklevel=2)
        return None


@torch.no_grad()
def perturb_positions_(means, log_scales, quats, opacity_logits, noise_lr, means_lr, *, noise=None):
    """Update contiguous CUDA FP32 means. Return False if no update was launched."""
    if means.ndim != 2 or means.shape[1] != 3 or not means.is_cuda:
        return False

    count = len(means)
    inputs = (means, log_scales, quats, opacity_logits)
    if (log_scales.shape != means.shape or quats.shape != (count, 4)
            or opacity_logits.shape not in ((count, 1), (count,))):
        return False
    if noise is not None:
        if noise.shape != means.shape:
            return False
        inputs += (noise,)
    if any(t.device != means.device or t.dtype != torch.float32 or not t.is_contiguous() for t in inputs):
        return False
    if not count:
        return True

    with torch.cuda.device(means.device):
        launch = _launcher(gpu_cc(means.device))
        if launch is None:
            return False
        if noise is None:
            noise = torch.randn_like(means)
        check_launch(launch(*map(pointer, (means, log_scales, quats, opacity_logits, noise)),
                            count, noise_lr, means_lr, torch.cuda.current_stream(means.device).cuda_stream))
    torch.autograd.graph.increment_version(means)
    return True
