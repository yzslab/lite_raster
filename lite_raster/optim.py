"""FP32 LiteGS Adam for compact or dense per-Gaussian gradients."""
import torch
from zlib import crc32

from .backend import AdamGroup, check_launch, gpu_cc, library, pointer
import ctypes as ct


_FIXED_GEOMETRY_SALTS = {"means": 0x9e3779b9, "scales": 0xc2b2ae35,
                         "rotations": 0x85ebca6b, "opacities": 0x27d4eb2f}


def moment_format(param, first, second):
    if not (param.dtype in (torch.float32, torch.bfloat16)
            and all(t.device == param.device and t.is_contiguous() for t in (param, first, second))):
        raise ValueError("Expected contiguous parameters and optimizer states on one device")
    if first.shape == second.shape == param.shape and first.dtype == second.dtype:
        if first.dtype in (torch.float32, torch.bfloat16):
            return int(first.dtype == torch.bfloat16)
    if param.ndim == 3 and second.shape == (len(param), 1, 1) and second.dtype == torch.float32:
        if first.shape == param.shape and first.dtype == torch.bfloat16:
            return 2
        if first.shape == (len(param), 0, param.shape[2]) and first.dtype == torch.bfloat16:
            return 3
    raise ValueError("Unsupported LiteGSAdam moment layout")


def rounding_seed(state, name, stream="group"):
    """Advance the per-group counter and generate a BF16 stochastic rounding seed.

    The fixed-salt stream uses a 31-bit counter-derived seed XORed with
    the geometry group's salt, and an unsalted 32-bit seed for SH rest.
    The group stream uses the CRC32 of the group name as its salt.
    """
    step = int(state.get("rounding_step", 0)) + 1
    state["rounding_step"] = step
    if stream == "fixed_group_salts":
        if name in _FIXED_GEOMETRY_SALTS:
            return ((step * 0x9e3779b9) & 0x7fffffff) ^ _FIXED_GEOMETRY_SALTS[name]
        if name == "shs_rest":
            return (step * 0x9e3779b9) & 0xffffffff
    elif stream != "group":
        raise ValueError("Unknown LiteGSAdam rounding stream")
    return ((step * 0x9e3779b9) ^ crc32(name.encode())) & 0xffffffff


@torch.no_grad()
def update_rows(param, grad, first, second, rows, lr, betas, eps, *, dense_grad, seed=0, active_width=None):
    """Update unique global rows in place. A missing row list selects every row."""
    n = len(param)
    m = n if rows is None else len(rows)
    if grad.shape != (n if dense_grad else m, *param.shape[1:]):
        raise ValueError("Adam gradient and selected rows have incompatible shapes")
    fmt = moment_format(param, first, second)
    if not param.is_cuda or grad.device != param.device or grad.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Expected FP32 or BF16 gradients on the parameter device")
    if rows is not None and (rows.ndim != 1 or rows.device != param.device or rows.dtype != torch.long):
        raise ValueError("Expected a vector of int64 row IDs on the parameter device")
    if not m or not param.numel():
        return
    width = param.numel() // n
    if active_width is not None and not 0 <= active_width <= width:
        raise ValueError("Active SH width exceeds the coefficient table")
    grad = grad.float().contiguous()
    if rows is not None:
        rows = rows.contiguous()
    with torch.cuda.device(param.device):
        lib = library("cluster_adam", gpu_cc(param.device))
        stream = torch.cuda.current_stream().cuda_stream
        if fmt == 0 and param.dtype == torch.float32:
            check_launch(lib.cluster_adam(*map(pointer, (param, grad, first, second, rows)), m * width, n, width,
                                          dense_grad, lr, *betas, eps, stream))
        else:
            group = AdamGroup(*map(pointer, (param, first, second)), lr, *betas, eps, fmt, param.dtype == torch.bfloat16, seed)
            normalization_width = width if active_width is None else max(active_width,1)
            check_launch(lib.cluster_adam_ex(ct.byref(group), pointer(grad), pointer(rows), m, n, width, dense_grad,
                                             normalization_width, stream))
    torch.autograd.graph.increment_version((param, first, second))
