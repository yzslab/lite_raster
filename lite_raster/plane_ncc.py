"""Zero-spill two-pass CUDA plane-warped NCC loss with CUDA-graph-safe rotating stride=2."""

import torch

from .backend import check_launch, gpu_cc, library, pointer


class _PlaneNCC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, depth, normal, intrinsics, matrix, trans, gray_all, alpha_all, cam_ids,
                valid, confidence, step_tensor, variance, min_corr, full_res, by_weight, stride):
        _, h, w = depth.shape
        img_h, img_w = gray_all.shape[-2:]
        if stride == 2:
            w_s = (w + 1) >> 1
            h_s = (h + 1) >> 1
            adjoint = depth.new_empty((4, 2 * h_s * w_s))
        else:
            adjoint = depth.new_empty((4, 2 * h * w))
        totals = depth.new_empty(5)
        scalars = depth.new_empty(4)
        with torch.cuda.device(depth.device):
            lib = library("plane_ncc", gpu_cc(depth.device))
            stream = torch.cuda.current_stream(depth.device).cuda_stream
            if stride == 2:
                check_launch(lib.fast_plane_ncc_fwd_stride2(
                    pointer(depth), pointer(normal), pointer(intrinsics),
                    pointer(matrix), pointer(trans),
                    pointer(gray_all), pointer(alpha_all), pointer(cam_ids),
                    pointer(valid), pointer(confidence) if confidence is not None else None,
                    pointer(step_tensor),
                    pointer(adjoint), pointer(totals), pointer(scalars),
                    w, h, img_w, img_h, float(variance), float(min_corr),
                    int(full_res), int(confidence is not None), 1, int(by_weight), stream,
                ))
                ctx.save_for_backward(adjoint, scalars[3], step_tensor)
            else:
                check_launch(lib.fast_plane_ncc_fwd(
                    pointer(depth), pointer(normal), pointer(intrinsics),
                    pointer(matrix), pointer(trans),
                    pointer(gray_all), pointer(alpha_all), pointer(cam_ids),
                    pointer(valid), pointer(confidence) if confidence is not None else None,
                    pointer(adjoint), pointer(totals), pointer(scalars),
                    w, h, img_w, img_h, float(variance), float(min_corr),
                    int(full_res), int(confidence is not None), 1, int(by_weight), stream,
                ))
                ctx.save_for_backward(adjoint, scalars[3])
        val, frac, neg, _denom = scalars.unbind()
        ctx.wh = (w, h)
        ctx.stride = stride
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(frac, neg)
        return val, frac, neg

    @staticmethod
    def backward(ctx, grad_loss, _gf, _gn):
        if grad_loss is None:
            return (None,) * 16
        w, h = ctx.wh
        device = ctx.saved_tensors[0].device
        gd = ctx.saved_tensors[0].new_empty((2, h, w))
        gn = ctx.saved_tensors[0].new_empty((2, 3, h, w))
        with torch.cuda.device(device):
            lib = library("plane_ncc", gpu_cc(device))
            stream = torch.cuda.current_stream(device).cuda_stream
            if ctx.stride == 2:
                adjoint, denom, step_tensor = ctx.saved_tensors
                check_launch(lib.fast_plane_ncc_bwd_stride2(
                    pointer(adjoint), pointer(denom), pointer(grad_loss), pointer(step_tensor),
                    pointer(gd), pointer(gn), w, h, stream,
                ))
            else:
                adjoint, denom = ctx.saved_tensors
                check_launch(lib.fast_plane_ncc_bwd(
                    pointer(adjoint), pointer(denom), pointer(grad_loss),
                    pointer(gd), pointer(gn), w, h, stream,
                ))
        return gd, gn, *(None,) * 14


def plane_ncc_indexed(
    depth: torch.Tensor,
    normal: torch.Tensor,
    intrinsics: torch.Tensor,
    matrix: torch.Tensor,
    trans: torch.Tensor,
    gray_all: torch.Tensor,
    alpha_all: torch.Tensor,
    cam_ids: torch.Tensor,
    valid: torch.Tensor,
    *,
    confidence: torch.Tensor | None = None,
    step: torch.Tensor | None = None,
    stride: int = 1,
    variance: float = 5.e-6,
    min_corr: float = 0.316227766,
    by_weight: bool = True,
):
    """Compute paired-view half-pixel plane-warped NCC loss and valid/negative fractions.

    Args:
        depth: [2, 1, H, W] rendered expected depth.
        normal: [2, 3, H, W] rendered camera-space normals.
        intrinsics: [2, 3, 3] pixel intrinsics matching original image resolution.
        matrix: [2, 3, 3] homography-like linear projection terms from source to neighbor view.
        trans: [2, 3] translation terms from source to neighbor view.
        gray_all: [V, 1, IMG_H, IMG_W] grayscale reference images.
        alpha_all: [V, 1, IMG_H, IMG_W] foreground alpha masks.
        cam_ids: [2] int64 indices into gray_all/alpha_all.
        valid: [2, 1, H, W] boolean visibility mask.
        confidence: Optional [2, 1, H, W] per-pixel reliability weights.
        step: Optional GPU int64 step tensor (required when stride=2 for rotating offset).
        stride: 1 (every pixel) or 2 (CUDA-graph-safe rotating 2x2 phase).
    """
    if stride not in (1, 2):
        raise ValueError(f"Unsupported plane_ncc stride: {stride}")
    h, w = depth.shape[-2:]
    img_h, img_w = gray_all.shape[-2:]
    full_res = (h == img_h and w == img_w)
    if stride == 2:
        if step is None:
            raise ValueError("stride=2 requires a GPU int64 step tensor")
        step_t = step.reshape(-1)[:1]
        if step_t.dtype != torch.int64:
            step_t = step_t.to(torch.int64)
        step_t = step_t.contiguous()
    else:
        step_t = None
    return _PlaneNCC.apply(
        depth[:, 0].contiguous(),
        normal.contiguous(),
        intrinsics.contiguous(),
        matrix.contiguous(),
        trans.contiguous(),
        gray_all.contiguous(),
        alpha_all.contiguous(),
        cam_ids.contiguous(),
        valid.contiguous(),
        confidence.contiguous() if confidence is not None else None,
        step_t,
        float(variance),
        float(min_corr),
        full_res,
        bool(by_weight),
        int(stride),
    )

