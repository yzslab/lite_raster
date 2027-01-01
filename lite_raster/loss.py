"""Fused RGB reconstruction loss with sliding-window or tile SSIM for FP32 CUDA images."""

import torch

from .backend import P, check_launch, gpu_cc, library, pointer


_RGB_MODES = {"l1": 0, "l2": 1, "l1+l2": 2}  # RGBLoss in rgb_error.cuh


def _rgb_spec(rgb_diff_loss, lambda_l2):
    if rgb_diff_loss not in _RGB_MODES:
        raise ValueError(f"Unknown rgb_diff_loss {rgb_diff_loss!r}, expected one of {tuple(_RGB_MODES)}")
    return _RGB_MODES[rgb_diff_loss], lambda_l2


def _launch(image, target, derivatives, args, weight, rgb_spec, backward, window_size):
    c, h, w = image.shape
    mode, lambda_l2 = rgb_spec
    pointers = (P * 10)(*map(pointer, (image, target, *derivatives, *args)))
    with torch.cuda.device(image.device):
        variant = ("ssim3",) if window_size == 3 else ()
        lib = library("joint_loss", gpu_cc(image.device), flags=mode, variant=variant)
        if target.dtype == torch.uint8 and (window_size != 11 or not target.is_contiguous()
                                           or target.shape != image.shape or target.device != image.device
                                           or target.numel() >= 2**31 or c > 65535 or h > 16 * 65535):
            raise ValueError("Invalid packed RGB target")
        launch = lib.joint_loss_u8 if target.dtype == torch.uint8 else lib.joint_loss
        check_launch(launch(pointers, h, w, c, weight, lambda_l2, backward, torch.cuda.current_stream().cuda_stream))


class _JointLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, image, target, weight, return_pixel_errors, rgb_spec, window_size=11):
        c, h, w = image.shape
        derivatives = [torch.empty_like(image) for _ in range(3)]
        tiles = image.new_empty((c, (h + 15) // 16, (w + 15) // 16, 2))
        outputs = tuple(image.new_empty(()) for _ in range(3))
        errors = torch.empty_like(image) if return_pixel_errors else None
        _launch(image, target, derivatives, (tiles, *outputs, errors), weight, rgb_spec, False, window_size)
        ctx.save_for_backward(image, target, *derivatives)
        ctx.set_materialize_grads(False)
        ctx.weight = weight
        ctx.rgb_spec = rgb_spec
        ctx.window_size = window_size
        return (*outputs, errors)

    @staticmethod
    def px2_adjoint(ctx, grad_loss):
        image, target, *derivatives = ctx.saved_tensors
        c, h, w = image.shape
        packed = image.new_empty((c // 3, 3, (h + 1) // 2, w, 2), dtype=torch.float16)
        inverse_scale = image.new_empty(())
        scale = float(1 << ((h * w).bit_length() - 1))
        mode, lambda_l2 = ctx.rgb_spec
        variant = ("ssim3",) if ctx.window_size == 3 else ()
        inputs = (P * 8)(*map(pointer, (image, target, *derivatives, grad_loss, packed, inverse_scale)))
        device = image.device
        with torch.cuda.device(device):
            lib = library("joint_loss", gpu_cc(device), flags=mode, variant=variant)
            launch = lib.joint_loss_px2_adjoint_u8 if target.dtype == torch.uint8 else lib.joint_loss_px2_adjoint
            check_launch(launch(inputs, h, w, c, ctx.weight, lambda_l2, scale,
                                                    torch.cuda.current_stream(device).cuda_stream))
        return packed, inverse_scale

    @staticmethod
    def backward(ctx, grad_loss, grad_rgb, grad_ssim, grad_errors):
        image, target, *derivatives = ctx.saved_tensors
        grad_image = torch.empty_like(image)
        if grad_errors is not None:
            grad_errors = grad_errors.contiguous()
        _launch(image, target, derivatives, (grad_loss, grad_rgb, grad_ssim, grad_image, grad_errors),
                ctx.weight, ctx.rgb_spec, True, ctx.window_size)
        return grad_image, None, None, None, None, None


def joint_loss_px2(image, target, weight, rgb_spec, upstream):
    """Compute 3×3 training metrics and the packed RGB adjoint with fixed upstream."""
    image, target = _planes(image, target)
    c, h, w = image.shape
    if c % 3 or not image.is_contiguous() or not target.is_contiguous():
        raise ValueError("Fused PX2 loss requires contiguous RGB planes")
    packed = image.new_empty((c // 3, 3, (h + 1) // 2, w, 2), dtype=torch.float16)
    inverse = image.new_empty(())
    stats = image.new_empty((c, (h + 15) // 16, (w + 15) // 16, 2))
    metrics = tuple(image.new_empty(()) for _ in range(3))
    scale = float(1 << ((h * w).bit_length() - 1))
    mode, lambda_l2 = rgb_spec
    args = (P * 8)(*map(pointer, (image, target, packed, inverse, stats, *metrics)))
    with torch.cuda.device(image.device):
        lib = library("joint_loss", gpu_cc(image.device), flags=mode, variant=("ssim3",))
        check_launch(lib.joint_loss_px2(args, h, w, c, weight, lambda_l2, upstream, scale,
                                        torch.cuda.current_stream(image.device).cuda_stream))
    return metrics, (packed, inverse)


def _planes(image, target, *, allow_bytes=False):
    if (image.ndim not in (3, 4) or not image.numel() or image.shape != target.shape or not image.is_cuda
            or image.device != target.device or image.dtype != torch.float32
            or (target.dtype != image.dtype and not (allow_bytes and target.dtype == torch.uint8))
            or target.requires_grad):
        raise ValueError("Expected FP32 CUDA CHW or BCHW prediction and matching fixed target")
    h, w = image.shape[-2:]
    c = image.numel() // (h * w)
    if image.numel() >= 2**31 or c > 65535 or (h + 15) // 16 > 65535:
        raise ValueError("Image exceeds CUDA loss indexing or grid limits")
    return image.reshape(c, h, w), target.reshape(c, h, w)


def fused_l1_ssim(image, target, weight=0.2, *, return_pixel_errors=False, rgb_diff_loss="l1", lambda_l2=2.5,
                  window_size=11):
    """Return weighted loss, mean RGB error and mean 3×3 or 11×11 Gaussian SSIM, optionally followed by the input-shaped error map.

    For residual d, RGB error is |d| ("l1"), d² ("l2"), or |d| + lambda_l2 * d² ("l1+l2").
    All outputs support gradients with respect to the image. The target is fixed.
    With window_size=11 a uint8 target is normalized by 255 inside the CUDA kernel.
    """
    if window_size not in (3, 11):
        raise ValueError("SSIM window size must be 3 or 11")
    shape = image.shape
    image, target = _planes(image, target, allow_bytes=window_size == 11)
    outputs = _JointLoss.apply(image.contiguous(), target.contiguous(), weight, return_pixel_errors,
                               _rgb_spec(rgb_diff_loss, lambda_l2), window_size)
    return (*outputs[:3], outputs[3].reshape(shape)) if return_pixel_errors else outputs[:3]


def _launch_tile(tensors, offset, weight, rgb_spec, backward):
    image = tensors[0]
    mode, lambda_l2 = rgb_spec
    with torch.cuda.device(image.device):
        pointers = (P * len(tensors))(*map(pointer, tensors))
        lib = library("tile_loss", gpu_cc(image.device), flags=mode)
        check_launch(lib.tile_loss(pointers, *image.shape, *offset, weight, lambda_l2, backward,
                                   torch.cuda.current_stream().cuda_stream))


class _TileLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, image, target, weight, offset, return_pixel_errors, rgb_spec):
        channels, height, width = image.shape
        ox, oy = offset
        tile_count = channels * ((height + oy + 15) // 16) * ((width + ox + 15) // 16)
        joint_gradient = torch.empty_like(image)
        derivatives = image.new_empty((tile_count, 5))
        sums = image.new_empty((tile_count, 2))
        outputs = tuple(image.new_empty(()) for _ in range(3))
        errors = torch.empty_like(image) if return_pixel_errors else None
        _launch_tile((image, target, joint_gradient, derivatives, sums, *outputs, errors), offset, weight, rgb_spec, False)
        ctx.save_for_backward(image, target, joint_gradient, derivatives)
        ctx.offset = offset
        ctx.rgb_spec = rgb_spec
        ctx.set_materialize_grads(False)
        return (*outputs, errors)

    @staticmethod
    def backward(ctx, grad_loss, grad_rgb, grad_ssim, grad_errors):
        image, target, joint_gradient, derivatives = ctx.saved_tensors
        if grad_rgb is None and grad_ssim is None and grad_errors is None:
            return joint_gradient * grad_loss, None, None, None, None, None
        grad_image = torch.empty_like(image)
        if grad_errors is not None:
            grad_errors = grad_errors.contiguous()
        _launch_tile((image, target, joint_gradient, derivatives, grad_loss, grad_rgb, grad_ssim, grad_errors,
                      grad_image), ctx.offset, 0., ctx.rgb_spec, True)
        return grad_image, None, None, None, None, None


def fused_tile_l1_ssim(image, target, weight=0.2, *, step=0, return_pixel_errors=False,
                       rgb_diff_loss="l1", lambda_l2=2.5):
    """Like fused_l1_ssim, using disjoint 16×16 windows with equal weight per valid pixel.

    Pass the training step to shift the window grid through all 256 offsets.
    """
    shape = image.shape
    image, target = _planes(image, target)
    # 73 is coprime to 256, so this visits every origin without using training RNG.
    phase = (int(step) * 73) % 256
    offset = (phase % 16, phase // 16)
    if (image.shape[1] + offset[1] + 15) // 16 > 65535:
        raise ValueError("Image exceeds CUDA tile loss indexing or grid limits")
    outputs = _TileLoss.apply(image.contiguous(), target.contiguous(), weight, offset, return_pixel_errors,
                              _rgb_spec(rgb_diff_loss, lambda_l2))
    return (*outputs[:3], outputs[3].reshape(shape)) if return_pixel_errors else outputs[:3]
