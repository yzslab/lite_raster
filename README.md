# lite_raster

PyTorch operators for projecting, binning and alpha-blending FP32 Gaussians in one or more pinhole views. The projection returns center Z for tile sorting and optional RaDe ray planes and camera-space normals. The rasterizer uses 16×16 tiles. The package generates the sorted intersection IDs and offsets on CUDA and can also consume a caller's tile lists.

## Installation

From the gaussian-splatting-pl checkout, in the CUDA-enabled PyTorch environment:

```sh
git -C submodules/lite_raster submodule update --init
python -m pip install ./submodules/lite_raster
```

The wheel contains the CUDA sources and the GLM headers used by fused projection. On first use, the worker compiles the requested operator for the calling GPU's compute capability. Raster kernels specialize on the exact channel count and output flags. For example, an RGB-only run builds its RGB variants, and the first request for a RaDe depth map builds the additional variant it needs. Later processes reuse the compiled libraries.

Workers need NVCC and a compatible host compiler. Set `CUDA_HOME` or `LITE_RASTER_NVCC` to select the toolkit and `LITE_RASTER_CXX` to select the host compiler. Fused projection uses the GLM submodule at `lite_raster/csrc/third_party/glm` by default. To use another GLM installation, set `LITE_RASTER_GLM_INCLUDE` to the directory containing `glm/`.

By default libraries are cached under `$XDG_CACHE_HOME/lite_raster` or `~/.cache/lite_raster`. For CLI processes and Slurm jobs on different nodes to share builds, point `LITE_RASTER_CACHE_DIR` at the same writable directory or use a shared home. The cache key includes the kernel, included project headers, GPU architecture, compiler versions and build options.

Each compilation gets a private `.build-*` directory inside the cache for NVCC's temporary files and output. After NVCC succeeds, the worker atomically creates the final `.so` name with a hard link. Concurrent builders reuse the first published binary. On filesystems without hard links, publication uses an atomic rename of the complete binary. Each worker cleans only its own directory. A killed worker can leave a private directory behind, which subsequent jobs ignore.

On a cache miss, workers coordinate by atomically creating a per-specialization `.building` directory. This works across NFS clients and processes accessing the same export directly on the server. The owner removes its marker when finished. If creating it fails, a worker can compile independently. If the marker already exists, a worker waits for the published result or retries acquiring the marker for up to 60 seconds before proceeding independently. A warm cache hit skips this coordination, including any marker left by a killed process.

PX2 in the general renderer uses the same NVCC selection as Bucket. It resolves
the compiler once per GPU architecture per process. Restart after changing NVCC.

## Standalone RGB training

`lite_raster.fast_session.create_session` opens an opt-in CUDA Graph session
with its own model storage and optimizer. The Bicycle 999-step configuration
was validated on an RTX 4090 with NVCC 12.9. The fixed RGB profile needs
NVCC from CUDA 12.3–12.9 and recommends CUDA 12.9 or 12.8. Set
`LITE_RASTER_NVCC` to pin the compiler. Otherwise the session checks
`CUDA_HOME`, `CUDA_PATH`, `PATH`, and versioned `/usr/local/cuda-*`
installations for a compatible compiler. RGB builds share the renderer's
cache settings.
The general project trainer uses the project renderer described below.
Select the GPU with `CUDA_VISIBLE_DEVICES` and keep CUDA device 0 current
while using the session. Native training supports batches of 1, 2 or 4 RGB
views, SH degrees 0 through 3, and up to 8 image levels.
The low-level density routines expect source indices from the current active
model rows. Validate caller-generated row indices before submitting a rebind.

Reserve workload recording with `record_workload(steps)` before launching
training. Before exporting the model, check the rows for all submitted steps
in `workload()` and require a matching step number in column 0 and zero
overflow flags in column 3. The fast path uses fixed pair capacity
(`configure_pair_growth(False)`). To recover from intersection or large-task
workspace overflow in scheduled training, enable
`configure_capacity_retry(True)` before training. `run_range` then grows
the workspace and replays the range from the first overflowed step.
With fixed capacity and retry disabled, increase the relevant workspace
and restart if a step overflows.

## Project renderer

Select `internal.renderers.lite_raster_renderer.LiteRasterRenderer` as `model.renderer.class_path`. It supports a single pinhole camera and `block_size: 16`. The defaults use fused projection, warp raster backward and fused RGB SH, with anti-aliasing off. Fused SH propagates gradients to the coefficients. Set `rade: true` to render per-pixel RaDe depth and unit normals. The basic mode preserves the length of the alpha-blended normal vector. Both modes sort by Gaussian center Z.

The second-moment evaluation script selects LiteRaster by default. Run it with a project name and the usual training arguments.

```sh
python utils/eval_mipnerf360-second_moment_guided-opacity_growth_reg-log-rho_85-eigen_max_cancellation-ssim_grad_max-mul_split.py lite-raster-eval
```

The renderer supports radius bounding boxes and Speedy-Splat precise ellipse intersections (`precise_tile_intersect: true`). By default Python submits projection and tile encoding separately. Enable `chained_isect_encode` with `configs/snippets/lite_raster_chained_isect_encode.yaml` to submit projection, tile counts, prefix sum, key emission, stable sort and offsets from one C++ entry point. Both modes support AA, RaDe and fused Adam. A renderer overriding `get_opacities` runs its hook between projection and encoding.

For older saved YAMLs, remove `fused_isect_encode`. If it was true, set both `chained_isect_encode: true` and `precise_tile_intersect: true` to preserve its precise tile selection. Pickled renderer configs migrate automatically when loaded.

LiteRaster renders with PyTorch, CUDA and GLM independently of gsplat. Select `internal.renderers.gsplat_v1_renderer.GSplatV1Renderer` for StopThePop tile culling, gsplat SH with viewing-direction gradients, or specialized LiDAR, minimum-axis and unbiased-depth outputs. When reusing an older expanded LiteRaster YAML, remove `sh_impl: fused_rgb`, `tile_based_culling: false`, `max_viewspace_grad_scale`, and `hard_depth_opacities_accept_grad` if present. Ordinary SSIM loss uses RGB. The target density controller reads full-loss position moments and runs a separate auxiliary RGB backward for candidate AbsGrad. Controllers requiring a dedicated `render_ssim` gradient output should use the v1 renderer.

Set `--model.renderer.cluster_size=128` to group Gaussian means in Morton order and cull clusters before dense pinhole projection. The default is `0`. The renderer refreshes bounds from current positions and scales on each view and rebuilds membership when densification replaces the model rows. Selected parameters form ordinary contiguous tensors ordered by original row, including equal-depth ties. With this option, per-Gaussian renderer outputs use compact row indices and `outputs["gaussian_ids"]` maps each row back to the model. GNS and SelectiveAdam consume this mapping.

To train with the separate LiteGS Adam optimizer, append `-c configs/litegs_adam.yaml --model.renderer.cluster_size=128` after the lite_raster renderer config. Adam reads compact gradients and updates global FP32 parameters and moments using the model row IDs. It updates all rows in selected clusters, including zero-gradient rows with previous momentum. An unclustered render with tile intersections selects primitives intersecting a tile. The compact renderer gathers trainable raw parameters before activation and supplies row-sparse gradients to LiteGSAdam parameter groups. A dense regularizer can contribute to the same parameter. Model and optimizer checkpoints retain their usual row-major layout.

Clustered rendering requires the FasterGS MortonEncoding CUDA extension. Install it in the training environment with `python -m pip install --no-build-isolation ~/src/nerficg/src/CudaUtils/MortonEncoding`, adjusting the path to your nerficg checkout.

## Operators

For a single camera, `pre` contains the world-to-camera matrix `[1,4,4]`, intrinsics `[1,3,3]`, image size `(width, height)` and camera center `[1,3]`. Both precise paths return `(tiles_per_gauss, keys, flatten_ids, offsets)`. The first tensor has shape `[1,N]`; keys are int64, compact row IDs and tile offsets are int32, and offsets have shape `[1,tile_height,tile_width]`. Depth ties within a tile follow ascending input row order.

```python
from lite_raster import project, isect_encode_precise

# Standalone encoder takes effective opacity, including the AA factor when enabled.
full, planes, normals = project(pre, means, scales, quats, compensate=True)
effective_alpha = alpha.reshape(-1) * full[7][0]
tiles, keys, ids, offsets = isect_encode_precise(pre, full, effective_alpha)

# One C++ call launches the normal projection and all standalone binning passes.
full, planes, normals, isects = project(pre, means, scales, quats, compensate=True,
                                        isect_opacities=alpha, chained_isect="precise")
# chained_isect="bbox" also returns isects and requires only the geometry inputs.
```

Both paths use the same ellipse spans, stable tile/depth ordering and offset layout. Both count tile intersections and scan the counts, then read the final count on the host to allocate exact storage before writing and sorting the keys. The intersections select discrete rows; alpha blending and the projection outputs retain their usual gradients.

Both encoders and chained projection accept `isect_sort="pairs"`, `"packed"`, `"two_stage"` or `"auto"`. Packed sorting uses exact key-only sorting when the row, tile and depth fields fit. Two-stage sorting stably sorts the projected rows by depth and then their intersections by tile. Both return the canonical 64-bit keys and preserve ties. Auto selects two-stage for multiple views when the number of projected camera–Gaussian rows is at least two million, and packed otherwise.

Projection optionally accepts `opacity_aware_radius=True` for the 3.33σ per-axis ellipse used in the reference bucket experiments. In fused projection with Adam, the effective opacity after any AA compensation also limits this radius. Use the matching `opacity_aware_radius=True` cluster bounds when culling before projection.

The ordinary RGB warp backward defaults to two 16×8 regions per 16×16 tile. Each warp handles one region, skips splats whose alpha stays below the rendering threshold throughout it, and reduces gradients, AbsGrad and position moments before atomic accumulation.

Append `-c configs/snippets/lite_raster_chunk_backward.yaml` to select `backward_impl="chunk"`. This PennyGS-style FP32 backward partitions each 16×16 tile into eight 8×4 pixel chunks and lets NVCC allocate registers. RGB or feature channels, alpha, inverse/expected/median depth, hard depth/inverse depth/alpha, and raw or normalized normals can contribute gradients in the same backward. Both center-Z and RaDe depth support this mode, including depth-only rendering. The kernel specializes on the images used in the loss, so returning auxiliary images for logging still allows the RGB-only fast path. Trainable backgrounds, AbsGrad and position moments are supported. Candidate-only AbsGrad sampling uses its dedicated warp kernel.

For auxiliary AbsGrad sampling, the warp backward takes the candidate mask from the screen-space points. Each tile replays the occlusion needed by its candidates and accumulates absolute screen-position derivatives only for those candidates. A loss applied only to RGB selects the RGB backward specialization even when the forward returned additional maps.

`backward_impl="bucket"` selects paired checkpoint forward/reverse replay kernels. `bucket_size` can be 32, 64 or 128. Bucket supports ordinary image outputs, hard depth, hard inverse depth, hard alpha and density statistics for single and multiple cameras. Hard depth maps support both center Z and RaDe. The RGB/alpha specialization supports optional `bucket_half2=True` and `bucket_half_cache=True`. Additional maps use FP32 replay, with extra checkpoint fields for hard outputs. Both bucket specializations can schedule long tiles first (`bucket_lpt=True`). `bucket_alpha_cap` controls the ordinary alpha clamp and accepts `0.99` or `0.999` (default). Hard alpha uses a cap of `0.999`. `flat_gradients=True` optionally uses one zeroed allocation for the raster gradient tensors in any backward implementation.

* `project(pre, means, scales, quats, ...)` takes the v1 camera tuple (world-to-camera matrix, intrinsics, image size, camera center) and returns the v1 projection tuple, an optional RaDe plane, and an optional RaDe normal.
* `depth_to_normal(depth, intrinsics)` converts FP32 CUDA camera Z `[H,W]` to camera-space normals `[H,W,3]` with a zero border. It accepts fixed zero-skew pinhole intrinsics `[3,3]` and provides first-order depth gradients.
* `rasterize(..., flags=Mode.ALPHA, backward_impl="warp")` returns a fixed `RasterResult` with contiguous CHW images and optional per-Gaussian hit flags. Colors and normals have separate inputs. Unrequested outputs are `None`. `backward_impl="pixel"` selects the reference backward.
* Full chunk or bucket backward supports `compute_max_transmittance=True` and `compute_blend_weight=True` independently. Pass them to `rasterize` or set them on the input `xy` tensor before backward. Afterward `xy.max_transmittance` contains the maximum pre-blend transmittance and `xy.blend_weight` contains the sum of `alpha * T` over contributing pixels, one value per projected Gaussian. Repeated backwards on the same `xy` merge by max and sum respectively. Clear the attributes to collect a new batch on that tensor.
* `sh_color(degree, dirs, dc, rest=None, visible=None)` evaluates SH degrees 0–4, adds 0.5 and clamps the result to nonnegative RGB.

### Multi-camera API

Use `lite_raster.multi` to render a shared Gaussian table from multiple cameras. Supply world-to-camera matrices `[B,4,4]`, intrinsics `[B,3,3]`, one image size and camera centers `[B,3]`. Each view can have its own focal lengths, principal point, pose and background. The camera count is selected at each call. Both Python entries use the same CUDA kernels. The project renderer selects the corresponding entry for single-camera and batch training.

```python
from lite_raster import Mode, multi

pre = views, Ks, (width, height), centers
# alpha has shape [N] and contains activated opacities, sh has shape [N,K,3].
full, planes, normals, (_, _, ids, offsets) = multi.project(
    pre, means, scales, quats, compensate=True, planes=True, normals=True,
    isect_opacities=alpha, chained_isect="precise",
)
radii, xy, z, conics, dirs = full[:5]
colors = multi.sh_color(degree, dirs, sh, visible=radii > 0)
images = multi.rasterize(
    xy, conics, alpha * full[7], colors, z, planes, normals, backgrounds,
    Ks, offsets, ids, (width, height), Mode.ALPHA | Mode.EXPECTED | Mode.RADE,
    backward_impl="warp",
)
loss, rgb_error, ssim = multi.fused_l1_ssim(images.render, targets)
loss.backward()
```

All raster modes, output flags and backward implementations have the same meaning for a batch. Images have shape `[B,C,H,W]`, including single-channel maps. Hit flags, maximum transmittance and blend weights have shape `[B,N]`. Projected coordinates and their AbsGrad have shape `[B,N,2]`. RaDe planes and normals have shape `[B,N,3]`. The batch entry preserves the leading dimension for `B=1`. Opacity, feature colors and background can be shared (`[N]`, `[N,D]`, `[D]`) or carry a camera dimension. Gradients for shared tensors sum over views.

The batched tile encoders return counts `[B,N]`, global keys, flat IDs and offsets `[B,tiles_y,tiles_x]`. A flat ID is `camera * N + row`. Offsets index the full sorted list. Standalone precise encoding takes the effective opacity after AA compensation.

Both fused loss functions accept `[B,C,H,W]` targets and predictions. Each call treats the images as `B*C` independent spatial planes. It returns batch-mean scalars and, when requested, a pixel-error map with the input shape. SSIM windows stay inside each view. For depth-to-normal conversion, pass `images.exp_depth[:, 0]` and `Ks` to obtain `[B,H,W,3]`.

Cluster culling selects the union of visible rows across cameras. Density statistics and RGB removal scores accumulate into the shared model rows. For deferred Adam, use one `multi.BackwardAdam` instance with `multi.project_adam` and `multi.indexed_sh_color` for the batch. Call `apply_pending_adam()` after backward to reduce the view contributions and update each shared parameter and its moments once.

### Optimized clustered training in Improved-GS

Append `-c configs/lite_raster-clustered.yaml` to an Improved-GS training configuration with a GNS budget. This selects 128-row Morton clusters, fused visible-row geometry and SH, LiteGSAdam and fused GNS statistics. The original projection, tile ordering and alpha-blending kernels consume the resulting compact rows. GNS can also use `fused_density_stats: true` with `cluster_size: 0`.

The fused training path supports the vanilla FP32 Gaussian model with all six raw parameters managed by LiteGSAdam. The renderer reorders parameters, optimizer moments and registered per-Gaussian state together. Its bounds cache recognizes single visible-row optimizer updates and refreshes all clusters for other tracked parameter changes. Custom operations that write directly through CUDA pointers must increment PyTorch's tensor version after writing. The existing renderer path remains available for other model or optimizer combinations.

To reproduce the 10k bicycle setup, append `configs/lite_raster-clustered-bicycle.yaml` after the clustered preset. This additional file sets the measured LiteGS budget curve, GPU image caching, downsampling and training length.

```sh
python main.py fit -c configs/improved-gs.yaml -c configs/lite_raster-clustered.yaml \
  -c configs/lite_raster-clustered-bicycle.yaml --data.path="$HOME/data/Mip-NeRF360/bicycle" -n bicycle-clustered
```

Since 0.2, all raster image fields use contiguous `[C, H, W]` storage, including RGB, normals and single-channel depth or alpha. Per-Gaussian arrays retain their original layout. Callers that need HWC can use `result.render.permute(1, 2, 0)`.

Append `configs/lite_raster-fused-rgb.yaml` to the clustered bicycle preset for joint L1 + SSIM training. The preset caches targets as contiguous CHW. For ordinary RGB training with GNS or vanilla density control and compatible plugins, it skips the alpha image. Adam and LiteGSAdam also omit the per-Gaussian hit buffer. SelectiveAdam retains it for its optimizer update. Explicit auxiliary requests and evaluation use the full renderer. The warp backward selects an FP32 specialization when training requires only signed gradients or signed gradients plus AbsGrad.

`lite_raster.loss.fused_l1_ssim(image, target, weight)` returns the weighted loss, mean RGB error and SSIM as differentiable scalars. Both fused SSIM functions accept the same `rgb_diff_loss` and `lambda_l2` options as `VanillaMetrics`. For residual `d`, the default `l1` uses `abs(d)`, `l2` uses `d²`, and `l1+l2` uses `abs(d) + lambda_l2 * d²`. Pass `return_pixel_errors=True` to also receive the per-channel RGB error map. The inputs are FP32 CUDA CHW images or BCHW batches with a fixed target.

Append `-c configs/snippets/lite_raster_tile_ssim.yaml` after the fused RGB preset to use PennyGS-style Tile SSIM during training. It shares the existing `lambda_dssim` weight and validation metrics. The corresponding Python function is `lite_raster.loss.fused_tile_l1_ssim(image, target, weight, step=global_step)`. It has the same outputs and computes one SSIM value per channel per 16×16 tile. The grid shifts with the training step and partial tiles contribute in proportion to their valid pixel counts.

Append `-c configs/snippets/lite_raster_fused_backward_adam.yaml` after the clustered Improved-GS preset to update the six raw Gaussian parameters immediately after the main backward. Projection returns the effective opacity for both tile encoding and blending. Autograd collects the upstream gradients for projection and indexed SH. In lite-raster 0.7.1 the training thread then calls `apply_pending_adam()`. The projection kernel combines the footprint, AA compensation and requested depth/normal derivatives and updates geometry. The SH kernel updates DC and the higher coefficients. Both use the current LiteGSAdam learning rates, checkpointed FP32 moments and selected cluster rows. GNS splits, resets or prunes the **updated** parameters on those iterations.

The project's training loops call this automatically. In a custom loop using the fused renderer, call `outputs["apply_pending_adam"]()` after `loss.backward()` and before reading world position moments or running density control. A low-level caller using `project_adam` or `indexed_sh_color` can call the same method on the shared, per-render `BackwardAdam` object. A second call on that render has no effect.

Add `-c configs/snippets/gns_opacity_reg_adam_delta.yaml` to enable the GNS opacity regularizer with fused backward Adam. On a regularization step, GNS uses PyTorch to retain the gradient of the opacity tensor returned by the renderer. It combines that gradient and the two opacity moments to compute the difference between the LiteGSAdam update with and without regularization. GNS applies 1.25 times this difference to all opacity logits after the rendering update, before pruning. The snippet sets `model.density.init_args.opacity_reg_adam_delta_scale`. GNS uses its configured regularization interval, weight schedule and budget.

The fused optimizer supports one FP32 pinhole view or one camera batch and one backward per optimizer step, image losses, optional RaDe maps and position-moment statistics. Camera poses are detached. Use the ordinary optimizer path for other raw-parameter regularizers, gradient accumulation and auxiliary backwards. Validation and standalone renders use ordinary projection and SH.
