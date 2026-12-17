# Oeiras Phase 1 · Gaussian Splatting readiness

17 December 2026 · Europe/Lisbon

The front-camera dataset uses 36 exact V3 rig knots between 16.0012 and 30.0023 seconds of recording 1. Both experiments start from the same **1,765 original V3 bundle-adjustment points**. The first run will optimize fixed-count anisotropic Gaussians with gsplat. GPU execution is pending.

[Dataset index](../results/oeiras-gs-phase1/dataset.json) · [Training manifest](../results/oeiras-gs-phase1/train.json) · [Held-out manifest](../results/oeiras-gs-phase1/eval.json) · [Guard manifest](../results/oeiras-gs-phase1/guard.json) · [Audit](../results/oeiras-gs-phase1/audit.json)

## Geometry audit

- The camera archive is data/pointclouds/v3/poses_e_intrinsecos.npz. The original points come from data/pointclouds/v3/diagnostico/sparse_bundle_adjustment.npz. It includes 3,500 fitted landmarks and 14,737 indexed BA observations. V1, V3 GLB samples and the earlier dense-pair preview did not enter the seed.
- The shared rig loader verifies six cameras, processing intrinsics and all 216 stored camera transforms against T_world_ego @ T_ego_cam. The recorded SEI IDs agree across cameras at all 36 knots and match the synchronized manifest. Every exported front frame is decoded using the exact integer PTS. The front time base is 1/10000 s. The audit JSON lists all six native calibration matrices, distortion vectors, extrinsics and per-camera residual summaries.
- The front camera has 2896 × 1876 native pixels and OpenCV pinhole distortion. Its focal lengths are 3554.156 and 3608.229 px, with principal point (1403.563, 960.429) px and k1 = −0.336146. The other five cameras use the archived 1448 × 938 fisheye calibration and are included only in the audit.
- Replaying the stored BA observations at 960 × 622 gave **0.4334 px median**, **1.9746 px p90**, and a maximum difference of **1.49 × 10⁻¹² px** from the archived residuals. The front portion replayed in the native distorted domain gave **1.0511 px median** and **3.9584 px p90**. These are fitted observations. The distance between successive V3 front camera centres sums to **49.2567 m**, compared with **49.2164 m** from trapezoidal integration of front SEI speed at decoded timestamps. The difference is 0.0403 m, or about 0.08%. This is scale consistency with the telemetry used to seed V3. Independent metric accuracy remains unknown.

[Trajectory and seed alignment](../results/oeiras-gs-phase1/alignment.png) · [Original-frame reprojection at 22.8126 s](../results/oeiras-gs-phase1/diagnostics/reprojection-80705.jpg) · [Exclusion preview](../results/oeiras-gs-phase1/diagnostics/mask-80690.jpg)

## Pixels, transforms and seed

1. **Camera pose.** The V3 local world is Z-up and metric. The rig uses forward, left, up. The optical frame uses right, down, forward. Compose the camera-to-world matrix as T_world_cam = T_world_ego @ T_ego_cam and store both the matrix and its inverse. The renderer uses the inverse with OpenCV axes. Keep the original metric coordinates and origin.
2. **Rectification.** Scale native K by diag(960/2896, 622/1876, 1). The shared OpenCV camera adapter builds a rectified-to-native map using the archived lens coefficients. Remap directly from the decoded source with bilinear RGB sampling. Output images are lossless 960 × 622 sRGB bytes. Store the rectified K with zero distortion implied. At the gsplat v1.5.3 boundary only, add 0.5 to each principal-point coordinate to match the kernel's half-integer pixel centres. [Rasterizer sampling convention](https://raw.githubusercontent.com/nerfstudio-project/gsplat/v1.5.3/gsplat/cuda/csrc/RasterizeToPixels3DGSFwd.cu)
3. **Reprojection.** For each stored front observation, transform its V3 point to optical coordinates and project through the native distorted model. Separately take the archived rectified observation through the inverse BA K to obtain a ray, then project that ray through the same native distorted model. The diagnostic pairs the original image with cyan observation rings and orange prediction dots. Both projected locations are computed in native pixels before resizing the preview. Only stored correspondences are plotted.
4. **Seed.** Select points with support from a training front observation at most 2 px from its BA projection on the BA image grid. Require image support and at least one such observation within 80 m Euclidean distance of the camera. The initial plot revealed three distant points beyond the range of this short experiment. The 80 m bound dropped all three, leaving 1,765 of 1,768 eligible points. Preserve the selected world coordinates. Initialize RGB from the median of eligible rectified training observations only. Both variants use the same colours and geometry, including the same colour samples under object masks. The intervention is restricted to training loss. The seed_sources.json index records the originating SEI IDs. The seed.npz and pointcloud.ply files hold the initialization data.
5. **Masks.** Run the existing YOLO26n-seg exclusion policy on the 36 exact front IDs in an isolated output directory. Original distorted exclusion PNGs retain the existing movable-class policy and 8 raw-pixel margin. Use the same rectification map as RGB. A rectified pixel is geometrically valid if the entire bilinear footprint is inside the source. It is statically valid if all four raw mask pixels in that footprint are 255. This prevents a mixed excluded source sample from contributing through interpolation. The resulting two mask layers are binary and align exactly with the rectified images. Object masks exclude **3.03%** of valid training pixels. They can miss objects and can include parked vehicles.

## Paired experiments

The split uses 24 training, six evaluation and six guard views. There are three adjacent pairs of evaluation views. One neighbouring knot on either side of each pair is a guard. Guard frames contribute neither loss nor seed colour. The split uses indices in [the Phase 1 profile](../configs/gs-phase1.json) mapped to exact SEI IDs. Held-out IDs are 80532, 80546, 80690, 80705, 80849 and 80863.

| Variant | Training pixels | Held-out scoring |
| --- | --- | --- |
| Baseline | All geometrically valid pixels | MAE and PSNR on valid support and on common static support |
| Masked | Geometrically valid pixels that also pass object exclusion | Same images, masks and metrics as baseline |

Both variants start from identical parameters and use the same seed, ordered random training views, black background, fixed cameras and learning rates. Initial quaternion is identity in wxyz order. Initial isotropic standard deviation is nearest-neighbour distance clipped to 0.01–1 m. Initial opacity is 0.15. Means, log scales, rotation, opacity logits and view-independent RGB logits are optimized with Adam. The differentiable rasterizer alpha-composites projected anisotropic Gaussians. The trainer selects supported RGB values before the L1 subtraction and mean. A CPU gradient test verifies that excluded values, even NaN targets, do not affect the loss or receive a photometric gradient. Pixelwise L1 avoids ambiguous SSIM windows at masked boundaries. Each view is read on demand and a single view is rendered per step. Fixed Gaussian count, no spherical harmonic progression and no densification keep the pilot small. GPU kernel reproducibility across environments has not been measured.

The evaluation holds out target images from optimization and colour initialization. V3's poses and points were fitted using observations from the clip, including held-out knots. This is a within-trajectory image evaluation with a shared fitted geometry prior. Independent-trajectory generalization remains untested. Expect forward-motion ambiguity, holes from the sparse seed, potential motion ghosts, imperfect masks and weak coverage outside the front views. Trained splat integration with the viewer comes after Phase 1.

## Backend choice

| Backend | Implications for Oeiras |
| --- | --- |
| **INRIA Graphdeco 3DGS** | Research reference. The standard loader expects supplied COLMAP-format pinhole cameras and points or another supported scene format. Converting supplied poses avoids running SfM, but requires format conversion and a trainer change for per-valid-pixel normalization and comparable evaluation. Current upstream applies alpha to the rendered image before its normal L1/SSIM path. Its README cites 24 GB for paper-quality settings and suggests controlling densification for smaller cards. The research and evaluation license accompanies the reference. [Repository and hardware notes](https://github.com/graphdeco-inria/gaussian-splatting) · [Training source](https://raw.githubusercontent.com/graphdeco-inria/gaussian-splatting/main/train.py) · [License](https://raw.githubusercontent.com/graphdeco-inria/gaussian-splatting/main/LICENSE.md) |
| **gsplat 1.5.3** | Recommended for the first run. Its Python API accepts the supplied world-to-camera matrices and full K. Its packed CUDA renderer allows a small one-view loop, with the loss and two masks controlled in our code. The library paper reports lower memory on its benchmarks. Actual peak use on the RTX 3060 remains unmeasured. Use the rectified pinhole path first. Distorted optics and rolling shutter can be evaluated separately later. [Release](https://github.com/nerfstudio-project/gsplat/releases/tag/v1.5.3) · [Pinned rasterization API](https://raw.githubusercontent.com/nerfstudio-project/gsplat/v1.5.3/gsplat/rendering.py) · [gsplat paper](https://arxiv.org/abs/2409.06765) |

Local reference audit covered these pinned clones:

- **DashSplat 56c652f.** Its ingestion, masks, and studies on Tesla optics provide guidance for sync, bounded memory and later treatment of fisheye and rolling shutter. Its full rig and experimental training path remain separate.
- **Open Reality View 80a0db0.** Its camera and mask data conventions and PyTorch splat preview are useful for cross-checks. The local rv/splat/raster_torch.py describes a simplified isotropic z-buffer preview, unsuitable as the training implementation for this comparison.
- **DIY Tesla FSD Reality View f85a15b.** Its tools/train_gs.py demonstrates parameterization, mask use and gsplat optimization. Its SSIM, exposure, fusion and MCMC choices are outside this first experiment. Existing FaceNinja SPZ preview tooling is available for future visualization of trained parameters. Phase 1 uses the authored trainer and keeps upstream code separate.

## Environment and commands

Local PyTorch is **2.14.1+cpu** with no CUDA build and zero available CUDA devices. The local nvidia-smi command could not communicate with a driver. The local NetBird daemon reported **NeedsLogin**, disconnected management and signal, and **zero connected peers**. The remote RTX 3060 itself remains unverified. No remote login, GPU installation or training occurred.

From the project root, using the existing CPU environment and audited video manifests:

~~~bash
MPLCONFIGDIR="$PWD/results/oeiras-gs-phase1/mpl" .venv/bin/python -m src prepare-gaussians --profile configs/gs-phase1.json
.venv/bin/python -m scripts.train_gaussians --check
.venv/bin/python -m pytest -q
~~~

If manifests are missing, run the existing audit command with the default Oeiras config first. Preparation uses the existing local YOLO26n segmentation weights. The tracked configuration holds the split and preparation thresholds. Generated images, masks, metadata and seed files remain under results/.

On an approved CUDA machine, verify the driver, device visibility and available memory. Use CUDA-enabled PyTorch with an installed gsplat 1.5.3 build compatible with that PyTorch and CUDA toolkit. Use the upstream release installation options for that environment. Keep the CPU environment as is. Transfer private data only through the project's approved workflow. To launch the matched pair later:

~~~bash
python -m scripts.train_gaussians --dataset results/oeiras-gs-phase1 --variant baseline --steps 300 --seed 42
python -m scripts.train_gaussians --dataset results/oeiras-gs-phase1 --variant masked --steps 300 --seed 42
~~~

Each run records the sampled frame order and software versions, saves fitted Gaussian parameters if successful, renders held-out views, reports both score domains and logs peak CUDA allocated and reserved memory. These commands have been validated through the CPU dataset and mask-loss checks. The CUDA render and backward pass remain the first on-device checkpoint. There are no training results yet.
