# Oeiras Reality View

*Image Processing and Vision · Part III · Instituto Superior Técnico · 2026*

Reality View reconstructs a **209.61 m drive through Oeiras, Portugal**, from vehicle telemetry and **12,957 frames** recorded by six Tesla cameras. The reconstruction combines **3D Gaussian Splatting** for façades, a photographic road mesh and vehicle trajectories estimated in world coordinates.

<p align="center">
  <img src="viewer/oeiras.gif" width="704" alt="Chase view of the white Model Y approaching a pedestrian crossing in the reconstructed street in Oeiras">
  <br>
  <em>3D replay in Oeiras. The viewer renders the road, façades and traffic separately.</em>
</p>

[Local replay](#local-replay) · [Reconstruction](#reconstruction) · [Source layout](#source-layout) · [Results](#results) · [Reproducibility](#reproducibility) · [Credits and licences](viewer/CREDITS.md)

## Local replay

Playback requires **Python 3.10+**, a browser with **WebGL 2** and the private archive **`PIV_PART3_DEMO_FINAL.zip`**. The scene and photographs are distributed separately from the source code.

The archive’s `PART3/CODE/demo/` directory belongs beside `main.py`, under `Projeto/Parte3/` in MEEC-PIV or at the repository root in the portfolio. The server runs from the directory containing `main.py` and uses only the Python standard library.

```bash
python3 main.py demo
```

The [local viewer](http://127.0.0.1:8938/) opens in orbit mode. These links work while the server is running.

| View | Scene details |
| --- | --- |
| [Chase · 22.39 s](http://127.0.0.1:8938/?view=chase&t=22.3868) | A car approaches the red corner building. A motorcycle stands to the right of the Tesla. |
| [Six cameras · 22.39 s](http://127.0.0.1:8938/?view=chase&t=22.3868&grid=1) | The front and right pillar cameras show the corresponding detections. The 3D models represent vehicle categories. |
| [Photograph and 3D · 22.39 s](http://127.0.0.1:8938/?view=compare&t=22.3868) | The **Fotografia** slider compares the rectified front image with the rendering at the interpolated camera pose. |
| [Virtual tour · 23.20 s](http://127.0.0.1:8938/?view=tour&t=23.2) | The gap beside the yellow façade reveals a side street missing from the reconstruction. |

**Space** starts or pauses playback. **H** hides the controls and **Esc** restores them. In **Livre** mode, **WASD** moves the camera and **Q/E** adjusts its height.

## Reconstruction

**Metric geometry.** [Temporal stereo](geometry/part2.py) estimates motion from SIFT correspondences. Telemetry supplies metric scale. A third view checks triangulated points before fusion into a registered cloud of **9,817,805 points**. The reported distance follows the estimated 3D trajectory across 128 replay keyframes.

**Static street.** [YOLO masks](perception/detection.py) exclude people and vehicles, including parked cars, from static textures. [Calibrated projection](shared/cameras.py) pairs each photograph with its pose and mask. Five cameras supply the [road texture](reconstruction/road.py). A separate mask identifies inferred colour.

[Façade surfaces](reconstruction/surfaces.py) guide the placement and orientation of [3D Gaussians](reconstruction/gaussians.py). The [appearance model](reconstruction/training.py) fits first-order spherical harmonics to capture how colour changes with viewing direction. The fit uses the front, right pillar and both repeater cameras. Rear timing remains uncertain, and too few left-pillar matches survived geometric verification.

**Traffic.** A parked car moves across the image as the Tesla passes it. The [trajectory estimator](perception/motion.py) tests whether a fixed position in the street explains that motion. It projects the eight corners of a 3D cuboid into the original images. Physical constraints and box overlap with held-out detections guide selection between stationary and constant-velocity models. For longer manoeuvres the estimator also tests cubic splines. Ambiguous tracks remain unclassified.

## Source layout

[`main.py`](main.py) provides a single entry point for playback, verification and reconstruction. Each command loads only the modules it needs.

| Directory | Responsibility | Source files |
| --- | --- | --- |
| [`geometry/`](geometry/) | Person 1 · Calibration, camera poses and metric point cloud | [part2.py](geometry/part2.py) |
| [`reconstruction/`](reconstruction/) | Person 2 · Façades, road, Gaussian fitting and scene export | [surfaces.py](reconstruction/surfaces.py), [road.py](reconstruction/road.py), [gaussians.py](reconstruction/gaussians.py), [training.py](reconstruction/training.py), [export.py](reconstruction/export.py) |
| [`perception/`](perception/) | Person 3 · Segmentation, tracking and vehicle trajectories | [detection.py](perception/detection.py), [motion.py](perception/motion.py) |
| [`shared/`](shared/) | Shared camera models, frame association and data access | [cameras.py](shared/cameras.py), [utils.py](shared/utils.py) |
| [`viewer/`](viewer/) | Person 2 · Interactive replay and traffic visualisation | [app.js](viewer/app.js), [scene.js](viewer/scene.js), [overlays.js](viewer/overlays.js) |

## Results

### Façade appearance

With geometry and filtering fixed, view-dependent colour improved all three metrics on average. The comparison used the same visible wall regions in **49 of 52 reserved photographs** before simplification for the browser.

| Colour model | RGB MAE ↓ (8-bit levels) | PSNR ↑ (dB) | SSIM ↑ |
| --- | ---: | ---: | ---: |
| Constant RGB | 26.69 | 17.34 | 0.536 |
| First-order spherical harmonics | **25.16** | **17.79** | **0.545** |

Three photographs lacked sufficient wall coverage. The remaining 49 were withheld from colour fitting, although 14 contributed to the initial textures. The scores exclude missing surfaces, so they cannot measure scene completeness.

### Road continuity and vehicle motion

- **Road seams.** Across 39,762 adjacent texel pairs on former seams, the fraction with a greyscale jump above 15/255 fell from **16.21%** to **3.56%** after reprojection and **1.02%** after colour balancing. The smoother texture also lost fine detail.
- **Vehicle projections.** On 32 paired projections, motion correction reduced median box-centre error from **49.31 to 24.42 pixels**. For stationary vehicles, the error rose from **34.11 to 36.99 pixels**. A fixed world position can still be biased.

## Reproducibility

The [viewer](viewer/app.js) loads **931,594 Gaussians** by default. The [detailed scene](http://127.0.0.1:8938/?model=finalsh) retains the **1,422,471 Gaussians** used for the wall comparison.

<details>
<summary><strong>CPU export and replay verification</strong></summary>

The reference environment uses Python 3.10 with both `demo/` and `inputs/` from `PART3/CODE/` beside `main.py`.

```bash
python3 -m pip install -r requirements.txt
python3 main.py run
python3 main.py motion verify
```

The [exporter](reconstruction/export.py) rebuilds `finalsh.npz`, `finalsh.ply`, `lightsh.ply` and `road-study.glb` in `results/rebuilt/` from saved geometry and fitted coefficients. It checks each file against its reference SHA-256 digest. The motion check verifies calibration, timestamps, poses, track identities and stationary vehicle positions.

Reconstruction from raw recordings additionally requires calibration data, intermediate observations, model weights and a CUDA environment for Gaussian fitting. The [command-line interface](main.py) lists the individual stages through `python3 main.py --help`.

</details>

The browser uses Three.js and Spark. [Credits and licences](viewer/CREDITS.md) cover the viewer adaptations, traffic models and Model Y Juniper.
