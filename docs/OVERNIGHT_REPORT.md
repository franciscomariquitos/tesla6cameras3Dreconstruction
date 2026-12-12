# Oeiras Reality View · session report

12 December 2026 · Europe/Lisbon · local CPU run

## Outcome

The interactive demo in results/oeiras/web plays **16.0012 to 30.0023 seconds of recording 1**. It follows 36 supplied provisional V3 pose knots over approximately 49.26 m and displays 169 front photographs at their actual times. The base geometry is the supplied V3 textured GLB. SHA-256 comparison confirmed that the copy is byte-identical. The geometry is incomplete and its absolute accuracy remains unknown.

The browser adds chase, top-down, orbit, free and calibrated comparison modes, a raw front inset, telemetry speed, pause, rate, seek, path, photographic road, RGB samples and optional estimated traffic. The Compare wipe shows rectified footage and a rendering from the corresponding camera pose. It is the most direct way to inspect residual errors.

[Chase](../results/chase.jpg) · [Compare](../results/compare.jpg) · [Mesh projection](../results/reprojected.jpg) · [Traffic](../results/semantic.jpg) · [Points](../results/points.jpg)

## Launch and reproduce

For the completed workspace, run the following from the root and open [Oeiras](http://127.0.0.1:8802/). Use [19.50 s](http://127.0.0.1:8802/?t=19.5) and [28.00 s](http://127.0.0.1:8802/?t=28) with Est. objects enabled. The [README](../README.md) includes setup and interaction details.

```bash
./scripts/demo.sh
```

These are the reproduction commands for the final CPU artifacts. Each stage can be resumed from its saved inputs. Use only a machine authorized for the private data.

```bash
source .venv/bin/activate
unset PYTHONPATH
export MPLCONFIGDIR="$PWD/results/mpl" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4
python -m src audit
python -m src poses
python -m src poses --profile configs/clip2-poses.json
python -m src build
python -m src infer
python -m src localize
python -m src atlas --front-only
python -m src atlas
python -m src attach
python -m src prepare
python -m src spz --ply data/pointclouds/v1/global_raw.ply
python -m src validate
python -m pytest -q
python scripts/check_web.py
./scripts/demo.sh
```

During development, the first audit called the same audit function from Python before the CLI existed. The inference passes used `python -m src infer --limit 4`, then front-only defaults, then `python -m src infer --cameras back left_repeater right_repeater left_pillar right_pillar`, then `python -m src infer --cameras back` after reducing the rear stride. The final configuration consolidates the selection. The front-only atlas was measured before the other views were enabled. The final viewer was rebuilt and attached after adding comparison photos. The original FaceNinja synthetic installation was left intact.

Other checks included `python -m pip check`, `ruff check --select E9,F,I src scripts tests`, `node --check viewer/app.js`, `node --check viewer/overlays.js`, `node scripts/check_viewer.mjs` against the real launcher, and SHA-256 checks on the GLB and model weights. Ruff was a development tool. All code and document checkpoints were committed locally. No push, project upload, remote login or GPU job occurred.

## Measured inputs and synchronization

Both archives contained six AVC streams. The inventory covers 51 input files under the configured raw, calibration, telemetry and reconstruction folders. Decoder output was paired to packet metadata by PTS. Cross-camera matches used unique SEI identifiers. The first rear identifier was **9 greater than front on both clips**.

| Recording on 2026-12-04 | Front pictures | Rear pictures | Left / right repeaters | Left / right pillars | Six-camera matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| 15-14-37 | 2156 | 2165 | 2158 / 2158 | 2157 / 2157 | 2147 |
| 15-15-38 | 450 | 458 | 451 / 451 | 450 / 450 | 441 |

On clip 1, front has 2157 packets and 2156 decoded pictures and skips ID 81144. No repeated or reversed decoded IDs or non-increasing PTS were found. Both original CSVs agreed exactly with the corresponding fields in their own camera packets. Comparing different cameras at common decoded IDs still showed small differences. For example, on clip 1 front versus right pillar, RMS differences were 0.1689° heading and 0.00767 m/s speed. A common identifier alone cannot validate exposure simultaneity.

## Trajectory and calibration

| Provisional telemetry result | Samples | Travel | Displacement | RMS difference from local GPS |
| --- | ---: | ---: | ---: | ---: |
| [Clip 1 window](../results/oeiras/poses/2026-12-04_15-14-37/trajectory.png), 16.9983–21.9994 s | 181 | 19.2055 m | 19.1898 m | 0.1275 m |
| [Clip 2](../results/oeiras/poses/2026-12-04_15-15-38/trajectory.png), 0–12.4596 s | 450 | 63.8274 m | 63.3296 m | 0.2069 m |

Neither run needed measurement interpolation. GPS and SEI integration share telemetry sources. The numbers quantify agreement only. Clip 2 has no supplied registered environmental reconstruction. Its poses are independent.

All 36 V3 sequence numbers and times matched across cameras. The loader verified all 216 composed poses and six processing intrinsics. Reprojecting 3500 stored V3 landmarks at 14737 observations reproduced a median of 0.433355 px and p90 of 1.974555 px at 960 × 622. Maximum absolute difference from the archived residuals was 1.50 × 10⁻¹² px after rounding up. This establishes adapter consistency on fitted observations. It gives no independent error bound.

## Semantics and localization

CPU YOLO26n-seg with 960 px inference and confidence 0.22 processed 57 front, 15 back and 8 images per side camera. All 104 native binary validity masks passed polarity and union checks against 215 instance masks. The 170 front predictions included 113 car, 20 truck, 16 motorcycle, 3 person, 17 stop sign and 1 traffic light labels. These counts include repeated observations. BoT-SORT assigned 149 front detections to 8 local IDs. No tracking accuracy is claimed.

[Annotated frame](../results/oeiras/inference/2026-12-04_15-14-37/front/preview/80685.jpg) · [Validity mask](../results/oeiras/inference/2026-12-04_15-14-37/front/valid/80685.png) · [False sign example](../results/oeiras/inference/2026-12-04_15-14-37/front/preview/80811.jpg)

Front localization retained 40 of 170 predictions. The other cases comprised 33 without an ID or contact, 55 with invalid or out-of-range rays, 11 with invalid perturbed rays and 31 exceeding the sensitivity threshold. Range was limited to 36 m. The threshold was a 4 m shift under separate perturbations of ±0.5° pitch, ±5 cm height and ±3 raw image rows. These engineering thresholds have no statistical confidence interpretation.

- The motorcycle had 13 supported contacts between 16.7572 and 20.2490 s. Its robust apparent speed was 0.099 m/s and its provisional label is stationary.
- The car had 27 contacts between 23.0069 and 30.0023 s. Its apparent speed was 0.487 m/s. Motion remains unknown. No moving track passed the configured criteria.
- The estimator uses V3 plane 0. Physical dimensions and heading fallback use templates and the ego direction. The SUV model is a CC0 illustration. The original ego asset has unverified provenance. There are no reliable pedestrian, traffic light or stop sign poses in this run.

## Road and reconstruction

| Texel spacing | Front-only observed area | Final projected area | Area with at least two observations |
| --- | ---: | ---: | ---: |
| 2 cm | 143.227 m² | 165.660 m² | 153.098 m² |
| 5 cm | 143.220 m² | 165.675 m² | 153.123 m² |
| 10 cm | 143.210 m² | 165.680 m² | 153.060 m² |

At 5 cm, 86.45% of the provisional 3.2 m wide corridor had front support. With eight samples per other camera, coverage reached 97.20%. A visible gap prompted an increase to 15 rear samples. Every final corridor cell had at least one valid projection. Both pillar cameras contributed zero texels under the chosen crop and corridor. The coverage metric measures projections only. Pavement identity and geometric accuracy remain unverified. The viewer uses the 2 cm texture. Real colour seams, shadows and some sidewalk remain visible. Missing pixels outside support are transparent.

The default point layer contains 271956 RGB samples of V3 triangles. The 51655-point V1 PLY was separately converted with FaceNinja's exporter and excluded from V3 because of its unrelated coordinates and extreme outliers. No Gaussian fitting ran.

The [reconstruction handoff](../results/oeiras/handoff/views.json) indexes 104 rectified photographs and validity masks with intrinsics and world transforms. One CPU [dense pair preview](../results/oeiras/handoff/pair/preview.jpg) reused V3 dense_pair for IDs 80496 and 80514. Optimized camera-centre separation was 1.9371 m. The routine returned 7942 supported samples, 8741 faces, median depth 22.71 m and median internal reprojection 0.309 px after a 0.378° rotation correction. Its mask intersection is conservative. The preview expands samples for visibility. The underlying NPZ and untrained SPZ retain only accepted samples. This test is separate from the course solution and did not update V3.

## Validation, failures and limitations

- **21 pytest cases passed**, including a synthetic MP4 and PLY export through the replacement rig, explicit transform and timing tests, and checks of the available real scene. The full validator checked 338 JPEGs, all exported poses and speeds, the SPZ header and the native validity masks. The largest exported frame spacing was 0.1017 s.
- Headless Google Chrome with software WebGL passed playback, pause, scrubbing, five view modes, semantic overlays, independent layer switches and calibrated comparison. Inspected screenshots of the actual real-data renderer. No performance guarantee or hardware GPU benchmark is implied.
- Initial pytest startup failed because an unrelated ROS plugin lacked lark. Project pytest disables plugin autoload. A fixture used the wrong speed key, and a perturbation test expected the wrong rejection cause. Both were corrected. The original chase framing cropped the SUV, the line grid failed near the camera, and fast seeking cancelled an image request. Adjusted framing, switched to an analytic grid and added bounded image decoding with a sequence check. The repeat browser run passed.
- The V3 scene contains holes, texture tears, duplicated or missing geometry and poor surfaces near the ends. Shader cutouts can remove too much geometry or leave traffic remnants. The atlas can include pixels from undetected objects. The detector mislabeled a round prohibitory sign as a stop sign. The viewer includes procedural object support, but no invented landmark or pedestrian poses were added.
- No definitive Person 1 geometry, independently measured road heights, annotated tracking reference or validated multicamera object association was supplied. The general AVC reader targets the observed Tesla format. The model and sparse observations were tested on this dataset only.
- Future dense MVS, TSDF fusion, cleaning, textured meshing and Gaussian optimization have interfaces. They have no new full production backend here. The RTX 3060 profile is untested. The next priority is validating road-relative pose and wheel contacts against held-out measurements. See [next steps](NEXT_STEPS.md).

## Changed project files

| Area | Files |
| --- | --- |
| Setup | .gitignore, pyproject.toml, requirements.txt, requirements-semantic.txt, package.json, package-lock.json, configs/oeiras.json, configs/clip2-poses.json, configs/rtx3060.json |
| Core | src/__main__.py, src/common.py, src/ingest/tesla.py, src/geometry/{rig,trajectory,localize}.py, src/validation.py |
| Semantics and scene | src/segmentation/instances.py, src/tracking/tracks.py, src/ground/atlas.py, src/export/{scene,overlays}.py, src/reconstruction/handoff.py |
| Browser | viewer/index.html, viewer/style.css, viewer/app.js, viewer/overlays.js, scripts/demo.sh, scripts/check_web.py, scripts/check_viewer.mjs |
| Tests | tests/test_{ingest,geometry,export,instances,localize,atlas,handoff,real_scene}.py |
| Notes | README.md, AGENTS.md, docs/{ARCHITECTURE,ATTRIBUTION,DATA_CONTRACT,PROGRESS,NEXT_STEPS,OVERNIGHT_REPORT}.md |

The private web export is about 175 MB. Data, dependencies, plots, screenshots and weights stay outside Git. The original project notes, datasets and reference code were preserved.
