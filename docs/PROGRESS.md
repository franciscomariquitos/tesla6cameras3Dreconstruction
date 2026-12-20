# Oeiras checkpoint log

Run commands from the root with the project venv active and PYTHONPATH unset for that shell (host ROS plugins conflict with pytest). Private artifacts live under results/oeiras.

## 1 · Inputs and synchronization

Read the V3 processing snapshot before implementation. Reuse its rig order, BBBi packet fields, OpenCV mappings, optimized pose archive and textured GLB. Keep V1 separate. Inspected FaceNinja, DashSplat and Open Reality View. No reference changes.

Implemented and ran the equivalent of `python -m src audit` on both recordings. Both start with back nine SEI IDs ahead. Clip 1 front misses ID 81144 and has 2156 pictures. Both CSVs agree with packet fields. See inventory.json and manifest/ for per-stream and per-ID details. Three ingestion tests passed. Next implement pose and camera adapters.

## 2 · Trajectory and rig

Ran `python -m src poses`. The 181 pictures cover 16.9983–21.9994 s and 19.205536 m of integrated travel. Inspected trajectory.png. GPS comparison RMS is 0.127516 m over this window. Verified the 36 V3 timestamps and IDs, composed camera poses and all six scaled intrinsics. Eight tests passed. Next export the synchronized mesh scene.

## 3 · Local interactive export

Ran `python -m src build`. V3 yields 169 timestamped photos, the original GLB and 271956 RGB samples exported via the original FaceNinja SPZ writer. Independently converted the 51655-point V1 PLY, which includes extreme coordinates and remains unregistered. Chrome with SwiftShader passed playback, scrub, modes and layer checks. Reviewed four screenshots. Chase framing needed more room for the car. Nine pytest cases now pass including a synthetic MP4-to-viewer export. Next run short front segmentation and tracking on CPU.

## 4 · Segmentation and tracking

Four-frame CPU smoke test then 57 front images across the V3 span. Inspected annotated images and raw masks. Found a false stop-sign prediction on a round prohibitory sign. Do not treat detector outputs as confirmed landmarks. All 57 validity masks are binary and native-sized. Eleven tests passed. Next use ground contact for tracked movable classes and test a photographic atlas.

## 5 · Metric candidates

Ran `python -m src localize`. Of 170 detections, 40 gave tracked contacts within range and sensitivity thresholds. A motorcycle was provisionally classified stationary. A car remains unknown. No forced moving labels or landmark positions. Analytical motion, intersection and triangulation tests now include separate finite perturbation and out-of-range rejection cases.

## 6 · Ground atlas

Tested 2, 5 and 10 cm texels. At 5 cm, 57 front images cover 86.45% of a 3.2 m wide corridor around V3 poses. Added eight images per other camera, then increased rear to 15 after finding a gap. All corridor cells now have at least one projection. Pillars contribute zero under the current visibility policy. This is projection coverage only. Inspected coverage and colour. Fifteen tests passed.

## 7 · Renderer integration

Attached the photographic atlas and two amber model tracks. Checked them with and without the V3 environment. Added temporary shader cutouts at estimated locations to reduce duplicate renderings, and a 1 m ground reference when estimates are visible. Replaced an unreliable line grid with a shader after screenshot inspection. Sixteen tests and the local Chrome test passed. Next check V3 reprojections, reconstruction handoff, final docs and reproducibility.

## 8 · Reconstruction handoff

Ran `python -m src prepare`. Exported 104 rectified views with static masks, K and camera transforms. Replayed all 14737 V3 observations, matching archived reprojection residuals within 1.5e-12 px. The standalone V3 dense_pair test (16.9983 and 17.501 s) produced 7942 supported samples and 8741 faces. Inspected pair/preview.jpg. Its output stays separate from the viewer. Eighteen tests passed. Added an untested 12 GB CUDA profile and backend interfaces.

## 9 · Calibrated front comparison

Rebuilt 169 raw and rectified photos. In Compare mode the OpenCV intrinsics and full camera transform control the WebGL perspective, with a draggable image/mesh wipe. Chrome test passed and screenshots show alignment of the sign and façade, missing background and incomplete street surfaces. This view hides display extras to isolate V3.

## 10 · Cross-artifact validation

Verified 338 exported JPEGs, native masks for 104 camera images and their 215 instance masks against synchronized source records. All frames retained correct IDs, source timestamps, poses and speeds. Integrated clip 2 independently (450 images, 63.827 m). Added a standalone PLY conversion command. Twenty-one tests pass with the private data and demo present. See OVERNIGHT_REPORT.md for commands and limitations.

## 11 · Final launch

Ran the loopback launcher and the Chrome check against port 8802. Added a 12-entry photo decode cache after a cancelled image request during fast seeking. The repeat test checks the displayed JPEG against the selected SEI ID and passed. The runnable entry point is `./scripts/demo.sh`. See README.md and docs/OVERNIGHT_REPORT.md for details.

## 12 · Responsibility refactor

Moved shared infrastructure and Person 2 code into explicit packages. Added the private Person 1 geometry handoff directory and updated the ownership, roadmap and data contract. The 21 existing tests and local Chrome check passed. The pre-refactor local tag is `piv-part3-pre-responsibility-refactor`. See [the refactor report](REFACTOR_REPORT.md) for path mapping and regression checks.

## 13 · Person 1 bundle and mask delivery

Flattened the approved layout into seven Person 2 modules, three shared modules and the existing CLI. Moved the definitive handoff to root person1_input/. The Person 1 profile validates calibration and exact frame associations and disables the V3 environment and diagnostic inputs. Added a MAT/NPZ adapter and generated a three-file synthetic example under results/person1-example/.

Exported 104 byte-identical exclusion masks under results/oeiras/person1_masks/. The manifest records the native distorted domain, SEI, integer PTS, time base and mask polarity. The existing movable-class rule remains in effect. Detection-only and joint tracking smoke runs each processed two front images in an isolated output directory.

Twenty-seven tests passed. Rebuilt and attached V3 in an isolated output directory. The timeline, semantic overlay, SPZ, road texture and GLB matched the existing export byte-for-byte. Chrome validation passed and the Compare screenshot was inspected. Original dataset checksums and reference repository status matched the pre-refactor snapshot. The variable line count reflects the new contract, validation and mask delivery.

## 14 · Gaussian Splatting Phase 1

Audited 36 synchronized V3 rig knots and replayed the original BA observations. Prepared the front-only experiment with 24 train, six eval and six guard views and 1,765 BA seed points. Inspected native-domain reprojection comparisons and removed three distant seed candidates with the documented 80 m range gate. Separate geometrically valid and object-exclusion masks support paired loss experiments. The CPU dataset and mask-gradient checks passed. Local CUDA was unavailable and the local NetBird daemon required login. The CUDA training commands are ready for a future device check. See [the Phase 1 report](GAUSSIAN_PHASE1.md).

## 15 · Three-person integration · 17 December 2026

Rollback tag pre-three-person-b812c5c preserves the clean Phase 1 state. The original feature tip descends from local main. Moved segmentation, tracking and localization from src/person2 to src/person3, along with mask delivery and semantic checks. Kept tracking and trajectory estimation together with Person 3. Split Phase 1 preparation out of reconstruction.py without changing the trainer or experiment. Added geometry fingerprints, optional saved mask reuse, a portable object stream and catalog selection in an isolated V3 scene. The new [responsibility table](../README.md#ownership) supersedes older assignments.

The existing 31 tests and three synthetic interface tests passed. Replaying preparation with the saved front masks reproduced all generated files byte-for-byte, including the seed, splits, lossless masks and images. Two historical inspection composites were separate. Both datasets passed the CPU check. No inference experiment, training or remote session ran.

The original and separately built V3 exports passed loopback Chrome checks. Inspected Chase, Compare and estimated traffic. Existing mesh holes and provisional orientation remain visible. Verified 169 timeline rows and two rendered tracks against prior values, plus 338 photos, 271,956 RGB samples and native masks. The catalog exercise reused the existing CC0 sedan and staged front predictions in a private test export. No new models were created. New delivery validation checks recording, camera, exact stream timing and geometry version. A synthetic fixture checks missing data. No definitive geometry or new student delivery was available.

Person 1 next supplies validated geometry. Person 2 next checks the GPU environment for Phase 2 under separate authorization. Person 3 next evaluates detection, tracking and localization, improves motion and associations, and maintains the model library. [Collaboration and private artifacts](COLLABORATION.md) covers publication and course integration. Neither remote was changed.

Final checks used the installed project environment. A staged source copy with the public encoder, traffic templates and Node modules but no private inputs passed 32 tests and skipped the two real-data tests. Hosted CI has not run. All 133 replay files matched the checkpoint, all 684 original web and Phase 1 checksums remained unchanged and all 104 regenerated exclusion PNGs matched the previous handoff. Six camera streams contained 215 detections. Ruff E9 and F checks passed. Broader style suggestions remain outside the scope of this change.

The pre-publication scan covered the 15 reachable commits and 171 file blobs before integration. No tracked private binary, oversized file, credential or private endpoint was identified. A coordinate-like numeric match was a camera matrix in the course context. Review commit identities and course metadata before sharing. Only the obsolete extraction path in the original Oeiras instructions was updated. Corrected the local environment launchers after the folder rename.

## 16 · Juniper ego vehicle

Installed the credited CC BY-NC 4.0 Tesla Studio GLB locally and attached it to both Oeiras exports. The viewer applies white paint, ego-axis conversion and ground-centred placement at display time using the existing trajectory and illustrative longitudinal offset. Chrome verified the Juniper and the generic fallback with an invalid GLB. The real scene validation and all 34 tests passed. See the [installation and provenance notes](PERSON2_ROADMAP.md#future-reality-view-improvement--2025-model-y-juniper).

## 17 · Final submission

The commented submission is in [the reproduction guide](REPRODUCTION.md). It reproduces the accepted 209.61 m replay using the separate private demo package. The earlier development modules, tests and input contracts remain available in their original locations.

## 18 · Project entry point

Run `python main.py demo` directly from `Projeto/Parte3/`. The final viewer is in `viewer/`. The [earlier V3 workflow](DEVELOPMENT.md) still uses its own files in `src/person2/viewer/`. The private archive keeps its original layout.
