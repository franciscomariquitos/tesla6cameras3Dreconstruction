# Tesla six-camera 3D reconstruction · IST PIV Part III

## Final submission

The [commented source and reproduction guide](CODE/README.md) cover the 209.61 m Oeiras replay. Place the private `demo/` and `inputs/` directories inside `Projeto/Parte3/CODE/`. From `Projeto/Parte3`, run `python CODE/main.py demo` and open http://127.0.0.1:8938/.

## Earlier development version

We use synchronized Tesla recordings and telemetry to reconstruct urban geometry, its visual appearance and semantic objects in Oeiras. The working Reality View covers 16.0012–30.0023 s of recording 1 over approximately 49.26 m. It combines the provisional V3 mesh and poses with 169 front photographs, speed, a photographic ground atlas and two estimated tracks. The definitive reconstruction is pending.

## Ownership

| Owner | Files and scientific responsibility |
| --- | --- |
| Person 1 | src/person1/, person1_input/, scripts/person1_bundle.py, configs/person1.json and tests/test_person1.py. Calibration, distortion, SIFT, matching, robust geometry, poses, scale, triangulation, registration, ICP, global metric cloud and geometric validation |
| Person 2 · Francisco | src/person2/ground.py, reconstruction.py, gaussian_splatting.py, export.py and evaluation.py. Dense surfaces, meshing, textures, Gaussian preparation and optimization, visualization, evaluation and integration. Owns viewer/, package*.json, scripts/check_web.py, check_viewer.mjs, demo.sh and train_gaussians.py, configs/gs-*.json and team-v3.json, tests/test_{atlas,export,gaussian_phase1,handoff,real_scene}.py and the Phase 1 report |
| Person 3 | src/person3/segmentation.py, tracking.py, localization.py, model_library.py and evaluation.py. YOLO, instance and exclusion masks, per-camera and cross-camera tracking, object triangulation, localization, motion, dimensions, orientation, trajectories, models and semantic evaluation. Owns assets/, person3_input/, requirements-semantic.txt, configs/person3.json and tests/test_{instances,localize,mask_delivery}.py |
| Shared | src/__main__.py, src/shared/{io,recordings,geometry}.py, configs/{oeiras,clip2-poses,rtx3060}.json, tests/test_{geometry,ingest,team}.py, base dependencies, pyproject.toml, Git rules, CI, onboarding, history and contracts. Francisco coordinates integration. Review changes with affected owners |

The two Portuguese notes and historical reports preserve earlier assumptions. Use this checkout's root for all commands, including old extraction instructions. See [data interfaces](docs/DATA_CONTRACT.md), [course workflow, artifact inventory and portfolio export](docs/COLLABORATION.md), [architecture](docs/ARCHITECTURE.md), [attribution](docs/ATTRIBUTION.md) and [progress](docs/PROGRESS.md).

## Setup

Clone the [course repository](https://github.com/fcbranco/MEEC-PIV) and run the Part III commands from its project directory.

```bash
git clone git@github.com:fcbranco/MEEC-PIV.git
cd MEEC-PIV/Projeto/Parte3
```

Python 3.10, Node 22 and Chrome with WebGL2 are the tested environment. Skip installation for the existing prepared checkout. With a fresh clone create the environment and install the public dependencies. The synthetic export tests need the pinned FaceNinja encoder, notices and traffic templates. The reference commands below are for a fresh checkout only.

```bash
python3 -m venv .venv
source .venv/bin/activate
unset PYTHONPATH
export MPLCONFIGDIR="$PWD/results/mpl" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4
python -m pip install -r requirements.txt
npm ci --ignore-scripts --no-audit --no-fund
git clone --filter=blob:none --no-checkout https://github.com/faceninjahq/diy-tesla-fsd-reality-view.git references/diy-tesla-fsd-reality-view
git -C references/diy-tesla-fsd-reality-view sparse-checkout set --no-cone /tools/export_web3d.py '/assets/traffic/*.opt.glb' /LICENSE /NOTICE /LICENSES.md
git -C references/diy-tesla-fsd-reality-view checkout --detach f85a15bfb09632c1699358f60fde584cc8795bbe
python -m pytest -q
```

Install CPU torch for the loss test and Phase 1 check. Only Person 3 inference or a full mask regeneration needs torchvision, requirements-semantic and the locally supplied weights/yolo26n-seg.pt (SHA-256 `361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f`). Keep inference offline.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.2
python -m pip install -r requirements-semantic.txt
```

## Independent workflows

Use the [restricted snapshot](docs/COLLABORATION.md#restricted-artifact-inventory) under the paths in configs/oeiras.json. Keep data/, results/, references/, weights/ and private handoffs local. Stages replace their selected output files. Use fresh results directories for new runs. The standard demo and team test scene are separate.

### Person 1 · geometry

Use original recordings or the synchronized cache, inventory and manifests. The existing person1_masks/ export under results/oeiras/ needs no detector. Its raw PNGs keep 255 and exclude 0. Start with the synthetic adapter tests. For a real delivery include notes and validation with cameras.npz and pointcloud.ply. Use [the MATLAB or Python adapter](person1_input/README.md). Only run the last three commands with the corresponding real inputs. Audit decodes the original recordings.

```bash
python -m scripts.person1_bundle --example
python -m pytest -q tests/test_person1.py tests/test_geometry.py tests/test_ingest.py
python -m scripts.person1_bundle --cameras camera_export.mat --cloud registered.ply --notes delivery.md
python -m src audit --profile configs/person1.json
python -m src build --profile configs/person1.json
python -m http.server 8803 --bind 127.0.0.1 --directory results/person1/web
```

The definitive profile uses its own outputs and requires the complete bundle. The default profile selects V3 explicitly. Keep V1 separate. An integrated definitive run needs matching states and a registered plane for ground localization. In the definitive profile set objects to the delivered tracks path and display.atlas_m to null until a matching atlas exists, then run attach with that profile.

### Person 2 · visual reconstruction

Validate the existing 36-view dataset on CPU. To reproduce it separately from saved native masks, use the replay profile with V3 geometry, sparse BA observations and the cached front recording. The [Phase 1 report](docs/GAUSSIAN_PHASE1.md) preserves the original full preparation command, optimization settings and later GPU commands. The 1,765 BA seeds, 24 training, six evaluation and six guard views remain fixed. GPU training and densification are pending.

```bash
python -m scripts.train_gaussians --check
python -m src prepare-gaussians --profile configs/gs-replay.json
python -m scripts.train_gaussians --dataset results/gs-replay --check
python -m pytest -q tests/test_gaussian_phase1.py tests/test_atlas.py tests/test_handoff.py
```

Use `python -m src prepare` for the separate calibrated dense-pair handoff with the original V3 code and all selected recordings. `python -m src atlas --front-only` and `python -m src atlas` rebuild the experimental photographic layers. For a replacement visual mesh in the same world set mesh and a new web_output in a profile, then build and attach. Verify registration before use.

### Person 3 · objects

Test without weights or geometry using synthetic fixtures. For the real provisional workflow use the existing tracked detections, V3 rig, calibration, plane and manifest. Localize writes results/team-v3/tracks.json. Deliver that file and the matching inference tree through [person3_input](person3_input/README.md). Maintain [licensed assets](assets/LICENSES.md) and their class mapping. Share person1_masks/ separately with Person 1.

```bash
python -m pytest -q tests/test_instances.py tests/test_localize.py tests/test_mask_delivery.py tests/test_team.py
python -m src localize --profile configs/team-v3.json
```

For fresh inference isolate the work from the saved demo. Copy only the small manifest and inventory. Their relative paths still point at the shared cache. Use the same profile on every stage. These optional commands require weights and cached videos, with no geometry until localization.

```bash
mkdir -p results/objects
cp -r results/oeiras/{inventory.json,manifest} results/objects/
printf '%s\n' '{"output":"results/objects","web_output":"results/team-v3/web","display":{"atlas_m":null}}' > results/objects/profile.json
python -m src segment --profile results/objects/profile.json
python -m src export-masks --segmentation-only --profile results/objects/profile.json
python -m src track --profile results/objects/profile.json
python -m src localize --profile results/objects/profile.json
python -m src attach --profile results/objects/profile.json
```

`track` and `infer` run joint YOLO and BoT-SORT. `segment` runs detection and instance segmentation alone. Unconfirmed movable classes still contribute to exclusion. Static signs remain available. Neither mask polarity nor a class establishes physical motion.

### Shared viewer test scene

Use the isolated test scene below. Skip build and copy the supplied results/oeiras/web directory to results/team-v3/web for a lightweight setup without video decoding. With a blank checkout run the corresponding student setup first. Build needs the V3 mesh and front cache. Attach needs the rig, plane, sync manifest, existing atlas, browser resources and completed tracks. To reuse existing provisional states directly set objects to results/oeiras/tracks.json in a local copy of the team profile.

```bash
python -m src build --profile configs/team-v3.json
# After the Person 3 provisional localization above
python -m src attach --profile configs/team-v3.json
# Alternatively, after receiving person3_input/tracks.json
python -m src attach --profile configs/person3.json
python -m http.server 8803 --bind 127.0.0.1 --directory results/team-v3/web
```

Reload after attach. No object estimation runs inside the viewer. For the supplied two-track scene, use the regression commands below. The browser check expects the original car and motorcycle at specific times. Inspect arbitrary new classes manually. Validate uses the full configured camera set and original cache.

```bash
python -m src validate --profile configs/team-v3.json
CHECK_WEB=results/team-v3/web CHECK_SHOTS=results/team-v3 python scripts/check_web.py
python -m src validate
python scripts/check_web.py
```

The viewer already supports photos, mesh, point samples, road texture and estimated models following tracks. The optional prediction index supports future diagnostics. Bounding boxes, masks, ID overlays, separate position and trajectory layers and trained Gaussian rendering remain future work. No independent ground truth has established object accuracy or scale.

## Open the existing export

Run from the project root. No installation, model download or GPU is needed to play this workspace's existing export.

```bash
./scripts/demo.sh
```

Open [the viewer in Chrome](http://127.0.0.1:8802/) with WebGL2 enabled. Stop the local server with Ctrl+C. To use a different port, run `PORT=8803 ./scripts/demo.sh`. Keep the server on loopback. The web folder contains private photographs and geometry.

- **Chase** follows the SUV. **Top-down** looks along its heading. In **Orbit**, drag to rotate around the vehicle and scroll to zoom. **Free** detaches the target and allows right-drag panning.
- **Compare** puts the rectified camera photograph and the mesh in the same calibrated view. Drag the divider control toward the left to reveal more 3D. Try [22.30 s](http://127.0.0.1:8802/?t=22.3) to inspect gaps around the crossing. Return to Chase to restore the normal layers.
- Play or pause with the circular control. Scrubbing pauses playback. The clock uses clip seconds, speed comes from front SEI and the inset uses the nearest exported raw frame, resized for display. Click it to enlarge.
- Turn on **Est. objects** at [19.50 s](http://127.0.0.1:8802/?t=19.5) for the motorcycle or [28.00 s](http://127.0.0.1:8802/?t=28) for the car. Amber marks provisional estimates. Motion is uncertain for the car. Turn off the mesh to inspect the estimates against a 1 m grid.
- **RGB points** shows untrained samples of V3 triangles. Toggle the mesh off for a clearer view. **Ground atlas** uses only projected photos. Neither control alters the source mesh.

Local previews include [Chase](results/chase.jpg), [Compare](results/compare.jpg), [estimated traffic](results/semantic.jpg), [the road atlas](results/oeiras/atlas/0.05/atlas.png) and [trajectory plots](results/oeiras/poses/2026-12-04_15-14-37/trajectory.png). They are intentionally excluded from Git.
