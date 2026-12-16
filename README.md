# PIV Part III · Person 2 · Oeiras Reality View

This project consumes calibrated geometry to produce object masks and tracks, metric object estimates, a photographic ground atlas, reconstruction handoff files and an interactive viewer. Person 1 supplies the calibrated rig, timestamped poses and registered metric point cloud. Shared code handles Tesla ingestion, SEI synchronization, geometry adapters and provisional telemetry poses. [Responsibilities](docs/RESPONSIBILITIES.md)

The local demo plays **16.0012–30.0023 s** of the first Tesla recording over about 49.26 m. Its environment uses the supplied experimental V3 GLB and rig. The Person 2 layers add 169 synchronized front photographs, SEI speed, a masked road mosaic and two estimated tracks. Pose, road and object estimates remain provisional.

## Repository layout

| Path | Contents |
| --- | --- |
| src/shared/ | Common utilities, validation infrastructure, ingestion and geometry input adapters |
| src/person2/ | Segmentation, tracking, localization, ground atlas, reconstruction, export and output validation |
| viewer/ | Person 2's Reality View |
| data/person1_input/ | Local drop-off for definitive geometry from Person 1 |
| data/pointclouds/ | Original V1 and V3 inputs at their existing paths |

Use the [geometry contract](docs/DATA_CONTRACT.md#replacement-geometry) to configure Person 1's inputs, or retain the default V3 configuration for the existing demo.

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

## Reproduce

Use the project venv from this directory. The supplied data and reference clones are required locally. The source paths live in [configs/oeiras.json](configs/oeiras.json). Running a stage again replaces that stage's generated files. Use a separate output directory in a profile for experiments.

```bash
source .venv/bin/activate
unset PYTHONPATH
export MPLCONFIGDIR="$PWD/results/mpl" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4
python -m src audit
python -m src poses
python -m src poses --profile configs/clip2-poses.json
python -m src build
```

The base viewer works after `build`. To regenerate the additional layers, handoff and validation report, run the following in order. The inference stage processes a bounded selection of 104 images. A small `--limit` smoke run replaces the selected camera manifests, so run the configured selection before final export.

```bash
python -m src infer
python -m src localize
python -m src atlas --front-only
python -m src atlas
python -m src attach
python -m src prepare
python -m src validate
python -m pytest -q
python scripts/check_web.py
./scripts/demo.sh
```

`attach` is required again after `build`. The Chrome test starts its own temporary server and writes screenshots under results/. It expects the default Oeiras demo and Google Chrome at /usr/bin/google-chrome. Override with `CHROME=/path/to/chrome` as needed.

For standalone RGB PLY conversion, run `python -m src spz --ply data/pointclouds/v1/global_raw.ply`. The result stays in results/oeiras/clouds/. Never mix it into V3 without registration.

## Dependencies for a fresh environment

The existing .venv and node_modules are ready. For a fresh checkout with Python 3.10, Node 22, Chrome and the three reference clones, install only inside this project.

```bash
python3 -m venv .venv
source .venv/bin/activate
unset PYTHONPATH
python -m pip install -r requirements.txt
npm ci --ignore-scripts --no-audit --no-fund
```

For offline segmentation, install a compatible PyTorch build and the optional packages. The tested CPU environment used torch 2.14.1+cpu and torchvision 0.29.2+cpu. The following downloads public dependencies and the official segmentation model only.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.2
python -m pip install -r requirements-semantic.txt
mkdir -p weights
curl --fail --location --output weights/yolo26n-seg.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt
sha256sum weights/yolo26n-seg.pt
```

The tested model's SHA-256 was `361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f`. Keep inference offline. See [attribution](docs/ATTRIBUTION.md) for source and license notes.

## Project notes

[Architecture](docs/ARCHITECTURE.md) · [Data contract](docs/DATA_CONTRACT.md) · [Progress](docs/PROGRESS.md) · [Session report](docs/OVERNIGHT_REPORT.md) · [Next steps](docs/NEXT_STEPS.md) · [Person 2 roadmap](docs/PERSON2_ROADMAP.md) · [Refactor report](docs/REFACTOR_REPORT.md)
