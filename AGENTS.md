# PIV Part III project context

This directory contains the Person 2 semantic reconstruction and visualization work for IST PIV. Read README.md and docs/PROGRESS.md before resuming. The two older Portuguese notes preserve the original course context. The V3 snapshot is an existing visual experiment, separate from Person 1's definitive course geometry.

## Ownership and layout

- Place ingestion, geometry input adapters, provisional telemetry poses and generic validation in src/shared/. Keep shared imports independent of src/person2/.
- Keep segmentation.py, tracking.py and localization.py distinct. Place Person 2 processing and evaluation in src/person2/. Person 2 also owns viewer/. See docs/RESPONSIBILITIES.md.
- Person 1 owns calibration, pose estimation, sparse reconstruction, alignment and geometric validation. Use person1_input/ for the local handoff under docs/DATA_CONTRACT.md. Keep its products private. The default configuration uses the existing experimental V3 rig and mesh for development.

## Scope and privacy

- Preserve original data, references and existing course notes. Generate artifacts only under results/. Keep weights/, generated outputs, GPS, faces, plates and private scenes out of Git and external services. Use a loopback-only server for the generated web directory.
- Work in .venv. Avoid system changes, other projects and credentials. Do not contact the remote GPU, SSH or VPN without a new instruction. Keep CPU jobs bounded. Do not push.
- Preserve Person 1's algorithms. Use the interchangeable rig and cloud contracts in docs/DATA_CONTRACT.md. Inspect the V3 code before changing any coordinate or reconstruction assumptions. Reuse trusted local assets with attribution.
- Keep observations, estimates, priors and synthetic fixtures distinct. Never report untrained points as optimized Gaussians or reprojection residuals as independent accuracy.

## Implementation and verification

- Work in metres. Ego axes are forward, left, up. Camera axes are right, down, forward. Compose T_world_cam = T_world_ego @ T_ego_cam. V3 GLB is already Y-up.
- Match decoded PTS to packets before joining cameras by unique frame_seq_no. Use original times for motion. Never fill a missing ID with a nearby observation.
- Static validity uses byte 255, dynamic or invalid uses 0. Preserve unconfirmed movable detections. Never triangulate moving targets across time under a static assumption.
- Run `.venv/bin/python -m pytest -q`. Run `.venv/bin/python -m src validate` for the real export and `.venv/bin/python scripts/check_web.py` for browser changes. Inspect the actual screenshots. Use `python -m src attach` after viewer-only edits when the atlas and tracks exist.
- Record meaningful checkpoints and changes to assumptions in docs/PROGRESS.md. Commit validated project source and documentation locally when appropriate. Avoid staging generated or unrelated files.
