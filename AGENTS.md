# PIV Part III project context

Read README.md and docs/PROGRESS.md before resuming. Follow docs/DATA_CONTRACT.md and docs/COLLABORATION.md. The original course notes and scientific reports are historical evidence.

## Ownership and review

- Person 1 owns classical geometry, calibration, static triangulation, metric registration, uncertainty, src/person1/ and the person1_input/ interface. Preserve MATLAB and Python implementations.
- Person 2 (Francisco) owns src/person2/, the ground atlas, dense and visual reconstruction, Gaussian Splatting, rendering, viewer/ and integration. Consume completed object poses without rerunning object estimation.
- Person 3 owns src/person3/, detection, segmentation, masks, 2D and 3D tracking, cross-camera association, object localization, physical motion, trajectories, object evaluation, person3_input/ and assets/. Keep 3D tracking within localization until complexity warrants splitting it.
- Edit within task scope. Coordinate shared CLI, contracts, profiles and src/shared/ changes with every affected student. Shared code imports no student modules. Use focused branches and reviewed PRs. No external publication, course updates or GPU access without explicit authorization.
- Definitive profiles fail on missing inputs. Keep telemetry, V1, provisional V3, definitive geometry and synthetic fixtures distinct. Never silently change mask policy, world version or Phase 1 settings.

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
