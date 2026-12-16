# Repository refactor report

16 December 2026 · Europe/Lisbon

The starting tree was clean. The local tag `piv-part3-pre-responsibility-refactor` records commit `0eadafd` as the rollback point. The refactor preserves the public CLI and existing viewer. The definitive geometry handoff has a tracked guide in `data/person1_input/`. Its products stay ignored by Git.

## Path mapping

| Previous path | New path |
| --- | --- |
| src/common.py | src/shared/common.py |
| src/ingest/tesla.py | src/shared/ingest/tesla.py |
| src/geometry/rig.py | src/shared/geometry/rig.py, including the plane loader formerly in export/scene.py |
| src/geometry/trajectory.py | src/shared/geometry/trajectory.py |
| src/geometry/localize.py | src/person2/localization/localize.py, including the stage formerly in tracking/tracks.py |
| src/segmentation/instances.py | src/person2/segmentation/instances.py |
| src/tracking/tracks.py | src/person2/tracking/tracks.py |
| src/ground/atlas.py | src/person2/ground/atlas.py |
| src/reconstruction/handoff.py | src/person2/reconstruction/handoff.py |
| src/export/scene.py | src/person2/export/scene.py |
| src/export/overlays.py | src/person2/export/overlays.py |
| src/validation.py | src/shared/validation.py for file inventory, binary mask checks and reporting. src/person2/validation.py for scene and semantic output checks. |

`src/__main__.py` wires the stages and supplies the output checks to the shared validation reporter. Internal Python imports use the new paths. `viewer/`, the launch script, configuration values and existing input paths retain their original locations. The original session report records the pre-refactor layout. [Current architecture](ARCHITECTURE.md)

## Verification

- All 21 existing tests passed before and after the refactor. Test changes update imports only. Ruff passed import and Python error checks.
- Compared function syntax trees against the tagged source. The only modified definitions were CLI dispatch and validation reporting. Relocated numerical functions kept their original bodies.
- Ran `.venv/bin/python -m src validate`, `.venv/bin/python -m src localize` and `.venv/bin/python -m src attach`. The validation report, input inventory, timeline and displayed semantic tracks had the same checksums as the existing artifacts. A fresh tracks export differed from the historical file. Replaying localization from the tagged source on the same saved detections produced a byte-identical result to the fresh refactored run.
- Ran `.venv/bin/python scripts/check_web.py`. Headless Chrome passed on a loopback-only server. Inspected the comparison screenshot with the rectified photograph and experimental V3 mesh.
- Original input checksums and reference repository HEADs and worktree status matched the pre-refactor snapshot. Validation used the installed environment and local CPU.

Logs and checksums are in `results/refactor/`. The demo and CLI commands are listed in the [README](../README.md). For new inputs, follow the [Person 1 handoff contract](DATA_CONTRACT.md#replacement-geometry).
