# Person 1 geometry handoff

The definitive input profile reads this directory. The supplied V3 demo uses a separate configuration. This folder's input files stay outside Git.

| File | Contents |
| --- | --- |
| cameras.npz | Native camera calibration, distortion, rig transforms, timed poses and frame associations |
| pointcloud.ply | Registered metric world XYZ. Optional RGB uses unsigned byte red, green and blue properties. |
| README.md | Supply the recording ID, world origin, coordinate conventions and calibration provenance. Include exposure timing or known skew where available. The adapter can store these delivery notes in cameras.npz. |

Use the [array schema and pixel conventions](../docs/DATA_CONTRACT.md#definitive-person-1-bundle). Deliver the exported files directly or package an existing MATLAB v7 or Python export with the adapter below. It reads a flat set of named arrays and copies an existing PLY byte-for-byte.

```bash
.venv/bin/python -m scripts.person1_bundle --example
.venv/bin/python -m scripts.person1_bundle --cameras camera_export.mat --cloud registered.ply --notes delivery.md
```

The example writes three files under results/person1-example/ using synthetic coordinates and frame identifiers. It illustrates the file layout and array shapes. The definitive adapter accepts .mat and .npz. For MAT files, export the arrays in the documented order, with camera or frame first. For example, use `permute(T,[3 1 2])` if a transform sequence is stored as 4 × 4 × N. Use MATLAB v7 with `save(..., '-v7')`. If your poses are world-to-camera, convert their direction before handoff. State any origin change explicitly. No pose estimation or registration occurs during import.

For a new definitive bundle, use a fresh output directory to avoid reusing geometry-derived results from Persons 2 and 3 from a previous delivery.
