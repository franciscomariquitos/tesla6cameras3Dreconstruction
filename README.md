# Oeiras Reality View · PIV Part III

Oeiras Reality View combines video from six cameras mounted on a Tesla with vehicle telemetry to reconstruct a street in Oeiras, Portugal. The estimated trajectory spans **209.61 m**, measured by summing the 3D distances between consecutive vehicle positions across 128 keyframes.

![The 3D replay shows a white Tesla Model Y approaching a pedestrian crossing in Oeiras.](viewer/oeiras.gif)

## Reconstruction and tracking

The system uses images from four cameras to fit surface-aligned 3D Gaussians and images from five cameras to texture a separate road mesh. The viewer renders traffic independently of the static scene.

The tracker projects the eight corners of each fitted 3D cuboid into the original camera images. It compares stationary and constant-velocity models and also considers cubic splines for longer manoeuvres. Model selection accounts for physical plausibility and the median intersection over union (IoU) between projected boxes and held-out YOLO detections. Ambiguous tracks remain unclassified.

## Interactive replay

The replay requires Python 3.10 or later, a browser with WebGL 2 support and the private archive `PIV_PART3_DEMO_FINAL.zip`. The server uses only the Python standard library.

All commands run from the directory containing `main.py` (`Projeto/Parte3/` in MEEC-PIV or the repository root in the portfolio). The archive contains two directories under `PART3/CODE/`. Playback reads `./demo/` and the CPU export reads `./inputs/`, both relative to `main.py`.

```bash
python3 main.py demo
```

The viewer runs at [http://127.0.0.1:8938/](http://127.0.0.1:8938/). **Chase** follows the Tesla, **Orbit** rotates the camera around the vehicle, and **H** toggles the interface.

<details>
<summary>Reproducibility checks</summary>

The reference environment uses Python 3.10. The CPU export starts from the saved geometry and fitted coefficients.

```bash
python3 -m pip install -r requirements.txt
python3 main.py run
python3 main.py motion verify
```

The export step writes four files to `results/rebuilt/` and compares their SHA-256 hashes with the reference values. The motion check verifies the stored camera calibration, timestamps, poses and tracks. These checks assess reproducibility. Independent measurements would be required to establish absolute trajectory accuracy.

</details>

[Credits and licences](viewer/CREDITS.md)
