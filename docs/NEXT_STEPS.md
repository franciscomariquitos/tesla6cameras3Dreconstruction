> Historical two-student planning note. See [current ownership](../README.md#ownership) and [current status](PROGRESS.md).

# Next development steps

Pending work follows the [Person 2 roadmap](PERSON2_ROADMAP.md). Person 1 supplies and validates the definitive geometry under the [handoff contract](DATA_CONTRACT.md#replacement-geometry). Person 2 evaluates the downstream semantic and visualization results against that input.

1. **Integrate the definitive rig and evaluate the road plane.** Obtain Person 1's definitive camera-to-ego transforms, world poses, camera heights, reference origin and registered cloud. Check adapter consistency on import and use independent measurements to evaluate the downstream ground results. Check kerb height and the road slope around the crossing. Record the source of each reference measurement.
2. **Evaluate the front car and motorcycle manually.** Annotate wheel contacts on a short held-out sequence. Compare contact errors, sensitivity gates and identity switches. The car track has a long rejected interval. Test a piecewise local ground surface before considering looser thresholds. Do not equate one persistent ID with an unchanged physical identity.
3. **Improve the atlas and masks.** Check the rear-camera seam near the start. Use validated road, pavement and sky labels for a true road mask. Add explicit body and reflection masks. Inspect the pillar cameras' footprints before broadening their crop. The current corridor receives no samples from either pillar.
4. **Integrate camera associations.** Use same-ID observations with independent correspondence evidence. Only use temporal triangulation for known static landmarks. Confirm signs manually or use an appropriate European traffic-sign label set. Train or evaluate trackers at a consistent cadence before reporting accuracy.
5. **Replace display cutouts with masking during reconstruction.** Regenerate a small static mesh from the rectified masked handoff. Compare occlusion edges, holes, texture seams and reprojections with the existing V3 GLB before scaling up.

## Future CUDA execution

No remote connection is needed for the current results. The separate configs/rtx3060.json profile is an untested starting point for a future authorized machine with local inputs, CUDA-compatible PyTorch and weights/yolo26s-seg.pt. Keep the CPU output unchanged. The following commands apply only on such a machine.

```bash
python -m src audit --profile configs/rtx3060.json
python -m src infer --profile configs/rtx3060.json --cameras front --limit 4
```

Check predictions and peak VRAM before increasing the sample count. The profile uses a single image per inference call. The future_backend block proposes batch 1, 960 px width, 96 depth planes, 3 neighbours, 9 cm TSDF voxels and a 500k Gaussian cap. Only the inference settings are currently executable. Dense MVS, TSDF and Gaussian optimization require implementations and separate validation. Do not start a full job based solely on nominal VRAM.
