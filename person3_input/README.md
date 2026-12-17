# Private object delivery

Use versioned folders in restricted team storage. Install one delivery here. Only this guide is tracked.

- `tracks.json` holds complete world states from Person 3. Use `python -m src attach --profile configs/person3.json` against the team V3 test scene. This requires no new detection or localization.
- `inference/CLIP/CAMERA/frames.json`, `instances/` and `valid/` carry detections, optional 2D IDs and masks. Preserve the relative file layout. These streams are only required for consumers of 2D data.
- Send the separate `person1_masks/` export to Person 1. Models use [the asset catalog](../assets/LICENSES.md).

See the [contract](../docs/DATA_CONTRACT.md#semantic-products) and [setup](../README.md). Never relabel provisional poses as definitive.
