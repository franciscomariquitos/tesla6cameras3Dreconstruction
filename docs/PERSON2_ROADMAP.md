> Historical two-student planning note. See [current ownership](../README.md#ownership) and [current status](PROGRESS.md).

# Person 2 roadmap

This document records existing capabilities and future work. The repository refactor leaves algorithm development pending an explicit request.

| Area | Available today | Future work |
| --- | --- | --- |
| Input integration | Synthetic fixtures and experimental V3, with a configurable adapter for definitive geometry | Import and evaluate the first registered bundle from Person 1 |
| Masks | YOLO instance masks and static exclusion masks | Road, pavement and sky segmentation, exclusion mask evaluation |
| Tracking | BoT-SORT per camera and namespaced track IDs | Cross-camera association and identity evaluation against annotations |
| Metric object placement | Ground contact, perturbation checks and triangulation utilities for supplied bearings | Independent distance and position checks, validated traffic sign localization |
| Ground atlas | Multi-camera projection of masked photographs onto a provisional plane | Road labels, improved local surface and seam evaluation |
| Reconstruction | Rectified masked inputs, V3 dense-pair diagnostic and Gaussian initialization export | Dense reconstruction from supplied poses, cloud processing, meshing, texture mapping and Gaussian optimization |
| Reality View | Synchronized playback, calibrated comparison, atlas, point samples and estimated object models | Evaluate display and geometry quality with the definitive input and validated semantic tracks |

[Detailed next steps](NEXT_STEPS.md)

## Future Reality View improvement · 2025 Model Y Juniper

Person 2 owns the ego vehicle. Use a realistic 2025 Model Y Juniper with pearl-white body paint as the preferred presentation. Keep its configuration and local files separate from Person 3's detected-object catalog. Keep the existing generic SUV as the fallback when the optional model is missing or fails to load.

### Source and license check · 17 December 2026

- Sketchfab's public metadata for *2025 Tesla Model Y* identifies **BloxBloger** as the artist, reports **CC BY-NC 4.0**, and marks the model downloadable. The anonymous download API returned HTTP 401. Use the supported signed-in download flow if obtaining the original. [Original listing](https://sketchfab.com/3d-models/2025-tesla-model-y-619601e7800d418da5922c4fa7833f74) · [Source metadata](https://api.sketchfab.com/v3/models/619601e7800d418da5922c4fa7833f74) · [License terms](https://creativecommons.org/licenses/by-nc/4.0/)
- Tesla Studio credits the same original OBJ and documents its material and presentation changes, metre scale, +Y up, −Z forward and meshopt compression. Its public raw GLB returned HTTP 200 on HEAD with 5,181,936 bytes. The credited source has about 307,000 triangles, so measure browser load time and rendering cost before deciding whether to simplify it. The GLB asset has separate terms from Tesla Studio's GPL application code. [Asset credits](https://github.com/aditano/tesla-studio/blob/f3ea9faca1a0a43d12f53dab1c5cdd839a733015/public/models/juniper/CREDITS.md) · [Published GLB](https://github.com/aditano/tesla-studio/blob/f3ea9faca1a0a43d12f53dab1c5cdd839a733015/public/models/juniper/model.glb) · [Project license notes](https://github.com/aditano/tesla-studio#license)
- Open Tesla Reality View credits the same artist in its example and documents optional local glTF loading, white paint, visible credits and a built-in fallback. Use it as an integration reference. [Replay example](https://github.com/jchacker5/open-tesla-reality-view#readme) · [Optional model setup](https://github.com/jchacker5/open-tesla-reality-view/blob/main/viewer/models/README.md)

### Installation and placement plan

1. For the future opt-in installation, obtain the credited GLB from the pinned Tesla Studio file page using **Download raw file**. Place it at the proposed local path `results/ego-assets/juniper/model.glb` with the upstream credits, license URL and a SHA-256 checksum. Record the source revision and any local recoloring, simplification or transform changes. Include BloxBloger's title and source, attribution to Tesla Studio for its adaptation, and applicable notices in the viewer or accompanying credits whenever sharing the asset. Use it under the noncommercial terms. Keep the binaries outside Git.
2. Stage the model with the local web export and load it with the viewer's Three.js GLTFLoader and existing meshopt decoder. Verify the GLB and material slots before enabling it. Set white on the exterior paint while preserving glass, lights and tires. Prefer a self-contained GLB and retain the original proportions during any optimization.
3. Verify the bounding dimensions against the intended 2025 trim, using Tesla Studio's documented 4.794 m length as a starting reference. Convert the authored −Z forward and +Y up to ego +X forward, +Y left and +Z up. Establish a wheel-contact plane and measure the offset from the rig's ego origin to the model anchor. The current generic SUV has an illustrative −0.8 m X offset. Document any remaining placement estimate explicitly. Apply normalization and offset to the visual child model, then use the recorded trajectory for world position and orientation with the existing scene coordinate conversion. Keep camera extrinsics and reconstruction scale independent of the model fit.
4. Check dimensions, front direction, tire contact and stability through bends and timeline seeks. Exercise Chase, Orbit and the calibrated comparison, and verify offline playback with the optional model present, missing and invalid. Publish the exact installation steps alongside the implementation.

The viewer now loads the locally installed Juniper in the standard and team Oeiras exports. The current placement uses the inherited illustrative −0.8 m X offset. A measured offset and performance profiling remain future work.

To install on another checkout, download the pinned GLB and its [credits file](https://raw.githubusercontent.com/aditano/tesla-studio/f3ea9faca1a0a43d12f53dab1c5cdd839a733015/public/models/juniper/CREDITS.md) to `results/ego-assets/juniper/` as `model.glb` and `CREDITS.md`. The tested GLB SHA-256 is `0813f6f75ead4a7713cab819114802eda86ce2668140554e0f0c233fa65805c2`. Run `.venv/bin/python -m src attach` for the standard demo or add `--profile configs/team-v3.json` for the team export, then reload the browser.
