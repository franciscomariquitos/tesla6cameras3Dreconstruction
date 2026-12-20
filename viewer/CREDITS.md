# Oeiras Reality View

Academic, noncommercial demonstration. Keep the scene data, photographs and masks private. No video recordings or online services are required at playback.

- The project team implemented the Oeiras reconstruction, calibrated replay, six-camera inspection, corrected traffic integration, map controls, angular appearance and road composition.
- Viewer startup, GLB display and traffic instancing include adaptations of FaceNinja's DIY Tesla FSD Reality View, under Apache 2.0. See FaceNinja-LICENSE and FaceNinja-NOTICE. None of its Argoverse recordings, original ego model or neural weights are included.
- The [traffic templates from tevy.dev](https://tevy.dev/models/) are CC0 assets distributed via FaceNinja. These are illustrative category models. Colours, poses and dimensions are applied at runtime.
- The 2025 Model Y in the GIF and the replay is based on the [original Juniper](https://sketchfab.com/3d-models/2025-tesla-model-y-619601e7800d418da5922c4fa7833f74) by [BloxBloger](https://sketchfab.com/BloxBloger), licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). [Tesla Studio](https://github.com/aditano/tesla-studio) adapted the scale, axes and materials. The Oeiras replay and README animation show the white finish and vehicle pose applied by Reality View. The full asset notice is in `demo/scene/ego/CREDITS.md` in the private package.
- The prepared demonstration bundles Three.js with its loaders and Spark as local dependencies. See three/LICENSE, Spark-LICENSE and the licence notices embedded in the respective source files. The renderer uses WebGL 2, the WebAssembly decoders and the normal browser graphics stack.
