# Oeiras in six views

PIV Part III · Instituto Superior Técnico · December 2026

The accepted `7cc8857` replay covers 209.61 m. It combines a photographic road, surface-aligned Gaussians, the white Juniper and corrected traffic. This is the compact submission derived from `c0461c8`.

## Open the result

In the course checkout, run the commands below from `Projeto/Parte3/`. Copy `demo/` and `inputs/` from the private archive's `PART3/CODE/` directory next to `main.py`. The [quick start](../README.md) shows the required layout.

For the standalone academic hand-in, extract `PIV_PART3_CODE_FINAL.zip` and `PIV_PART3_DEMO_FINAL.zip` into the same empty directory and work from `PART3/CODE/` instead.

```sh
python main.py demo
```

Open http://127.0.0.1:8938/ on a desktop with WebGL 2 and hardware acceleration. Python 3.10+ and its standard library suffice. Use `--port 8939` to change ports and Ctrl+C to stop. The server exposes the viewer files and local demo assets only.

Play or scrub the timeline. Use chase, orbit, top, lateral, free navigation or the calibrated comparison. Press **H** for immersive mode. The six camera panels show synchronised previews at 128 times. Three missing observations among 768 slots are marked. The default `lightsh` has 931,594 Gaussians. The detailed `finalsh` has 1,422,471 and is the version evaluated in the report. Both use the same ground, ego trajectory and traffic.

## Reproduce the submitted exports

From the directory containing `main.py`, use a clean Python 3.10 environment. Allow several GB of RAM and 400 MB of additional disk space.

```sh
python -m pip install -r requirements.txt
python main.py run
python main.py motion verify
```

`run` begins at the **saved geometry and fitted coefficients** in `inputs/`. It filters the colour update within each panel, groups compatible splats and exports the triangulated road. It checks the SHA-256 of `finalsh.npz`, `lightsh.ply`, `finalsh.ply` and `road-study.glb` in `results/rebuilt/`. That directory can be regenerated without touching the demo. `motion verify` independently checks the accepted camera rig, timing, identities and poses. Neither command starts inference or training.

## Offline reconstruction

Use a separate writable copy. The recording, survey caches, original calibration work and neural weights are private external resources. Restore each handoff before running the downstream stage. `python main.py --help` lists the commands.

**Person 1 · Metric geometry.** Use a separate geometry environment with NumPy, SciPy, OpenCV with FFmpeg, and `ffprobe` for stereo. The original Python 3.12 environment used NumPy 2.1.2, SciPy 1.15.2 and opencv-contrib-python 4.10.0.84. In `$WORK` supply `oeiras/<clip>-<camera>.mp4`, `calib2/calibracao/K_<camera>.mat`, `mascaras_segmentacao/Oeiras_person1_masks_fullrate.zip` and the original `resultados_percurso_oeiras/telemetria/reconstrucao_baselines/densificada_passo6/lowe_08/oeiras_fachadas_densas.mat`. Copy the mask ZIP from `inputs/`. The 799,744-point reference is a different product.

```sh
python main.py geometry --projeto "$WORK" --fase verificar
python main.py geometry --projeto "$WORK" --fase todas
```

`todas` runs `poses` then `nuvem` and writes `lowe_08/densificacao_geometrica/`. Earlier stages are `intrinsecos`, `extrinsecos`, `stereo`, `montagem`, `trajetoria`, `baselines`, `pares_intermedios`, `camaras` and `densificacao_inicial`. These need the checkerboard sessions, manual rig measurements, calibrated reference segment, packet-aligned telemetry and pair tables. The supplied pair stage and reconstructed camera-table exporter retain the earlier handoff conventions. The exact original reference interval is unavailable. For a single check use an empty output tree with the front MP4, `K_front.mat` and 2,157-row `oeiras/2026-12-04_15-14-37-front_sei.csv`.

```sh
python main.py geometry --projeto "$PAIR_WORK" --fase stereo --inicio 18.027 --fim 18.53 --passo-frames 18
```

**Person 3 · Perception and corrected motion.** Use the CPU requirements plus PyAV. The following commands need `$PIV_INPUT/videos/2026-12-04_15-14-37/<clip>-<camera>.mp4`, `$PIV_INPUT/person1_input/densificada/oeiras_densificada_calibracao_poses.mat`, the supplied `inputs/phase6`, `inputs/tracking` and the frozen demo timeline.

```sh
export PIV_INPUT=/path/to/private_inputs
python -m pip install av==17.1.0 plyfile==1.1.5
python main.py perception restore
python main.py motion fit
python main.py motion verify results/motion/web
```

Restoration checks all 12,957 exposures. Native distorted masks in `results/motion/gpu/full` use **0 to exclude, 255 to retain**. Signs and lights alone remain valid. SEI, decoded index and PTS must agree. `motion fit` exports the corrected overlay under `results/motion/web/scene/full`. Rear timing uncertainty precludes metric rear cuboids. Fresh `perception infer` instead of `restore` requires `$PIV_INPUT/weights/yolo26n-seg.pt`, Ultralytics 8.4.234 with BoT-SORT dependencies, torch 2.4.1+cu124, torchvision 0.19.1, OpenCV 4.11 and NumPy 1.26.4 in a separate CUDA environment.

**Person 2 · Surfaces and angular appearance.** Supply the registered survey products below in addition to the camera and motion outputs. The overlay alone cannot supply the static surveys.

| Private location | Required handoff |
|---|---|
| `results/motion/web/scene/` | `full/{street.glb,cloud.bin,road/{mesh.json,height.png,atlas.png}}` and `short/{street51.glb,timeline.json}` |
| `results/phase4b/` and `results/phase4d/` | `native.npz` and `full/filter.npz` in the first, `reserved.npy` in the second |
| `results/phase5full/` and `results/phase51/` | Full `textures/wall-*.npz` donor IDs, junction `walls/` PNG/NPZ, `cameras.json`, `texture_context.json`, `sky/masks/` and rectified `photo/` and `mask/` pairs from `phase5/` and `phase51/` |
| `inputs/details-supported.bin` | 343,853 archived registered DA3 residuals. The seed stage filters them against the street and swept traffic. |
| `$PIV_INPUT/person1_input/densificada/` | Earlier camera MAT and registered 9,817,805-point `oeiras_densa_geometrica.ply` |

The MAT reference is the front optical frame at SEI 80533. Camera axes are right, down, forward. Working coordinates are forward, left, up in metres, `(Z,−X,−Y)`. Rectified RGB requires four valid native neighbours. OpenCV centres are integers. The renderer shifts the principal point by half a pixel. Front, both repeaters and right pillar supply 430 training and 52 reserved views. Earlier geometry and photographic donors overlap the evaluation set.

```sh
python main.py surfaces
python main.py road
python main.py cameras
python main.py gaussians seeds
python main.py gaussians propose
python main.py train base
python main.py train project
python main.py gaussians select
python main.py train extensions
python main.py gaussians assemble
python main.py resolution
python main.py train appearance
python main.py train mix
python main.py prepare
```

`surfaces` and `road` populate `results/presentation/full`. The initial road supports fitting only. The independently graded display road in `results/road-study/full` records inferred material in `estimated.png`. `propose --cloud PATH` accepts the verified PLY at another location. Keep `results/gaussian-map/full`, `results/gaussian-street` and `results/finish` in that order of dependency. `resolution` selects 177 masked 1536 × 996 captures on CPU and imports PyTorch. The `train` steps require Python 3.10, CUDA PyTorch 2.4.1+cu124 and gsplat 1.5.3+pt24cu124. The accepted schedules were 14 epochs for the bounded fit, 5 for extensions, 5 for paired colour and 4 for the mixed refinement. `train base --resume` checks the checkpoint and input fingerprint.

The paired fit verifies archived hashes. A new fit can differ numerically and needs separate validation. `prepare` writes six files to `results/derived-inputs` for comparison with `inputs`. `python main.py train score` evaluates `results/rebuilt/finalsh.npz` using the original camera cache, frozen base and patch fits. Outputs go to a fresh `results/finish/finaleval/`. `python main.py package-demo /path/to/accepted/web /path/to/new/demo` selects resources from a complete accepted web export. Neither step regenerates absent private inputs.

## Source map from c0461c8

Names below omit the `.py` suffix. The original top-level `main` retains command dispatch and playback. Its checksums and CPU export moved to `export`.

| Original directory | Files | Current implementation |
|---|---|---|
| geometry | caminhos, calibrate_front_24mm, calibrate_pillar_24mm, recalibrar_calib2, calibrar_extrinsecos, calibrar_montagem_oeiras | `part2` paths, camera and rig calibration |
| geometry | solve_class7_consecutivos, multivista, reconstruir_percurso_oeiras, trajetoria_telemetria, registo_nuvem_part2 | `part2` stereo, matching, metric poses and fusion |
| geometry | recalcular_baselines_oeiras, reconstruir_baselines_oeiras, pares_intermedios, densificar_nuvem_oeiras, exportar_camaras | `part2` spacing, pair selection and handoffs |
| geometry | densificar_estrada_oeiras, densificar_fachadas_oeiras, gerar_referencia_oeiras, mascaras_oeiras, poses_geometricas_oeiras, densificar_geometria_oeiras, main3 | `part2` dense support, refinement and export, `main` geometry entry |
| perception | detector, segmentation, tracking, vehicle_motion, replay, localization, verify | `perception` image-space operations and local IDs, `motion` physical fitting, association and checks |
| surfaces | panels, facades, textures, ground, grade, road | `surfaces` panels and visibility, `road` both ground passes |
| visual | cameras, seeds, residuals, support, extensions, assemble | `cameras`, `gaussians` and shared panel and traffic readers in `surfaces` and `road` |
| visual | fit, extensions_fit, appearance, regularize, resolution, metrics | `training`, with the shared raster camera in `cameras` |
| visual and viewer | export, prepare, prepare_demo | `export`, including the shared GLB writer |
| src/shared | io, recordings, geometry | `utils` and `cameras` |
| viewer | native.js and inspection.js | `scene.js` alongside `app.js`, `overlays.js`, `index.html` and `style.css` |

The four `__init__.py` package markers, unused `model_library` validator, empty catalogue, experiment switches, plotting and transfer-only wrappers were removed. Detector settings and integrity checks live with their consumers. Historical comparisons stay in the private evidence archive.

## Credits and privacy

Person 1 supplied the metric reconstruction, Person 3 the detector, masks and tracking, and Person 2 the street model, integration and replay. The team integrated the full-rate identity and motion corrections. OpenCV, SciPy, PyTorch, gsplat and Ultralytics supply external algorithms and runtime components. DashSplat and Open Reality View informed the ground and camera work. The interface adapts FaceNinja under Apache 2.0. See [viewer credits](../viewer/CREDITS.md) for Three.js, Spark, traffic assets and the CC BY-NC 4.0 Juniper. Keep photographs, masks, fitted assets and the illustrated report private.
