# PIV Part III responsibilities

| Owner | Scope |
| --- | --- |
| Person 1 | Intrinsic and extrinsic calibration, SIFT and feature matching, RANSAC, fundamental and essential matrices, relative pose estimation, metric triangulation for scene geometry, global sparse reconstruction, multicamera alignment and ICP, and geometric validation. |
| Person 2 | Instance and semantic segmentation, static exclusion masks, tracking, multicamera object association, metric object and traffic sign localization, photographic road reconstruction, dense reconstruction from supplied poses, point cloud processing, meshing, texture mapping, Gaussian Splatting, semantic 3D models, Reality View and evaluation of these components. |
| Shared infrastructure | Common configuration and I/O, Tesla packet ingestion and SEI synchronization, calibrated geometry input adapters, provisional telemetry trajectories, file inventory and validation reporting. |

Person 1 delivers calibrated camera models, timestamped poses and a registered metric point cloud through person1_input/. Person 2 delivers native distorted exclusion masks and exact frame associations through the export-masks command. Person 2 imports that bundle and checks data consistency at the boundary. Person 2 object triangulation uses bearings from supplied poses and explicit correspondences. Person 1 owns triangulation used to estimate or reconstruct the classical scene geometry. [Geometry handoff contract](DATA_CONTRACT.md#replacement-geometry)

The viewer currently uses the supplied experimental V3 rig and mesh. V1 and telemetry poses retain their own coordinate frames. Synthetic fixtures exercise analytical and export paths. The original snapshots stay at their existing paths.

The current Person 2 implementation includes YOLO instance masks, per-camera BoT-SORT, ground-contact estimates, a photographic ground atlas, masked reconstruction handoff, export and the viewer. The reconstruction handoff's optional dense-pair check calls the supplied V3 routine. SPZ export uses FaceNinja's encoder. The viewer adapts FaceNinja conventions and uses Three.js and CC0 vehicle models. [Attribution](ATTRIBUTION.md) · [Person 2 roadmap](PERSON2_ROADMAP.md)
