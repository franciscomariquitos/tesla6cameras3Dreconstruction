# Pipeline architecture

The project separates three coordinate sources. The SEI-only path starts at the selected front sample. V3 has an independently adjusted pose history anchored near 16 s. V1 is an earlier sparse reconstruction in its own frame. Only V3 is drawn in the default scene.

## Ownership and dependencies

`src/__main__.py` wires the CLI to `src/shared/` and `src/person2/`. Person 2 imports shared services and consumes geometry supplied through configuration. Shared code does not import Person 2. Validation reporting and binary image checks are shared. Demo and mask checks live in `src/person2/evaluation.py` and the CLI passes the checks directly to the shared reporter. Plane input loading belongs to the rig adapter. Localizing tracks belongs to Person 2's localization module, which uses tracking utilities for velocity estimates.

Synthetic fixtures exercise the replacement rig contract. Oeiras uses existing V3 experimental inputs for development. The definitive Person 1 bundle belongs under `person1_input/` with the geometry described in the [data contract](DATA_CONTRACT.md). Viewer code lives in `viewer/`. [Responsibilities](RESPONSIBILITIES.md)

## Stage dependencies

| Command | Inputs and work | Main products in results/oeiras |
| --- | --- | --- |
| audit | Discover archives or extracted videos, decode AVC and compare optional CSVs | cache/, inventory.json, manifest/ |
| poses | Integrate front speed and heading on PTS, compare local GPS | poses/CLIP/ |
| build | Check V3 transforms and SEI matches, sample photos, copy GLB, encode points | web/ |
| export-masks | Copy existing native binary masks and verify their timestamps and exact SEI associations | person1_masks/ |
| segment / track | YOLO-only inference or the existing joint YOLO and BoT-SORT pass | segmentation/ or inference/ |
| infer | YOLO26n-seg plus one BoT-SORT state per camera | inference/CLIP/CAMERA/ |
| localize | Selected tracked contact pixels, rig and provisional ground | tracks.json |
| atlas | Stream masked photographs through known poses into a plane | atlas/ or atlas-front/ |
| attach | Copy road texture and supported model poses, refresh viewer code | web/scene/ and web/ |
| prepare | Rectify masked views, replay sparse observations and optionally call V3 dense_pair | handoff/ |
| validate | Cross-check manifest links, images, transforms, SPZ header and binary masks | validation.json, input_files.json |
| spz | Encode a separate RGB PLY using the original FaceNinja encoder | clouds/ |

## Decisions

**Ingestion.** src/shared/recordings.py reads AVCC length-prefixed Tesla H.264 and the BBBi protobuf fields used by V3. PyAV demux and decode share one integer PTS clock per stream. Pending packets are queued by PTS. Retaining only metadata avoids a full decoded image cache. CSV rows can supply a missing field when packet ordinal and ID agree. Ambiguous IDs are excluded from the join. A master row may have fewer than six images. V3 requires exact matches at its 36 knots.

**Metric geometry.** src/shared/geometry.py exposes scaled OpenCV pinhole and fisheye models and interpolates camera rigs by linear translation and rotation SLERP. The V3 adapter checks all stored camera transforms and processing intrinsics. src/shared/recordings.py uses independent forward integration with no GPS fitting. GPS is converted from geodetic coordinates to ECEF and projected onto the first fix's tangent plane. The trajectory plot is a consistency check.

**Visualization.** src/person2/export.py uses FaceNinja's real encode_spz and timeline convention. The Three.js runtime and loaders come from the project-local npm package. The browser decodes the degree-zero SPZ into RGB points. The packed V3 GLB supplies original unlit textures and a sampled diagnostic cloud. Rendering is demand-driven while paused. Playback interpolates position and orientation between the exported photos. Compare selects a single photo pose for the entire render and projects with the corresponding off-axis camera matrix. It hides the path, models, grid and atlas. Its photograph uses the same K and crop as the rendered view. Browser tests limit HTTP requests to a temporary localhost origin.

**Masks and tracks.** src/person2/segmentation.py retains the detector results before the tracker filters candidates. It matches returned mask fingerprints to IDs and leaves ambiguous matches unassigned. The mask union includes untracked movable detections. A contact uses the midpoint of the lower support span at the last sufficiently populated row. A truncated bottom is discarded. The short smoke run is unsuitable for evaluating tracker accuracy. src/person2/localization.py uses front tracks by default. A future association provider can explicitly group camera IDs at a common sequence number.

**Ground and objects.** src/person2/localization.py intersects a world bearing with a planar road, equivalent to transforming the plane into the ego frame first. Separate symmetric perturbations test camera height, pitch and contact row. Robust Theil–Sen velocity fits are descriptive and motion can stay unknown. The display holds a stationary track at its median contact and interpolates other supported positions only over short gaps. Model sizes are category priors. For a vehicle viewed from behind the model centre is shifted half a template length forward. The browser discards nearby static fragments inside approximate oriented boxes while models are visible. This may leave holes or remnants. It never rewrites the input mesh.

**Ground atlas.** src/person2/ground.py builds a path-aligned raster around the V3 centreline and masks it to a 1.6 m radius corridor. Each texel centre maps to a world point on the provisional plane. The camera transform and lens model project it to raw image pixels. Bounds, depth, camera-specific crop and validity gate sampling. Colour uses bilinear interpolation and weights proportional to the camera weight times (near range / range) to the fourth power. Output confidence combines the best view weight and observation count. No colour is filled into unobserved cells. The corridor is a geometric prior. It can include pavement, kerbs, shadows and missed objects.

**Future reconstruction.** src/person2/reconstruction.py provides View, Depth and Surface formats, masked unprojection and isotropic initialization. The standalone preview calls the supplied V3 dense_pair function with the intersection of both masks because its API accepts a single validity map. Its optical-flow rotation correction affects only that test. The browser still uses the supplied V3 mesh. New MVS, TSDF, cleaning, meshing, texture optimization and Gaussian training backends can consume the same handoff. No training or full fusion job runs implicitly.
