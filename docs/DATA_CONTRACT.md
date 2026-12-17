# Data contract

Paths are relative to the project root unless a specific index says otherwise. JSON contains finite values. NPZ archives use numeric arrays and Unicode strings with pickle disabled. All lengths are metres, times seconds, speeds m/s and angles radians except explicit degree fields and display km/h.

## Coordinates

- Matrices act on homogeneous column vectors. A transform T_A_B maps frame B to frame A. Translation occupies the fourth column. NumPy uses ordinary 4 × 4 arrays. Flattened JSON matrices use row-major order. Load them with Three.js Matrix4.set(...values).
- Ego has +X forward, +Y left, +Z up. Its V3 origin is the optimization reference close to the front optical centre. The original seed height is 1.45 m. The fitted height varies. The SUV is illustrative and placed with an assumed 0.8 m rearward centre offset.
- OpenCV has +X right, +Y down, +Z optical forward. T_world_cam = T_world_ego @ T_ego_cam. Inverse rotation is R transpose and inverse translation is −R transpose times t.
- The telemetry world has east, north, up axes. Heading in degrees increases clockwise from north. Yaw is π/2 minus unwrapped heading in radians. Stationary zero speed contributes zero distance. Invalid endpoints, non-increasing PTS, or gaps exceeding 0.5 s fail integration. Interior missing speed or heading can be interpolated across shorter bounded gaps and is flagged. Only forward driving is supported. GPS fixes use zero ellipsoid height and a local comparison origin.
- V3 uses a local ENU-like world seeded from telemetry near the first rig instant and subsequently adjusted. V3 vehicle_R and vehicle_P form T_world_ego. Q and C form T_ego_cam. Rs and Cs represent composed camera-to-world rotations and centres. The supplied provisional JSON instead maps camera coordinates into the front optical frame. Its adapter follows the V3 optical basis conversion (z, −x, −y).
- Three.js world coordinates are (x, z, −y). Use that rotation once. V3 texture_planes.py already applies it to GLB vertices. The point samples invert it on export and reapply it in the viewer. Camera comparison additionally converts OpenGL's local −Z forward and +Y up to OpenCV axes.

## Recordings and manifest

Input names are CLIP-CAMERA.mp4 or ZIP members of that form. Camera order in V3 is front, back, left_repeater, right_repeater, left_pillar, right_pillar. The archive uses rear.npz for back. Raw sizes are 2896 × 1876 front and 1448 × 938 elsewhere. Calibration sizes use width then height. Rectification retains scaled K. Use nearest-neighbour for masks and zero at invalid edges.

- inventory.json records stream time bases, dimensions, packet and picture counts, start offsets, ID anomalies, CSV comparisons and join counts. input_files.json lists paths and byte sizes of configured inputs after validation.
- manifest/CLIP/CAMERA.json contains decoded index, packet ordinal, integer pts, local t since first decoded PTS, frame_seq_no and available SEI fields. Original CSV names end in CAMERA_sei.csv. The front and right pillar CSVs in this workspace belong to clip 1.
- manifest/CLIP/sync.json contains front-clock t, frame_seq_no and a cameras mapping to zero-based local decoded indices. Equal local indices and local t are never used as camera joins. Joining IDs establishes recorded sequence correspondence. Exposure skew and rolling shutter are unmeasured.
- poses/CLIP/vehicle_poses.npz contains times, frame_seq_no, speed_mps, yaw_rad, east_m, north_m, distance_m, displacement_m, interpolated, gps_east_m, gps_north_m and T_world_ego. The CSV expands the matrix as T00 through T33. Invalid GPS can be NaN in numeric output.

## Definitive Person 1 bundle

The definitive profile uses only `person1_input/README.md`, `pointcloud.ply` and `cameras.npz`. The point cloud is registered to the camera pose world, with XYZ in metres and optional byte RGB. The adapter validates the data format. Person 1 verifies physical scale, calibration and geometric accuracy.

`cameras.npz` uses numeric arrays and Unicode strings with pickle disabled. N is the number of pose knots and M is the number of cameras. Preserve MATLAB or Python's explicit array dimensions when packaging.

| Key | Shape and meaning |
| --- | --- |
| `schema_version`, `clip` | Scalar integer 1 and exact recording identifier |
| `cameras` | (M,) unique Tesla camera names, including front |
| `image_size`, `K` | (M,2) integer width and height, and (M,3,3) native intrinsics for the original lens and resolution |
| `model`, `dist`, `dist_count` | (M,) model names, (M,D) padded finite coefficient rows, and (M,) integer active lengths. Use opencv_pinhole with 0, 4, 5, 8, 12 or 14 coefficients, or opencv_fisheye with 4. |
| `T_ego_cam`, `T_world_ego` | (M,4,4) optical-to-ego transforms and (N,4,4) ego-to-world poses |
| `times`, `frame_seq_no` | (N,) increasing front-clock seconds and exact increasing integer SEI IDs. At least two knots. |
| `frame_pts`, `frame_present` | (N,M) raw integer video PTS and boolean or 0/1 presence flag. Front must be present. PTS is ignored where the flag is zero. |
| `pts_time_base` | (M,2) positive integer numerator and denominator for seconds per PTS tick |
| `ground_plane_world` | Optional (3,) coefficients a, b, c for z = ax + by + c, in the same metric world |
| `delivery_notes` | Optional provenance, supplied by the adapter from the notes file |

OpenCV pinhole coefficient order is k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4, tauX, tauY, using the prefix for the supported length. OpenCV fisheye order is k1 through k4. Distortion length zero is pinhole without lens distortion. Extra columns in a padded row are ignored.

The loader matches each supplied association to decoded PTS at the same SEI ID and checks dimensions and time base. It interpolates supplied poses within the knot interval. A shared pose time describes a rig pose on the front clock. Individual camera PTS values identify exposures and preserve their local clocks. They do not model rolling shutter or compensate for unknown exposure skew.

Use the supplied ground plane for metric localization and the atlas. Explicitly set `assume_flat_ground` to true only to choose the provisional z = 0 plane for those operations. Cloud-only viewing uses a z = 0 display reference when the bundle has no plane. Select a distinct results directory for each geometry delivery.

### Development geometry

The default profile reads the existing V3 rig, GLB and plane at their original paths. V3 is a supplied visual experiment. The optional diagnostic reuses V3 code. V1 keeps its own coordinate frame and can be exported independently with `spz`. SEI-only poses use a separate telemetry origin. Synthetic tests exercise both the legacy development input format and the definitive bundle. Switching to the Person 1 profile disables V3 mesh, plane and diagnostic inputs.

## Pixel domains

| Product or operation | Domain |
| --- | --- |
| Decoded original frames, YOLO boxes and contacts, instance masks, exclusion masks | Original distorted resolution, with x right and y down. Pixels use the OpenCV zero-based image convention. Arrays index row then column. |
| `K` in cameras.npz | Intrinsics at the native distorted frame size. Raw projection applies lens distortion and raw ray unprojection removes it. |
| Rectified reconstruction frames and masks | Image and mask use the same calibration map. The target rectified K comes from scaling the supplied K to the output dimensions. Resample masks with nearest neighbour and mark out-of-bounds pixels invalid. |
| Rectified projection, handoff and viewer Compare | Pinhole projection with the rectified K and zero applied distortion. |
| Viewer original photo and annotated preview | Display-sized copies. Their dimensions do not define the native mask grid. |

Never overlay a native mask directly onto a rectified image. Use the same rectification map as the image, or apply the native mask in the original distorted domain.

## Semantic products

inference/CLIP/CAMERA/frames.json contains parameters and frame records. Each record includes clip, camera, master t, local_t, pts, frame_seq_no, size, space, valid and detections. File paths in a record are relative to the camera folder. Each detection includes class_id, label, confidence, raw xyxy, PNG mask, optional track and optional contact_px. IDs use CLIP/CAMERA/NUMBER. They persist only within that run. Sampled camera streams have different time steps.

- instances/ uses 255 for foreground. valid/ uses **255 for usable static candidates and 0 for exclusion**. Both are native raw pixels. COCO classes 0, 1, 2, 3, 5 and 7 are conservatively excluded plus an 8 px margin. Classes 9 and 11 remain possible landmarks. The valid mask cannot guarantee a truly static scene.
- tracks.json stores acceptance or rejection, worst separate shifts in metres, per-track sample times and XYZ, planar velocity and motion status. Plane coefficients define z = ax + by + c. The motion label is a heuristic. The supplied two estimates have no independent object ground truth.
- atlas/STEP/ contains a colour PNG with observed alpha, coverage.png, heuristic confidence.png and 16-bit observations.png. metrics.json gives corners in world XY in top-left, top-right, bottom-right, bottom-left order. Width follows the overall driving chord. The row axis points right. The texel centre at column i and row j is offset by (i + 0.5, j + 0.5) texels from the upper left.

### Exclusion mask delivery

`export-masks` copies the existing native binary PNGs to `person1_masks/` and publishes `manifest.json`. Each entry includes recording, camera, SEI ID, integer PTS, PTS time base, front-clock seconds, native width and height, pixel domain, mask path, excluded class IDs and dilation margin. Paths are relative to the delivery directory. Missing entries mean no processed mask. Each exclusion mask uses 255 for candidate static pixels and 0 for exclusion.

An instance mask uses 255 for that instance’s foreground. The exclusion mask combines potentially movable classes and their margin, regardless of tracking confirmation or observed motion. Static traffic signs remain outside the excluded class set. Motion classification is stored separately on estimated 3D tracks. It does not change any exclusion mask. Semantic road masking and motion-aware exclusion are future work.

## Browser and backend products

web/scene/timeline.json uses FaceNinja fields T_we, t, front, ground and static, with added raw frame identifiers, speed, rectified path, calibration, plane, environment and optional overlays. All scene paths are relative to web/scene/. The GLB is loaded directly. static.spz contains degree-zero, constant-scale, untrained point samples. Semantic entries carry [t,x,y,z] display contacts, source, dimensions, orientation prior and motion. The renderer suppresses interpolation outside supported intervals.

handoff/views.json indexes lossless rectified RGB and binary valid masks at 960 × 622, K and row-major T_world_cam. Depth.z_m is optical-axis depth on that rectified grid. Zero-weight or invalid pixels are excluded. Surface.xyz is world Z-up and faces are zero-based. pair/static.npz holds xyz, byte rgb, w and sigma for initialization. pair/static.spz is a preview. pair/mesh.npz retains faces separately. Training would produce a different artifact with learned parameters.

## Three-person handoff

The shared frame key joins inventory, camera manifest and sync by recording, camera, zero-based decoded index, integer PTS and rational stream time base. SEI may be absent from an original frame. Only unique exact SEI matches enter synchronized products. A missing camera or ID stays missing. `local_t` measures seconds since the first stream PTS. `t` uses front-clock seconds. Use the original elapsed times for motion. `space=raw` means distorted native width and height. On resize scale K rows by new/old width and height respectively. Rectification maps each target pixel back to native sampling coordinates. Phase 1 requires all four bilinear contributors to be valid. Other rectified mask products use nearest-neighbour and an invalid border.

Person 3 supplies the same camera directories under `person3_input/inference/`. New frame records include `index` and `pts_time_base`. Legacy records derive both from the exact manifest join. The detection address is the frame key plus detection ordinal within this run. Preserve record order. `parameters.weights` and `parameters.tracker` identify detector and tracker alongside the inference settings. Record package versions and weight checksums with the delivery. The optional track ID on each detection provides the association without a second file. Equal suffixes across streams do not establish identity. Unknown IDs are null. A processed empty frame has an explicit PNG. Missing files and inconsistent dimensions, polarity or domains fail validation.

Preliminary masks need no poses. Person 1 can use a versioned export first, then supply calibrated geometry. Person 3 can evaluate motion with that geometry and issue a new delivery. Person 2 pins the chosen masks per experiment. Class membership never establishes physical motion. Do not triangulate a moving target across distinct times as if it were fixed.

### Object states

`person3_input/tracks.json` is the portable form of the localization output. It includes `schema_version=1`, `world` and `tracks`. The same world appears in timeline.json, semantic.json and new atlas metrics. Copy the world from the applicable build or use `src.shared.geometry.world_identity(cfg)`.

- The world has clip, geometry (v3 or person1), version, units (m), axes (world_z_up) and clock (front_seconds). Version is hexadecimal SHA-256 of concatenated binary SHA-256 digests, in order, of the V3 rig and calibration ZIP or definitive cameras.npz and pointcloud.ply. For unpacked calibration use sorted NPZ files. Repackaging changes the fingerprint. Registration of a new visual mesh is still the producer's responsibility.
- Each track has a recording-prefixed unique id, label, source, motion (stationary, moving or unknown), optional planar velocity_mps, dimensions_m as [length,width,height] or null, dimensions_source, yaw_rad or null, anchor, asset_id or null and ordered samples. Yaw is a track-level heading from world +X towards +Y about +Z. The current estimator supplies class priors and null orientation. Full time-varying rotation remains future work.
- Each sample records t, seq, supporting camera, xyz in world metres and status (estimated or unavailable). Record null xyz for unavailable positions. Source track, confidence, perturbation shifts and rejected attempts can accompany the samples. Use ground_center for a supplied ground anchor or visible_support for the legacy contact estimate. The legacy vehicle display applies a half-length shift for visible support only. No position is extrapolated. Missing dimensions require a catalog prior or suppress display. Display yaw uses velocity for moving objects or median ego heading when available, otherwise zero. The legend labels the fallback.
- The legacy unversioned track file is accepted only by its pinned digest with the original V3 geometry. Deliver new states with explicit world metadata. Independent timestamp checks compare each sample with sync.json. Only use matching scene versions.

### Asset catalog

`assets/catalog.json` has schema_version 1 and a models list. Each entry requires a unique id (letters, digits, underscore or hyphen), label, version string, path relative to the catalog under models/, positive dimensions_m [length,width,height], units m, up +Y, forward +Z, anchor ground_center, author, source and license. Use self-contained GLB 2 with embedded resources. Explicit asset_id selects the matching class entry. Null selects the existing illustrative templates. Invalid paths, unsupported axes and unknown IDs fail. Validate the actual shape, dimensions and licensing manually.

### Independent scene inputs

`build` writes the timeline, calibrated photographs, trajectory and static resources. `attach` checks the rig and plane and reads completed objects without running localization. Choose web_output, objects and catalog separately in a profile. Set display.tracks false or display.atlas_m null to omit either layer. Optional display.predictions lists camera names to stage under scene/predictions with frame-relative PNGs and a timeline index. These are native observations, independent of the resized front photos. Browser drawing of masks, boxes, IDs, trajectory traces and trained splats is pending. Never label the static SPZ as a trained Gaussian scene.
