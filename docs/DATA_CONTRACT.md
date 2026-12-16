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

## Replacement geometry

| Source | Use |
| --- | --- |
| Synthetic fixtures | Analytical tests and the synthetic export test build their own rig and registered cloud. |
| Experimental V3 | The default Oeiras configuration reads the existing V3 rig and GLB in place. |
| Definitive Person 1 handoff | Supply calibrated camera models, extrinsics, timestamped poses and a registered metric point cloud for the same recording and world frame. Deposit the bundle locally under data/person1_input/. |

V1 stays in its own coordinate frame and can be exported independently with `spz`. The output of `poses` uses its own provisional telemetry origin. Register any source explicitly before combining it with a different world frame.

To use Person 1's definitive solution, create a JSON profile overriding the relevant top-level keys in configs/oeiras.json. A nested object is merged one level deep. Override rig, calibration, cloud and provenance together, plus clip and time ranges if needed. Set mesh to null for cloud-only viewing. Supply a registered plane or select the documented fallback explicitly. Use a distinct output directory under results/ and rerun audit there.

| Input | Required representation |
| --- | --- |
| rig | NPZ times (N,), strictly increasing in front clip seconds, T_world_ego (N,4,4), T_ego_cam (M,4,4), cameras (M,) Unicode. Optional frame_seq_no (N,) enables exact validation. At least two poses. |
| calibration | ZIP or directory of CAMERA.npz files with K (3,3), image_size (2,), dist and model. A model containing fisheye uses OpenCV fisheye, otherwise pinhole. The camera API can also read a single pinhole MAT. |
| extrinsics | Optional fallback when T_ego_cam is absent. Requires camera_to_front_R and camera_center_in_front_m per camera in the supplied front-relative convention. |
| mesh | Registered, self-contained Y-up GLB. Set null for cloud-only export. The automatic texture sampler expects the V3 packed layout. Provide a cloud for other GLB layouts. |
| cloud | Registered world Z-up RGB PLY, vertex properties x, y, z, red, green, blue with byte colours. Required for the Person 1 handoff and for cloud-only export. The default V3 preview can sample its supplied GLB. |
| planes | JSON list of near-horizontal planes with normal and center. plane_index selects an entry. Use null for an explicitly assumed z = 0 plane. |
| handoff | Set sparse and v3_dense to null to disable V3-specific diagnostics on unrelated geometry. Match the camera list and intervals to the new recording. |
| provenance | User-facing label for the geometry source and its validation status. |

The mesh, plane, poses, landmarks and cloud must already share the same world, units and scale. The pipeline does not register them. Rebuild derived layers after changing the rig or any calibration. A missing camera or mismatched knot is an error. For another clip, change clip, intervals, rig and environmental assets together. configs/clip2-poses.json is a telemetry-only profile.

## Semantic products

inference/CLIP/CAMERA/frames.json contains parameters and frame records. Each record includes clip, camera, master t, local_t, pts, frame_seq_no, size, space, valid and detections. File paths in a record are relative to the camera folder. Each detection includes class_id, label, confidence, raw xyxy, PNG mask, optional track and optional contact_px. IDs use CLIP/CAMERA/NUMBER. They persist only within that run. Sampled camera streams have different time steps.

- instances/ uses 255 for foreground. valid/ uses **255 for usable static candidates and 0 for exclusion**. Both are native raw pixels. COCO classes 0, 1, 2, 3, 5 and 7 are conservatively excluded plus an 8 px margin. Classes 9 and 11 remain possible landmarks. The valid mask cannot guarantee a truly static scene.
- tracks.json stores acceptance or rejection, worst separate shifts in metres, per-track sample times and XYZ, planar velocity and motion status. Plane coefficients define z = ax + by + c. The motion label is a heuristic. The supplied two estimates have no independent object ground truth.
- atlas/STEP/ contains a colour PNG with observed alpha, coverage.png, heuristic confidence.png and 16-bit observations.png. metrics.json gives corners in world XY in top-left, top-right, bottom-right, bottom-left order. Width follows the overall driving chord. The row axis points right. The texel centre at column i and row j is offset by (i + 0.5, j + 0.5) texels from the upper left.

## Browser and backend products

web/scene/timeline.json uses FaceNinja fields T_we, t, front, ground and static, with added raw frame identifiers, speed, rectified path, calibration, plane, environment and optional overlays. All scene paths are relative to web/scene/. The GLB is loaded directly. static.spz contains degree-zero, constant-scale, untrained point samples. Semantic entries carry [t,x,y,z] display contacts, source, dimensions, orientation prior and motion. The renderer suppresses interpolation outside supported intervals.

handoff/views.json indexes lossless rectified RGB and binary valid masks at 960 × 622, K and row-major T_world_cam. Depth.z_m is optical-axis depth on that rectified grid. Zero-weight or invalid pixels are excluded. Surface.xyz is world Z-up and faces are zero-based. pair/static.npz holds xyz, byte rgb, w and sigma for initialization. pair/static.spz is a preview. pair/mesh.npz retains faces separately. Training would produce a different artifact with learned parameters.
