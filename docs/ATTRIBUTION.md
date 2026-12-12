# Sources

- FaceNinja, DIY Tesla FSD Reality View, f85a15b, Apache 2.0. The viewer adapts the timeline, pose interpolation, coordinate mapping and vehicle loading from viewer/viewer3d.html. The exporter calls tools/export_web3d.py directly. The original LICENSE, NOTICE and LICENSES.md are included with the local demo. Reference files remain unchanged.
- The illustrative ego SUV and traffic templates are tevy.dev CC0 models from the reference assets/traffic directory. The separate assets/car.glb has unverified provenance and is excluded. No reference driving scenes or research weights are included.
- The viewer uses the local Three.js r180 npm package and its loader dependencies. Its license accompanies the export.
- The supplied project V3 code and artifacts are the source for SEI conventions, rectification, camera ordering, optimized poses, GLB and plane priors. See data/pointclouds/v3/LEIA-ME.md. The new code adapts the packet reader and camera math, reusing existing results without rerunning BA, SGM or fusion.
- DashSplat 56c652f (Apache 2.0) informed packet pairing, ground visibility, masking and tracking. Open Reality View 80a0db0 (PolyForm Noncommercial) was consulted for camera frames, motion stereo and ground mosaics. No code or models from these repositories are redistributed.
- Ultralytics YOLO26n-seg and BoT-SORT are optional local dependencies, subject to Ultralytics licensing. The weights and derived Tesla data stay out of version control.
