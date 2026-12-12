# Oeiras checkpoint log

Run commands from the root with the project venv active and PYTHONPATH unset for that shell (host ROS plugins conflict with pytest). Private artifacts live under results/oeiras.

## 1 · Inputs and synchronization

Read the V3 processing snapshot before implementation. Reuse its rig order, BBBi packet fields, OpenCV mappings, optimized pose archive and textured GLB. Keep V1 separate. Inspected FaceNinja, DashSplat and Open Reality View. No reference changes.

Implemented and ran the equivalent of `python -m src audit` on both recordings. Both start with back nine SEI IDs ahead. Clip 1 front misses ID 81144 and has 2156 pictures. Both CSVs agree with packet fields. See inventory.json and manifest/ for per-stream and per-ID details. Three ingestion tests passed. Next implement pose and camera adapters.

## 2 · Trajectory and rig

Ran `python -m src poses`. The 181 pictures cover 16.9983–21.9994 s and 19.205536 m of integrated travel. Inspected trajectory.png. GPS comparison RMS is 0.127516 m over this window. Verified the 36 V3 timestamps and IDs, composed camera poses and all six scaled intrinsics. Eight tests passed. Next export the synchronized mesh scene.
