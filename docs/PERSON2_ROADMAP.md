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
