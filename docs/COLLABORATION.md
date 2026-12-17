# Team workflow

## One authoritative private repository

Use `franciscomariquitos/tesla6cameras3Dreconstruction`. Francisco coordinates integration. Each student needs private read access and write access for their branches. Keep main stable. The course repository holds a pointer only.

Before publication verify the destination, private visibility, access, author email metadata, camera notes, recording identifiers and history with the team. Inspect all local branches, tags, staged paths, largest blobs and secrets. If sensitive content appears, pause publication, revoke exposed credentials, restrict access and agree on remediation before any history rewrite. Ignoring a file does not remove its history.

The local main at 664e04a is an ancestor of the audited feature tip b812c5c. Keep the local rollback tag private. After approval, first check the remote without changing it.

```bash
git remote -v
git status --short --branch
git log -1 --oneline feature/semantic-reconstruction
git merge-base --is-ancestor main feature/semantic-reconstruction
git ls-remote --symref origin HEAD 'refs/heads/*'
```

Only for an empty, confirmed private destination after review of the integration tip, publish that exact tip as main. Never push the old local main first.

```bash
git push origin feature/semantic-reconstruction:refs/heads/main
git fetch origin
git switch main
git merge --ff-only origin/main
git branch --set-upstream-to=origin/main
```

If the destination has history, fetch and inspect it first. Coordinate any unrelated history with its maintainer. With a compatible existing main, publish only the feature branch with `git push -u origin feature/semantic-reconstruction`, then open a reviewed PR into main. Do not force-push. Confirm the default branch and exact merged commit on GitHub.

Replace every handle in .github/CODEOWNERS.example and rename it CODEOWNERS after confirming the three accounts. Require PR review, passing CPU checks, no force pushes and no branch deletion on main where available. Request approval from every affected student on shared code, profiles, coordinate conventions and contracts. A single owner review is insufficient for the team agreement. The workflow uses synthetic inputs and a pinned public FaceNinja sparse checkout. It sends no project results to CI.

## Daily development

```bash
git clone git@github.com:franciscomariquitos/tesla6cameras3Dreconstruction.git
cd tesla6cameras3Dreconstruction
git switch -c person3/tracking-localization origin/main
# Follow the setup in README.md, edit, then review only intended paths.
git add src/person3/localization.py tests/test_localize.py
git diff --cached
.venv/bin/python -m pytest -q
git commit -m "Validate track support against the recording"
git fetch origin
git merge origin/main
git push -u origin HEAD
```

Use focused branches such as person1/calibration, person1/classical-reconstruction, person2/gaussian-splatting, person2/meshing, person2/viewer, person3/segmentation or person3/model-library. If a merge conflicts, inspect `git status`, agree on semantics with the owner, edit the marked files, stage only resolved paths, rerun tests and use `git merge --continue`. Use `git merge --abort` to abandon an unresolved merge. Open a PR into main describing data versions, checks, uncertainty and compatibility. Reviewers use the same private inputs. Update local main with `git pull --ff-only` on main.

## Course pointer

No live path or permissions have been verified. In an authorized checkout of fcbranco/MEEC-PIV, verify repository identity, default branch, write or PR rights, available path and .gitmodules. Confirm that graders have separate private access to the project. Stop if the path exists, is already registered, or points elsewhere. After explicit course integration approval and publication of the reviewed project commit, run on a course feature branch from its updated default branch.

```bash
git remote -v
git status --short
git ls-tree HEAD -- Projeto/Parte3
git submodule status
test ! -e Projeto/Parte3 && test ! -L Projeto/Parte3
git switch -c project/parte3-pointer
git submodule add git@github.com:franciscomariquitos/tesla6cameras3Dreconstruction.git Projeto/Parte3
git -C Projeto/Parte3 rev-parse HEAD
git add .gitmodules Projeto/Parte3
git diff --cached --submodule
git commit -m "Reference the reviewed six-camera reconstruction"
```

Submit a course PR with maintainer approval. The index entry must have mode 160000. For readers and for subsequent updates use the following commands separately.

```bash
git clone --recurse-submodules git@github.com:fcbranco/MEEC-PIV.git
# Or inside an existing course checkout
git submodule update --init --recursive -- Projeto/Parte3
# Maintainer only, on a fresh course branch with a clean submodule
git -C Projeto/Parte3 fetch origin main
git -C Projeto/Parte3 switch --detach origin/main
git diff --submodule
git add Projeto/Parte3
git commit -m "Advance Parte3 to the reviewed main commit"
```

Check the exact SHA against the approved release before committing. Never develop a second copy inside the course repository.

## Restricted artifact inventory

Use a restricted team Drive folder with named student access. No public links, credentials, machine configuration or raw imagery in issues, logs or PRs. Each owner publishes a versioned folder with relative paths, format, provenance, source commit, conventions and SHA-256 list. Verify from the root with `sha256sum -c results/delivery.sha256`. Keep previous versions. Transfer only required rows below. The Oeiras snapshot refers to b812c5c.

| Owner | Local paths and format | Use |
| --- | --- | --- |
| Team | data/raw/ original two ZIPs, data/telemetry/ original CSVs | Full audit or Person 1 reconstruction |
| Team | results/oeiras/inventory.json and manifest/ (~5 MB), matching cache/ MP4 paths as needed | Exact SEI/PTS, only download cameras being decoded. Keep the relative paths in inventory |
| Person 1 | person1_input/ NPZ, PLY and provenance notes | Future definitive release |
| Team | data/calibration/tesla_calibration_6_cameras.zip, data/pointclouds/v3/poses_e_intrinsecos.npz and diagnostico/planes.json | V3 provisional rig, poses and plane for localization or overlays |
| Person 2 | V3 Oeiras_16_30s.glb, results/oeiras/atlas/ and web/ | Build with GLB or use prebuilt web (~168 MB) and atlas for attach. Playback alone needs only web |
| Person 2 | results/oeiras-gs-phase1/ (~42 MB), V3 diagnostico/sparse_bundle_adjustment.npz | CPU check uses prepared folder alone. Replay adds BA archive, rig, manifest and cached front video |
| Person 3 | results/oeiras/inference/ (~16 MB), tracks.json and person1_masks/ (~1 MB) | Existing provisional observations, states and independent classical masks |
| Person 3 | person3_input/ JSON and PNGs, assets/models/ licensed GLB, weights/ optional local PT | New delivery by run and geometry version. Weights only for inference |

Snapshot SHA-256 values for the private handoff follow. Generated files may change after a rerun.

```text
c0417176edba0eeea81bafa7f041906f0159048de114258708916a2637e14401  results/oeiras/inventory.json
ceca603de24a81aead6e89f717ba631c6b451d059f105356e5f4401edd32713f  results/oeiras/tracks.json
f9aa929fb68ddf50a649a5327bdf02494876c5f5fc39bb3d88c7f4e6f9637778  results/oeiras-gs-phase1/dataset.json
fb58a77b9829117941979919ad2997215604ae0f98fb4b7141e1afe231fd35da  results/oeiras-gs-phase1/seed.npz
```
