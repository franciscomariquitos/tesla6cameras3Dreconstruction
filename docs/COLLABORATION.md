# Team workflow

## Course repository

The authoritative project is [MEEC-PIV](https://github.com/fcbranco/MEEC-PIV) under `Projeto/Parte3/`. Develop there on topic branches and submit pull requests to course `main`. Prior course parts have their own directories. The Part III import uses Git subtree with full source history. Use a merge commit for the integration PR to preserve that history.

Every student needs access to the private course repository. Confirm repository visibility and write access before publication. Obtain the team's agreement before publishing any Part III source or history to a public repository.

```bash
git clone git@github.com:fcbranco/MEEC-PIV.git
cd MEEC-PIV
git switch main
git pull --ff-only
git switch -c person2/viewer  # Person 1 uses person1/calibration. Person 3 uses person3/segmentation.
cd Projeto/Parte3
```

Set up the environment from this directory using the [README](../README.md#setup). Use the same directory for Python modules, npm and the local viewer. Keep datasets, credentials, local environments, weights and generated output out of commits. Use focused commits and request review from everyone affected by shared interfaces. Check `git diff --cached --stat` from the course root before committing. Push your topic branch to course origin and open a PR into main. If a merge conflicts, use `git status`, resolve the relevant files with their owners, stage the resolutions and rerun tests before completing the merge.

## GitHub Actions and ownership

GitHub discovers workflows and CODEOWNERS at the course repository level. The imported `.github/workflows/cpu.yml` and `.github/CODEOWNERS.example` are carried with Part III for reference and portfolio export.

For later maintainer activation, add a distinct root workflow such as `.github/workflows/parte3-cpu.yml`. Scope push and PR path filters to `Projeto/Parte3/**` and that root workflow file. Use `defaults.run.working-directory: Projeto/Parte3`. Set the FaceNinja checkout action's `path` to `Projeto/Parte3/references/diy-tesla-fsd-reality-view` because action paths are checkout-root relative. Run the synthetic test suite with its pinned public reference files and no private data. Merge rules from the nested template into the effective course CODEOWNERS with directory paths prefixed by `/Projeto/Parte3` and the catch-all scoped to `/Projeto/Parte3/**`. Replace the three placeholders with accounts that have write access. Put the more specific rules after the broader course rules. Keep the existing course owners, workflows and settings in place.

## One-way portfolio export

Course main is the input side. The [portfolio repository](https://github.com/franciscomariquitos/tesla6cameras3Dreconstruction) receives only the contents and history of `Projeto/Parte3`. In the root of the course clone, after the integration PR is merged and with a clean checkout, use:

```bash
git fetch origin main
git subtree split --prefix=Projeto/Parte3 origin/main -b parte3-portfolio-export
git fetch git@github.com:franciscomariquitos/tesla6cameras3Dreconstruction.git main
git merge-base --is-ancestor FETCH_HEAD parte3-portfolio-export &&
  git push git@github.com:franciscomariquitos/tesla6cameras3Dreconstruction.git parte3-portfolio-export:refs/heads/main
```

For repeat exports refresh the local split branch with another `git subtree split -b` run. If the ancestry check fails, inspect the portfolio-only commits and integrate any desired source changes via a course PR. Preserve both histories and agree on a fast-forward reconciliation before updating the portfolio. Keep direct development in the course repository. Confirm destination visibility and publication approval before each first public distribution.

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
