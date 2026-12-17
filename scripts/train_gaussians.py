"""Fixed-count Phase 1 3DGS experiment. --check validates data without starting CUDA."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree

from src.shared.io import binary, save_image, save_json


def load_phase1(root: Path) -> tuple[dict, dict, dict]:
    """Cross-check the private dataset on disk before either training variant."""
    dataset = json.loads((root / "dataset.json").read_text())
    if (dataset["schema_version"], dataset["pixel_domain"], dataset["units"]) != (
        1,
        "rectified_opencv",
        "m",
    ):
        raise ValueError("Expected the Phase 1 rectified metric dataset")
    frames = dataset["frames"]
    if len({f["seq"] for f in frames}) != len(frames) or not np.all(
        np.diff([f["t"] for f in frames]) > 0
    ):
        raise ValueError("Repeated frames or unordered front times")
    groups = {}
    shape = frames[0]["size"]
    for split in ("train", "eval", "guard"):
        groups[split] = [f for f in frames if f["split"] == split]
        expected = dict(dataset, frames=groups[split])
        actual = json.loads((root / f"{split}.json").read_text())
        if actual != expected:
            raise ValueError(f"{split} manifest does not match the dataset")
    if not groups["train"] or not groups["eval"] or sum(map(len, groups.values())) != len(frames):
        raise ValueError("Incomplete train/eval/guard split")
    for f in frames:
        im = cv2.imread(str(root / f["image"]), cv2.IMREAD_UNCHANGED)
        if (
            f["camera"] != "front"
            or f["size"] != shape
            or im is None
            or im.dtype != np.uint8
            or im.shape != (shape[1], shape[0], 3)
        ):
            raise ValueError(f"Bad rectified frame {f['seq']}")
        valid = binary(root / f["valid"], tuple(shape))
        static = binary(root / f["static"], tuple(shape))
        if (
            np.any(static > valid)
            or not 0 < np.count_nonzero(static) == f["static_pixels"]
            or not 0 < np.count_nonzero(valid) == f["valid_pixels"]
        ):
            raise ValueError(f"Bad mask domain or support for {f['seq']}")
        K = np.asarray(f["K"])
        if (
            K.shape != (3, 3)
            or not np.isfinite(K).all()
            or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[2], [0, 0, 1])
        ):
            raise ValueError("Invalid rectified intrinsics")
        T = np.asarray(f["T_world_cam"])
        R = T[:3, :3]
        np.testing.assert_allclose(T[3], [0, 0, 0, 1])
        np.testing.assert_allclose(np.linalg.det(R), 1, atol=1e-8)
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-8)
        np.testing.assert_allclose(T @ f["T_cam_world"], np.eye(4), atol=1e-8)

    with np.load(root / dataset["seed"], allow_pickle=False) as archive:
        seed = dict(archive)
    xyz, rgb, ids = seed["xyz"], seed["rgb"], seed["ba_point_ids"]
    if (
        xyz.ndim != 2
        or xyz.shape[1] != 3
        or len(xyz) < 2
        or not np.isfinite(xyz).all()
        or rgb.dtype != np.uint8
        or rgb.shape != xyz.shape
        or ids.shape != (len(xyz),)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Invalid sparse seed")
    votes = json.loads((root / "seed_sources.json").read_text())
    train_ids = {f["seq"] for f in groups["train"]}
    if set(votes) != {str(p) for p in ids} or any(
        not v or not set(v) <= train_ids for v in votes.values()
    ):
        raise ValueError("Seed color contains unsupported or held-out observations")
    ply = PlyData.read(root / "pointcloud.ply")["vertex"]
    np.testing.assert_array_equal(xyz, np.column_stack([ply[k] for k in ("x", "y", "z")]))
    np.testing.assert_array_equal(rgb, np.column_stack([ply[k] for k in ("red", "green", "blue")]))
    return dataset, groups, seed


def photometric_l1(render, target, keep):
    """Select valid RGB pixels before subtraction and normalize over those samples."""
    return (render[keep] - target[keep]).abs().mean()


def raster_intrinsics(K: np.ndarray) -> np.ndarray:
    """Convert OpenCV integer centres to gsplat v1.5.3's half-integer grid."""
    shifted = np.array(K, dtype=np.float32, copy=True)
    shifted[:2, 2] += 0.5
    return shifted


def train(
    root: Path, groups: dict, seed: dict, variant: str, steps: int, random_seed: int, dest: Path
):
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("Training requires CUDA-enabled PyTorch with an accessible GPU")
    if importlib.metadata.version("gsplat").split("+")[0] != "1.5.3":
        raise SystemExit("Install the documented gsplat 1.5.3 backend before training")
    from gsplat import rasterization

    device = torch.device("cuda")
    if dest.exists():
        raise SystemExit(f"Run directory already exists: {dest}")
    dest.mkdir(parents=True)
    torch.manual_seed(random_seed)
    rng = np.random.default_rng(random_seed)
    xyz = seed["xyz"]
    nearest = cKDTree(xyz).query(xyz, k=2)[0][:, 1].clip(0.01, 1.0)
    n = len(xyz)
    quats = np.zeros((n, 4), dtype=np.float32)
    quats[:, 0] = 1
    colors = np.clip(seed["rgb"] / 255.0, 0.005, 0.995)
    initial = dict(
        means=xyz,
        quats=quats,
        log_scales=np.repeat(np.log(nearest)[:, None], 3, axis=1),
        opacity_logits=np.full(n, np.log(0.15 / 0.85)),
        rgb_logits=np.log(colors / (1 - colors)),
    )
    params = {
        name: torch.nn.Parameter(torch.tensor(value, dtype=torch.float32, device=device))
        for name, value in initial.items()
    }
    rates = dict(means=0.0002, quats=0.001, log_scales=0.005, opacity_logits=0.01, rgb_logits=0.01)
    optimizer = torch.optim.Adam([dict(params=[p], lr=rates[k]) for k, p in params.items()])

    def rasterize(f):
        K = torch.as_tensor(raster_intrinsics(f["K"]), device=device)[None]
        view = torch.as_tensor(f["T_cam_world"], device=device, dtype=torch.float32)[None]
        width, height = f["size"]
        rgb, _, _ = rasterization(
            params["means"],
            torch.nn.functional.normalize(params["quats"], dim=-1),
            params["log_scales"].exp(),
            params["opacity_logits"].sigmoid(),
            params["rgb_logits"].sigmoid(),
            view,
            K,
            width,
            height,
            packed=True,
            camera_model="pinhole",
        )
        return rgb[0]

    def read_view(f):
        image = cv2.imread(str(root / f["image"]))[:, :, ::-1].copy()
        target = torch.as_tensor(image, dtype=torch.float32, device=device) / 255.0
        valid = torch.as_tensor(binary(root / f["valid"], tuple(f["size"])) == 255, device=device)
        static = torch.as_tensor(binary(root / f["static"], tuple(f["size"])) == 255, device=device)
        return target, valid, static

    train_frames = groups["train"]
    order = [int(i) for i in rng.integers(len(train_frames), size=steps)]
    save_json(
        dest / "run.json",
        dict(
            dataset=str(root),
            variant=variant,
            steps=steps,
            seed=random_seed,
            initial_splats=n,
            frame_order=[train_frames[i]["seq"] for i in order],
            rates=rates,
            torch=torch.__version__,
            cuda=torch.version.cuda,
            gsplat=importlib.metadata.version("gsplat"),
            gpu=torch.cuda.get_device_name(device),
        ),
    )
    torch.cuda.reset_peak_memory_stats(device)
    for step, i in enumerate(order, 1):
        f = train_frames[i]
        target, valid, static = read_view(f)
        optimizer.zero_grad(set_to_none=True)
        loss = photometric_l1(rasterize(f), target, static if variant == "masked" else valid)
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Nonfinite loss at step {step}")
        loss.backward()
        optimizer.step()
        if step == 1 or step % 50 == 0:
            print(f"{step}/{steps}  L1={loss.item():.6f}", flush=True)

    metrics = {}
    with torch.no_grad():
        for f in groups["eval"]:
            target, valid, static = read_view(f)
            rgb = rasterize(f).clamp(0, 1)
            key = str(f["seq"])
            metrics[key] = {}
            for name, keep in (("valid", valid), ("static", static)):
                delta = rgb[keep] - target[keep]
                mse = delta.square().mean().item()
                metrics[key][name] = dict(
                    mae=delta.abs().mean().item(),
                    mse=mse,
                    psnr_db=float(-10 * np.log10(max(mse, 1e-12))),
                )
            preview = np.rint(rgb.cpu().numpy()[:, :, ::-1] * 255).astype(np.uint8)
            save_image(dest / "eval" / f"{key}.png", preview)
        np.savez_compressed(
            dest / "gaussians.npz",
            means=params["means"].cpu().numpy(),
            quats_wxyz=torch.nn.functional.normalize(params["quats"], dim=-1).cpu().numpy(),
            scales_m=params["log_scales"].exp().cpu().numpy(),
            opacities=params["opacity_logits"].sigmoid().cpu().numpy(),
            rgb=params["rgb_logits"].sigmoid().cpu().numpy(),
        )
    save_json(
        dest / "eval.json",
        dict(
            frames=metrics,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("results/oeiras-gs-phase1"))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--variant", choices=("baseline", "masked"))
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    if not args.check and (args.variant is None or args.steps <= 0 or args.seed < 0):
        parser.error(
            "Training requires an explicit --variant, positive --steps and nonnegative --seed"
        )
    dataset, groups, seed = load_phase1(args.dataset)
    print(
        f"Validated {len(dataset['frames'])} rectified images and {len(seed['xyz'])} sparse points"
    )
    if args.check:
        import torch

        print(
            f"PyTorch {torch.__version__}, CUDA build {torch.version.cuda}, available {torch.cuda.is_available()}"
        )
        return
    dest = args.run_dir or args.dataset / f"run-{args.variant}-{args.steps}-seed{args.seed}"
    if not dest.resolve().is_relative_to(Path("results").resolve()):
        parser.error("Save training outputs under results/")
    train(args.dataset, groups, seed, args.variant, args.steps, args.seed, dest)


if __name__ == "__main__":
    main()
