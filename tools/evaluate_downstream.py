r"""Full-scene block-voting evaluation of a trained PointNet++ checkpoint."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.scannet_pseudo_dataset import read_scene_list
from models.pointnet2_sem_seg import PointNet2SemSeg

NUM_CLASSES = 4
CLASS_NAMES = ("floor", "wall", "ceiling", "object")


def load_checkpoint(path: Path, device: torch.device) -> dict[str, object]:
    """Load a full checkpoint on both old and new PyTorch releases."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def confusion_matrix(targets: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    valid = (targets >= 0) & (targets < NUM_CLASSES)
    encoded = targets[valid] * NUM_CLASSES + predictions[valid]
    return np.bincount(
        encoded,
        minlength=NUM_CLASSES * NUM_CLASSES,
    ).reshape(NUM_CLASSES, NUM_CLASSES)


def metrics(matrix: np.ndarray) -> dict[str, object]:
    data = matrix.astype(np.float64)
    tp = np.diag(data)
    support = data.sum(axis=1)
    predicted = data.sum(axis=0)
    union = support + predicted - tp
    iou = np.divide(tp, union, out=np.full(NUM_CLASSES, np.nan), where=union > 0)
    accuracy = np.divide(
        tp, support, out=np.full(NUM_CLASSES, np.nan), where=support > 0
    )
    total = data.sum()
    return {
        "miou": float(np.nanmean(iou)),
        "overall_accuracy": float(tp.sum() / total) if total else 0.0,
        "mean_class_accuracy": float(np.nanmean(accuracy)),
        "iou": iou,
    }


def block_indices(
    xyz: np.ndarray,
    block_size: float,
    stride: float,
) -> list[np.ndarray]:
    minimum = xyz[:, :2].min(axis=0)
    maximum = xyz[:, :2].max(axis=0)
    x_starts = np.arange(minimum[0], maximum[0] + 1e-6, stride)
    y_starts = np.arange(minimum[1], maximum[1] + 1e-6, stride)
    result: list[np.ndarray] = []
    for x_start in x_starts:
        for y_start in y_starts:
            selected = np.flatnonzero(
                (xyz[:, 0] >= x_start)
                & (xyz[:, 0] <= x_start + block_size)
                & (xyz[:, 1] >= y_start)
                & (xyz[:, 1] <= y_start + block_size)
            )
            if len(selected) >= 32:
                result.append(selected)
    return result


def chunks_with_padding(
    indices: np.ndarray,
    num_points: int,
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, np.ndarray]]:
    shuffled = indices.copy()
    rng.shuffle(shuffled)
    output = []
    for start in range(0, len(shuffled), num_points):
        real = shuffled[start : start + num_points]
        if len(real) < num_points:
            padding = rng.choice(real, size=num_points - len(real), replace=True)
            sampled = np.concatenate([real, padding])
        else:
            sampled = real
        output.append((sampled, real))
    return output


def infer_scene(
    model,
    xyz: np.ndarray,
    rgb: np.ndarray,
    device,
    num_points: int,
    block_size: float,
    stride: float,
    batch_size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    score_sum = np.zeros((len(xyz), NUM_CLASSES), dtype=np.float64)
    vote_count = np.zeros(len(xyz), dtype=np.int64)
    rng = np.random.default_rng(seed)

    prepared: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for indices in block_indices(xyz, block_size, stride):
        for sampled, real in chunks_with_padding(indices, num_points, rng):
            local_xyz = xyz[sampled].astype(np.float32, copy=True)
            local_xyz -= local_xyz.mean(axis=0, keepdims=True)
            local_rgb = rgb[sampled].astype(np.float32, copy=True) - 0.5
            features = np.concatenate([local_xyz, local_rgb], axis=1)
            prepared.append((features, sampled, real))

    # Safety fallback for unusually sparse/narrow scenes.
    if not prepared:
        all_indices = np.arange(len(xyz), dtype=np.int64)
        for sampled, real in chunks_with_padding(all_indices, num_points, rng):
            local_xyz = xyz[sampled].astype(np.float32, copy=True)
            local_xyz -= local_xyz.mean(axis=0, keepdims=True)
            features = np.concatenate(
                [local_xyz, rgb[sampled].astype(np.float32) - 0.5],
                axis=1,
            )
            prepared.append((features, sampled, real))

    model.eval()
    with torch.no_grad():
        for start in range(0, len(prepared), batch_size):
            batch = prepared[start : start + batch_size]
            tensor = torch.from_numpy(
                np.stack([item[0] for item in batch], axis=0)
            ).to(device)
            probabilities = torch.softmax(model(tensor), dim=1)
            probabilities = probabilities.transpose(1, 2).cpu().numpy()
            for item_index, (_, sampled, real) in enumerate(batch):
                # Only the non-padding prefix contributes votes.
                real_count = len(real)
                point_indices = sampled[:real_count]
                score_sum[point_indices] += probabilities[item_index, :real_count]
                vote_count[point_indices] += 1

    uncovered = vote_count == 0
    if np.any(uncovered):
        # Nearest covered point is sufficient only as an emergency fallback.
        covered = np.flatnonzero(~uncovered)
        if len(covered) == 0:
            raise RuntimeError("No points received predictions")
        from scipy.spatial import cKDTree

        tree = cKDTree(xyz[covered])
        _, nearest = tree.query(xyz[uncovered], k=1)
        score_sum[uncovered] = score_sum[covered[nearest]]
        vote_count[uncovered] = 1

    scores = score_sum / vote_count[:, None]
    return scores.argmax(axis=1).astype(np.int64), vote_count


def save_confusion_figure(matrix: np.ndarray, path: Path) -> None:
    row_total = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        row_total,
        out=np.zeros_like(matrix, dtype=np.float64),
        where=row_total > 0,
    )
    fig, axis = plt.subplots(figsize=(6.2, 5.4), dpi=180)
    image = axis.imshow(normalized, vmin=0.0, vmax=1.0)
    axis.set_xticks(range(NUM_CLASSES), CLASS_NAMES, rotation=30, ha="right")
    axis.set_yticks(range(NUM_CLASSES), CLASS_NAMES)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("Ground-truth class")
    for row in range(NUM_CLASSES):
        for column in range(NUM_CLASSES):
            axis.text(
                column,
                row,
                f"{normalized[row, column] * 100:.1f}%",
                ha="center",
                va="center",
            )
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--scene-list", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-points", type=int, default=8192)
    parser.add_argument("--block-size", type=float, default=1.5)
    parser.add_argument("--stride", type=float, default=0.75)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help=(
            "Save one pointwise .npy prediction per scene. Disabled by default "
            "because a 15-run formal matrix can otherwise consume several GB."
        ),
    )
    args = parser.parse_args()

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else (
            "cpu" if args.device == "auto" else args.device
        )
    )
    if device.type == "cpu":
        torch.set_num_threads(max(1, args.cpu_threads))
    checkpoint = load_checkpoint(args.checkpoint, device)
    smoke_model = bool(checkpoint.get("config", {}).get("smoke_model", False))
    model = PointNet2SemSeg(smoke_model=smoke_model).to(device)
    model.load_state_dict(checkpoint["model_state"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scene_ids = read_scene_list(args.scene_list)
    aggregate = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    rows = []

    for position, scene_id in enumerate(scene_ids, start=1):
        print(f"[{position}/{len(scene_ids)}] {scene_id}")
        cache_path = args.cache_root / f"{scene_id}.npz"
        with np.load(cache_path, allow_pickle=False) as payload:
            xyz = payload["xyz"].astype(np.float32)
            rgb = payload["rgb"].astype(np.float32)
            ground_truth = payload["gt_labels"].astype(np.int64)

        started = time.perf_counter()
        prediction, votes = infer_scene(
            model,
            xyz,
            rgb,
            device,
            args.num_points,
            args.block_size,
            args.stride,
            args.batch_size,
            args.seed + position,
        )
        elapsed = time.perf_counter() - started
        matrix = confusion_matrix(ground_truth, prediction)
        aggregate += matrix
        current = metrics(matrix)
        row = {
            "scene_id": scene_id,
            "point_count": len(xyz),
            "miou_percent": 100.0 * float(current["miou"]),
            "overall_accuracy_percent": 100.0 * float(current["overall_accuracy"]),
            "seconds": elapsed,
            "mean_votes": float(votes.mean()),
        }
        for index, class_name in enumerate(CLASS_NAMES):
            row[f"iou_{class_name}_percent"] = 100.0 * float(current["iou"][index])
        rows.append(row)
        if args.save_predictions:
            np.save(args.output_dir / f"{scene_id}_prediction.npy", prediction)
        print(
            f"  mIoU={row['miou_percent']:.2f}% | "
            f"OA={row['overall_accuracy_percent']:.2f}% | {elapsed:.1f}s"
        )

    aggregate_metrics = metrics(aggregate)
    with (args.output_dir / "per_scene_results.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    np.savetxt(
        args.output_dir / "aggregate_confusion_matrix.csv",
        aggregate,
        delimiter=",",
        fmt="%d",
    )
    save_confusion_figure(
        aggregate,
        args.output_dir / "aggregate_confusion_matrix.png",
    )

    summary = {
        "mode": checkpoint.get("mode"),
        "seed": checkpoint.get("config", {}).get("seed"),
        "validation_target_mode": checkpoint.get("val_mode"),
        "scene_count": len(scene_ids),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "pointwise_predictions_saved": bool(args.save_predictions),
        "miou_percent": 100.0 * float(aggregate_metrics["miou"]),
        "overall_accuracy_percent": 100.0 * float(aggregate_metrics["overall_accuracy"]),
        "mean_class_accuracy_percent": 100.0 * float(aggregate_metrics["mean_class_accuracy"]),
        "per_class_iou_percent": {
            CLASS_NAMES[index]: 100.0 * float(aggregate_metrics["iou"][index])
            for index in range(NUM_CLASSES)
        },
    }
    (args.output_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
