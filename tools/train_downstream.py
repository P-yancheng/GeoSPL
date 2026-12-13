r"""Train PointNet++ using one of the controlled T0--T4 supervision modes."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.scannet_pseudo_dataset import (
    ScanNetPseudoBlockDataset,
    estimate_class_weights,
)
from losses.confidence_weighted_loss import ConfidenceWeightedCrossEntropy
from models.pointnet2_sem_seg import PointNet2SemSeg, count_trainable_parameters

NUM_CLASSES = 4
CLASS_NAMES = ("floor", "wall", "ceiling", "object")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_checkpoint(path: Path, device: torch.device) -> dict[str, object]:
    """Load a full training checkpoint on old and new PyTorch releases."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def capture_rng_state() -> dict[str, object]:
    state: dict[str, object] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, object] | None) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def update_confusion(
    matrix: np.ndarray,
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> None:
    predictions = logits.argmax(dim=1).detach().cpu().numpy().reshape(-1)
    targets = labels.detach().cpu().numpy().reshape(-1)
    valid = (targets >= 0) & (targets < NUM_CLASSES)
    encoded = targets[valid] * NUM_CLASSES + predictions[valid]
    matrix += np.bincount(
        encoded,
        minlength=NUM_CLASSES * NUM_CLASSES,
    ).reshape(NUM_CLASSES, NUM_CLASSES)


def metrics_from_confusion(matrix: np.ndarray) -> dict[str, object]:
    matrix = matrix.astype(np.float64)
    true_positive = np.diag(matrix)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    union = support + predicted - true_positive
    iou = np.divide(
        true_positive,
        union,
        out=np.full(NUM_CLASSES, np.nan),
        where=union > 0,
    )
    accuracy = np.divide(
        true_positive,
        support,
        out=np.full(NUM_CLASSES, np.nan),
        where=support > 0,
    )
    total = matrix.sum()
    return {
        "miou": float(np.nanmean(iou)),
        "overall_accuracy": float(true_positive.sum() / total) if total else 0.0,
        "mean_class_accuracy": float(np.nanmean(accuracy)),
        "iou": iou,
    }


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
) -> tuple[float, dict[str, object]]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    batch_count = 0
    matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    for features, labels, point_weights, _ in loader:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        point_weights = point_weights.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(features)
            loss = criterion(logits, labels, point_weights)
            if training:
                loss.backward()
                optimizer.step()

        total_loss += float(loss.detach().cpu())
        batch_count += 1
        update_confusion(matrix, logits, labels)

    return total_loss / max(batch_count, 1), metrics_from_confusion(matrix)


def save_history(rows: list[dict[str, object]], output_dir: Path) -> None:
    with (output_dir / "training_history.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    epochs = [int(row["epoch"]) for row in rows]
    fig, axis = plt.subplots(figsize=(7.5, 5.0), dpi=180)
    axis.plot(epochs, [float(row["train_loss"]) for row in rows], label="train loss")
    axis.plot(epochs, [float(row["val_loss"]) for row in rows], label="validation loss")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.legend()
    axis.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "loss_curve.png", bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7.5, 5.0), dpi=180)
    axis.plot(epochs, [float(row["train_miou_percent"]) for row in rows], label="train mIoU")
    axis.plot(epochs, [float(row["val_miou_percent"]) for row in rows], label="validation mIoU")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("mIoU (%)")
    axis.legend()
    axis.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "miou_curve.png", bbox_inches="tight")
    plt.close(fig)


def load_history(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--train-list", type=Path, required=True)
    parser.add_argument("--val-list", type=Path, required=True)
    parser.add_argument("--mode", choices=["T0", "T1", "T2", "T3", "T4"], required=True)
    parser.add_argument(
        "--val-mode",
        choices=["T0", "T1", "T2", "T3", "T4"],
        default="T4",
        help=(
            "Validation target mode. T4 (ground truth) is the paper protocol "
            "and makes checkpoint selection comparable across T0--T4."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-points", type=int, default=8192)
    parser.add_argument("--train-blocks-per-scene", type=int, default=8)
    parser.add_argument("--val-blocks-per-scene", type=int, default=4)
    parser.add_argument("--block-size", type=float, default=1.5)
    parser.add_argument("--keep-ratio", type=float, default=0.80)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke-model", action="store_true")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument(
        "--resume",
        type=Path,
        help="Resume from last_model.pth after an interruption.",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(max(1, args.cpu_threads))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = ScanNetPseudoBlockDataset(
        args.cache_root,
        args.train_list,
        mode=args.mode,
        num_points=args.num_points,
        blocks_per_scene=args.train_blocks_per_scene,
        block_size=args.block_size,
        keep_ratio=args.keep_ratio,
        training=True,
        seed=args.seed,
    )
    val_dataset = ScanNetPseudoBlockDataset(
        args.cache_root,
        args.val_list,
        mode=args.val_mode,
        num_points=args.num_points,
        blocks_per_scene=args.val_blocks_per_scene,
        block_size=args.block_size,
        keep_ratio=args.keep_ratio,
        training=False,
        seed=args.seed + 100,
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        generator=generator,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    # Fit weights from the selected training labels only. No validation or test
    # points enter the frequency counts, optimizer or training supervision.
    class_weights = estimate_class_weights(
        args.cache_root,
        train_dataset.scene_ids,
        mode=args.mode,
        keep_ratio=args.keep_ratio,
    )
    model = PointNet2SemSeg(smoke_model=args.smoke_model).to(device)
    criterion = ConfidenceWeightedCrossEntropy(
        class_weights=torch.from_numpy(class_weights).to(device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(args.epochs, 1),
    )

    start_epoch = 1
    best_miou = -1.0
    elapsed_before = 0.0
    history: list[dict[str, object]] = []
    if args.resume is not None:
        if not args.resume.is_file():
            raise FileNotFoundError(f"Resume checkpoint does not exist: {args.resume}")
        checkpoint = load_checkpoint(args.resume, torch.device("cpu"))
        checkpoint_mode = str(checkpoint.get("mode", ""))
        if checkpoint_mode and checkpoint_mode != args.mode:
            raise ValueError(
                f"Checkpoint mode {checkpoint_mode} does not match --mode {args.mode}"
            )
        checkpoint_val_mode = checkpoint.get("val_mode")
        if checkpoint_val_mode != args.val_mode:
            raise ValueError(
                "Checkpoint validation protocol is incompatible: "
                f"checkpoint={checkpoint_val_mode!r}, requested={args.val_mode!r}. "
                "Do not mix legacy pseudo-label validation with GT validation."
            )
        checkpoint_config = checkpoint.get("config", {})
        if isinstance(checkpoint_config, dict):
            critical = (
                "epochs",
                "batch_size",
                "num_points",
                "train_blocks_per_scene",
                "val_blocks_per_scene",
                "block_size",
                "keep_ratio",
                "learning_rate",
                "weight_decay",
                "seed",
                "smoke_model",
            )
            current = vars(args)
            differences = {
                name: (checkpoint_config.get(name), current[name])
                for name in critical
                if name in checkpoint_config
                and checkpoint_config.get(name) != current[name]
            }
            if differences:
                raise ValueError(
                    "Resume arguments differ from the checkpoint: "
                    f"{differences}. Start a new output directory instead."
                )
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        previous_metrics = checkpoint.get("val_metrics", {})
        if isinstance(previous_metrics, dict):
            best_miou = float(previous_metrics.get("miou", -1.0))
        history = [
            row
            for row in load_history(args.output_dir / "training_history.csv")
            if int(row["epoch"]) < start_epoch
        ]
        if history:
            best_miou = max(
                best_miou,
                max(float(row["val_miou_percent"]) / 100.0 for row in history),
            )
        generator_state = checkpoint.get("data_loader_generator_state")
        if generator_state is not None:
            generator.set_state(generator_state)
        restore_rng_state(checkpoint.get("rng_state"))
        elapsed_before = float(checkpoint.get("elapsed_training_seconds", 0.0))
        print(
            f"Resuming {args.mode} at epoch {start_epoch} "
            f"from {args.resume.resolve()}"
        )

    config = vars(args).copy()
    for key, value in list(config.items()):
        if isinstance(value, Path):
            config[key] = str(value)
    config.update(
        {
            "resolved_device": str(device),
            "parameter_count": count_trainable_parameters(model),
            "class_weights": class_weights.tolist(),
        }
    )
    (args.output_dir / "training_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    started = time.perf_counter()
    for epoch in range(start_epoch, args.epochs + 1):
        train_dataset.set_epoch(epoch)
        train_loss, train_metrics = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        with torch.no_grad():
            val_loss, val_metrics = run_epoch(
                model, val_loader, criterion, device, optimizer=None
            )
        scheduler.step()

        row = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_loss": train_loss,
            "train_miou_percent": 100.0 * float(train_metrics["miou"]),
            "train_oa_percent": 100.0 * float(train_metrics["overall_accuracy"]),
            "val_loss": val_loss,
            "val_miou_percent": 100.0 * float(val_metrics["miou"]),
            "val_oa_percent": 100.0 * float(val_metrics["overall_accuracy"]),
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train loss={train_loss:.4f} mIoU={row['train_miou_percent']:.2f}% | "
            f"val loss={val_loss:.4f} mIoU={row['val_miou_percent']:.2f}%"
        )

        checkpoint = {
            "epoch": epoch,
            "mode": args.mode,
            "val_mode": args.val_mode,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "val_metrics": {
                "miou": float(val_metrics["miou"]),
                "overall_accuracy": float(val_metrics["overall_accuracy"]),
                "iou": np.asarray(val_metrics["iou"]).tolist(),
            },
            "config": config,
            "rng_state": capture_rng_state(),
            "data_loader_generator_state": generator.get_state(),
            "elapsed_training_seconds": (
                elapsed_before + time.perf_counter() - started
            ),
        }
        # Keep the last state for resume and the best validation state for evaluation.
        # A final-scene score must never be used to choose a training epoch.
        torch.save(checkpoint, args.output_dir / "last_model.pth")
        if float(val_metrics["miou"]) > best_miou:
            best_miou = float(val_metrics["miou"])
            torch.save(checkpoint, args.output_dir / "best_model.pth")

        save_history(history, args.output_dir)

    elapsed = elapsed_before + time.perf_counter() - started
    summary = {
        "mode": args.mode,
        "validation_target_mode": args.val_mode,
        "seed": args.seed,
        "best_validation_miou_percent": 100.0 * best_miou,
        "total_training_seconds": elapsed,
        "epoch_count": args.epochs,
        "parameter_count": count_trainable_parameters(model),
    }
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Training complete: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
