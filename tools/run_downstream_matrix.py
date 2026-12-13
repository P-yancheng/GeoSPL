r"""Run the controlled T0--T4 matrix with safe resume and GT validation.

The script runs one training job at a time, resumes interrupted jobs from
``last_model.pth``, evaluates ``best_model.pth`` on full scenes, and refreshes
the aggregate CSV/JSON/Markdown tables after each completed run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOOLS_ROOT = PROJECT_ROOT / "tools"


def run(command: list[str], dry_run: bool = False) -> None:
    print("\n$ " + shlex.join(command), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def training_complete(run_dir: Path, epochs: int) -> bool:
    summary_path = run_dir / "training_summary.json"
    best_path = run_dir / "best_model.pth"
    if not summary_path.is_file() or not best_path.is_file():
        return False
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    val_mode = payload.get("validation_target_mode")
    if val_mode != "T4":
        raise RuntimeError(
            f"{run_dir} uses validation_target_mode={val_mode!r}. Choose a new "
            "output root; legacy pseudo-label validation cannot be mixed in."
        )
    return int(payload.get("epoch_count", 0)) >= epochs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--train-list", type=Path, required=True)
    parser.add_argument("--val-list", type=Path, required=True)
    parser.add_argument("--eval-cache-root", type=Path)
    parser.add_argument("--eval-list", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--modes", nargs="+", choices=["T0", "T1", "T2", "T3", "T4"],
        default=["T0", "T1", "T2", "T3", "T4"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-points", type=int, default=8192)
    parser.add_argument("--train-blocks-per-scene", type=int, default=8)
    parser.add_argument("--val-blocks-per-scene", type=int, default=4)
    parser.add_argument("--block-size", type=float, default=1.5)
    parser.add_argument("--keep-ratio", type=float, default=0.80)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--smoke-model", action="store_true")
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow a CPU run. Required to prevent accidental formal CPU jobs.",
    )
    parser.add_argument("--skip-preflight", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--force-evaluation", action="store_true")
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--eval-stride", type=float, default=0.75)
    parser.add_argument("--eval-batch-size", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.skip_evaluation and args.eval_list is None:
        parser.error("--eval-list is required unless --skip-evaluation is used")
    eval_root = args.eval_cache_root or args.cache_root
    args.output_root.mkdir(parents=True, exist_ok=True)

    resolved_device = (
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    if str(resolved_device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but PyTorch cannot see a CUDA GPU. Run "
            "python -c \"import torch; print(torch.cuda.is_available())\"."
        )
    if str(resolved_device).startswith("cpu") and not args.allow_cpu:
        raise RuntimeError(
            "CPU execution is blocked to prevent an accidental long formal run. "
            "For the reduced local smoke test, add --smoke-model --allow-cpu."
        )

    config = vars(args).copy()
    for key, value in list(config.items()):
        if isinstance(value, Path):
            config[key] = str(value.resolve())
    config.update(
        {
            "resolved_device": str(resolved_device),
            "validation_target_mode": "T4",
            "project_root": str(PROJECT_ROOT),
        }
    )
    (args.output_root / "matrix_run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if not args.skip_preflight:
        preflight = [
            sys.executable,
            str(TOOLS_ROOT / "preflight_downstream.py"),
            "--cache-root", str(args.cache_root),
            "--train-list", str(args.train_list),
            "--val-list", str(args.val_list),
            "--output-json", str(args.output_root / "preflight_report.json"),
        ]
        if args.eval_list is not None:
            preflight.extend(
                [
                    "--eval-cache-root", str(eval_root),
                    "--eval-list", str(args.eval_list),
                ]
            )
        run(preflight, args.dry_run)

    eval_batch_size = args.eval_batch_size or args.batch_size
    for mode in args.modes:
        for seed in args.seeds:
            run_dir = args.output_root / f"{mode}_seed{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            complete = training_complete(run_dir, args.epochs)
            if complete:
                print(f"[SKIP TRAIN] {run_dir.name} is already complete")
            else:
                command = [
                    sys.executable,
                    str(TOOLS_ROOT / "train_downstream.py"),
                    "--cache-root", str(args.cache_root),
                    "--train-list", str(args.train_list),
                    "--val-list", str(args.val_list),
                    "--mode", mode,
                    "--val-mode", "T4",
                    "--output-dir", str(run_dir),
                    "--epochs", str(args.epochs),
                    "--batch-size", str(args.batch_size),
                    "--num-points", str(args.num_points),
                    "--train-blocks-per-scene", str(args.train_blocks_per_scene),
                    "--val-blocks-per-scene", str(args.val_blocks_per_scene),
                    "--block-size", str(args.block_size),
                    "--keep-ratio", str(args.keep_ratio),
                    "--learning-rate", str(args.learning_rate),
                    "--weight-decay", str(args.weight_decay),
                    "--num-workers", str(args.num_workers),
                    "--seed", str(seed),
                    "--device", str(args.device),
                    "--cpu-threads", str(args.cpu_threads),
                ]
                if args.smoke_model:
                    command.append("--smoke-model")
                last_checkpoint = run_dir / "last_model.pth"
                if last_checkpoint.is_file():
                    command.extend(["--resume", str(last_checkpoint)])
                run(command, args.dry_run)

            if args.skip_evaluation:
                continue
            evaluation_dir = run_dir / "evaluation"
            evaluation_summary = evaluation_dir / "evaluation_summary.json"
            if evaluation_summary.is_file() and not args.force_evaluation:
                print(f"[SKIP EVAL] {run_dir.name} evaluation is already complete")
            else:
                checkpoint = run_dir / "best_model.pth"
                if not args.dry_run and not checkpoint.is_file():
                    raise FileNotFoundError(f"Best checkpoint not found: {checkpoint}")
                command = [
                    sys.executable,
                    str(TOOLS_ROOT / "evaluate_downstream.py"),
                    "--cache-root", str(eval_root),
                    "--scene-list", str(args.eval_list),
                    "--checkpoint", str(checkpoint),
                    "--output-dir", str(evaluation_dir),
                    "--num-points", str(args.num_points),
                    "--block-size", str(args.block_size),
                    "--stride", str(args.eval_stride),
                    "--batch-size", str(eval_batch_size),
                    "--device", str(args.device),
                    "--seed", str(seed),
                    "--cpu-threads", str(args.cpu_threads),
                ]
                if args.save_predictions:
                    command.append("--save-predictions")
                run(command, args.dry_run)

            run(
                [
                    sys.executable,
                    str(TOOLS_ROOT / "summarize_downstream_matrix.py"),
                    "--output-root", str(args.output_root),
                ],
                args.dry_run,
            )

    if args.skip_evaluation:
        run(
            [
                sys.executable,
                str(TOOLS_ROOT / "summarize_downstream_matrix.py"),
                "--output-root", str(args.output_root),
            ],
            args.dry_run,
        )
        print("Training matrix complete; full-scene evaluation was skipped.")
    else:
        print(f"Matrix complete: {args.output_root.resolve()}")


if __name__ == "__main__":
    main()
