"""Run one protocol stage from the repository root; use --dry-run to inspect commands."""
from pathlib import Path
import argparse
import json
import shlex
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROTOCOL = json.loads((ROOT / "configs/final_holdout_protocol_v1.json").read_text())
SPLITS = PROTOCOL["splits"]
TRAIN_CACHE = "data/scannet_train/cache_trainval1201"
TEST_CACHE = SPLITS["holdout"]["cache_root"]
SEEDS = ("2026", "2027", "2028")


def commands(stage):
    if stage == "verify":
        yield ["tools/verify_release.py"]
    if stage == "smoke":
        yield ["-m", "unittest", "discover", "-s", "tests", "-v"]
        yield ["tools/self_test_route_a.py"]
    if stage == "freeze":
        yield ["tools/verify_final_holdout_freeze.py", "--seal"]
    if stage == "report":
        yield ["tools/verify_final_holdout_freeze.py"]
        yield ["tools/report_final_holdout.py"]
    if stage == "tune":
        yield ["tools/tune_v2_parameters.py", "--scans-root", "data/scannet/scans",
               "--output-dir", "runs/dev3", "--normal-k", "16"]
    if stage in ("cache-train", "cache-test"):
        for key in (("train", "validation") if stage == "cache-train" else ("holdout",)):
            source, target = (("data/scannet/scans", TEST_CACHE) if key == "holdout"
                              else ("data/scannet_train/scans", TRAIN_CACHE))
            yield ["tools/prepare_downstream_cache.py", "--scans-root", source,
                   "--scene-list", SPLITS[key]["path"], "--b2-params-json",
                   PROTOCOL["frozen_b2_parameters"]["path"], "--output-dir", target,
                   "--manifest-name", f"{key}_manifest.json"]
    if stage == "direct":
        yield ["tools/evaluate_final_holdout_direct.py", "--cache-root", TEST_CACHE,
               "--scene-list", SPLITS["holdout"]["path"], "--expected-list-sha256",
               SPLITS["holdout"]["sha256"], "--expected-scene-count", "30",
               "--output-dir", "runs/direct", "--bootstrap-iterations", "10000", "--seed", "91024"]
    if stage == "internal":
        yield ["tools/route_a_preflight.py"]
        yield ["tools/evaluate_route_a_evidence.py"]
        yield ["tools/benchmark_route_a_cost.py"]
        yield ["tools/report_route_a_evidence.py"]
    if stage in ("train", "t4"):
        # Supervision varies by mode. For a given seed, network, optimizer,
        # training split and validation target remain the same. Loss weights
        # are computed from each training target using the same formula.
        base = ["tools/run_downstream_matrix.py", "--cache-root", TRAIN_CACHE,
                "--train-list", SPLITS["train"]["path"], "--val-list", SPLITS["validation"]["path"],
                "--seeds", *SEEDS, "--device", "cuda", "--epochs", "100", "--batch-size", "4",
                "--num-points", "8192", "--train-blocks-per-scene", "8", "--val-blocks-per-scene", "4",
                "--block-size", "1.5", "--learning-rate", "0.001", "--weight-decay", "0.0001",
                "--num-workers", "4", "--cpu-threads", "4", "--keep-ratio", "0.8"]
        if stage == "train":
            yield base + ["--output-root", "runs/paired", "--modes", "T0", "T1", "--skip-evaluation"]
            yield ["tools/report_T0_T1_multiseed.py", "--output-root", "runs/paired", "--seeds", *SEEDS]
        else:
            # Historical extension: the matrix runner passes each training
            # seed to the evaluator. Keep these outputs separate from the main run.
            yield base + ["--output-root", "runs/supervised", "--modes", "T4",
                          "--eval-cache-root", TEST_CACHE, "--eval-list", SPLITS["holdout"]["path"]]
    if stage in ("evaluate", "t4-matched"):
        # Verify any existing checkpoint lock before evaluating fresh models.
        if stage == "evaluate" and (ROOT / "runs/local_protocol.json").is_file():
            yield ["tools/verify_final_holdout_freeze.py"]
        for mode in (("T0", "T1") if stage == "evaluate" else ("T4",)):
            for seed in SEEDS:
                name = f"{mode}_seed{seed}"
                run = "runs/paired" if stage == "evaluate" else "runs/supervised"
                target = f"{run}/{name}/evaluation" if stage == "evaluate" else f"runs/t4_matched/{name}/evaluation"
                yield ["tools/evaluate_downstream.py", "--cache-root", TEST_CACHE, "--scene-list",
                       SPLITS["holdout"]["path"], "--checkpoint", f"{run}/{name}/best_model.pth",
                       "--output-dir", target, "--num-points", "8192", "--block-size", "1.5",
                       "--stride", "0.75", "--batch-size", "4", "--device", "cuda", "--seed", "91024",
                       "--cpu-threads", "4"]
        if stage == "evaluate":
            yield ["tools/summarize_downstream_matrix.py", "--output-root", "runs/paired"]


def summary():
    differences = []
    for seed in SEEDS:
        scores = []
        for mode in ("T0", "T1"):
            path = ROOT / f"runs/paired/{mode}_seed{seed}/evaluation/evaluation_summary.json"
            row = json.loads(path.read_text(encoding="utf-8"))
            if (row["mode"], row["seed"], row["scene_count"]) != (mode, int(seed), 30):
                raise ValueError(f"Inconsistent evaluation: {path}")
            scores.append(row["miou_percent"])
        differences.append(scores[1] - scores[0])
        print(f"{seed}: FRG {scores[0]:.4f}%, GeoSPL {scores[1]:.4f}%, difference {differences[-1]:.4f} pp")
    print(f"Paired difference: {statistics.mean(differences):.4f} +/- {statistics.stdev(differences):.4f} pp")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["verify", "smoke", "tune", "cache-train", "cache-test",
                                         "train", "internal", "direct", "evaluate", "t4", "t4-matched",
                                         "freeze", "report"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for command in commands(args.stage):
        print(shlex.join([sys.executable, *command]), flush=True)
        if not args.dry_run:
            subprocess.run([sys.executable, *command], cwd=ROOT, check=True)
    if args.stage == "evaluate" and not args.dry_run:
        summary()
