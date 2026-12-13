#!/usr/bin/env python3
"""Read-only preflight for the GeoSPL route-A CPU evidence run."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import json
import os
from pathlib import Path
import platform
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from route_a.common import read_json, read_scene_ids, sha256_file, write_json


REQUIRED_SCENE_PATTERNS = (
    "{scene}.txt",
    "{scene}_vh_clean_2.ply",
    "{scene}_vh_clean_2.labels.ply",
    "{scene}_vh_clean_2.0.010000.segs.json",
)


def resolve(root: Path, value: object) -> Path:
    return (root / str(value)).resolve()


def module_version(name: str) -> dict[str, object]:
    try:
        module = importlib.import_module(name)
        return {
            "available": True,
            "version": str(getattr(module, "__version__", "unknown")),
            "path": str(getattr(module, "__file__", "built-in")),
        }
    except Exception as exc:  # pragma: no cover - environment dependent
        return {
            "available": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def scene_set(path: Path) -> set[str]:
    return set(read_scene_ids(path)) if path.is_file() else set()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/route_a_evidence_v1.json"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("experiments/route_a_evidence_v1/preflight.json"),
    )
    parser.add_argument(
        "--max-missing-scenes",
        type=int,
        default=0,
        help="Diagnostic escape hatch only; the manuscript run must use zero.",
    )
    args = parser.parse_args()

    root = args.project_root.resolve()
    config_path = args.config if args.config.is_absolute() else root / args.config
    output_path = (
        args.output_json if args.output_json.is_absolute() else root / args.output_json
    )
    config = read_json(config_path)
    inputs = config["inputs"]

    checks: list[dict[str, object]] = []
    errors: list[str] = []

    def record(name: str, passed: bool, detail: object) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})
        if not passed:
            errors.append(f"{name}: {detail}")

    record("project_root_exists", root.is_dir(), str(root))
    record("protocol_exists", config_path.is_file(), str(config_path))

    source_specs = (
        (
            "frozen_geospl_source",
            "frozen_geospl_source_sha256",
            "frozen GeoSPL source",
        ),
        ("frg_source", "frg_source_sha256", "FRG source"),
        (
            "frozen_parameter_file",
            "frozen_parameter_sha256",
            "frozen parameter file",
        ),
        (
            "evidence_scene_list",
            "evidence_scene_list_sha256",
            "route-A evidence scene list",
        ),
    )
    for path_key, hash_key, label in source_specs:
        path = resolve(root, inputs[path_key])
        if not path.is_file():
            record(f"{path_key}_exists", False, f"Missing {label}: {path}")
            continue
        # Preserve the historical hash contract: compare the archived bytes with
        # the original hash and the annotated runtime source with its syntax tree.
        # A changed threshold, operator or fallback fails this second check.
        if path_key == "frozen_geospl_source":
            import ast
            original = root / "provenance/frozen/pseudo_label_v2.py.txt"
            same = ast.dump(ast.parse(original.read_bytes())) == ast.dump(ast.parse(path.read_bytes()))
            record("annotated_generator_matches_original", same, str(path))
            path = original
        actual = sha256_file(path)
        expected = str(inputs[hash_key])
        record(
            f"{path_key}_sha256",
            actual == expected,
            {"path": str(path), "expected": expected, "actual": actual},
        )

    evidence_list = resolve(root, inputs["evidence_scene_list"])
    evidence_ids = read_scene_ids(evidence_list) if evidence_list.is_file() else []
    expected_count = int(inputs["evidence_scene_count"])
    record(
        "evidence_scene_count",
        len(evidence_ids) == expected_count,
        {"expected": expected_count, "actual": len(evidence_ids)},
    )
    record(
        "evidence_list_is_not_holdout",
        "final_holdout" not in str(evidence_list).lower(),
        str(evidence_list),
    )

    evidence_set = set(evidence_ids)
    for key, label in (
        ("development_scene_list", "development"),
        ("training_scene_list", "training"),
        ("previous_terminal_holdout_list", "terminal holdout"),
    ):
        path = resolve(root, inputs[key])
        other = scene_set(path)
        overlap = sorted(evidence_set.intersection(other))
        record(
            f"evidence_disjoint_from_{label.replace(' ', '_')}",
            len(overlap) == 0,
            {"path": str(path), "overlap_count": len(overlap), "overlap": overlap},
        )

    scans_root = resolve(root, inputs["scans_root"])
    missing_scenes: dict[str, list[str]] = {}
    for scene_id in evidence_ids:
        scene_dir = scans_root / scene_id
        missing = [
            pattern.format(scene=scene_id)
            for pattern in REQUIRED_SCENE_PATTERNS
            if not (scene_dir / pattern.format(scene=scene_id)).is_file()
        ]
        if missing:
            missing_scenes[scene_id] = missing
    record(
        "raw_evidence_scenes_complete",
        len(missing_scenes) <= max(0, args.max_missing_scenes),
        {
            "scans_root": str(scans_root),
            "missing_scene_count": len(missing_scenes),
            "missing": missing_scenes,
        },
    )

    dependencies = {
        name: module_version(name)
        for name in ("numpy", "scipy", "matplotlib")
    }
    for name, payload in dependencies.items():
        record(f"dependency_{name}", bool(payload["available"]), payload)

    downstream_protocol_path = root / "configs/downstream_protocol_v1.json"
    downstream_audit: dict[str, object] = {
        "protocol_path": str(downstream_protocol_path),
        "available": downstream_protocol_path.is_file(),
    }
    if downstream_protocol_path.is_file():
        downstream = json.loads(downstream_protocol_path.read_text(encoding="utf-8"))
        checkpoint = downstream.get("checkpoint_selection", {})
        downstream_audit.update(
            {
                "checkpoint_target": checkpoint.get("target"),
                "checkpoint_metric": checkpoint.get("metric"),
                "uses_ground_truth_for_checkpoint_selection": (
                    "ground truth" in str(checkpoint.get("target", "")).lower()
                    or "T4" in str(checkpoint.get("target", ""))
                ),
            }
        )

    try:
        import torch

        torch_audit = {
            "available": True,
            "version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
        }
    except Exception as exc:  # pragma: no cover - optional dependency
        torch_audit = {
            "available": False,
            "error": f"{type(exc).__name__}: {exc}",
            "cuda_available": False,
        }

    payload = {
        "status": "PASS" if not errors else "FAIL",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "project_root": str(root),
        "protocol": str(config_path),
        "protocol_sha256": sha256_file(config_path),
        "checks": checks,
        "environment": {
            "python": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "logical_cpu_count": os.cpu_count(),
            "dependencies": dependencies,
            "torch": torch_audit,
        },
        "supervision_audit": downstream_audit,
        "errors": errors,
    }
    write_json(output_path, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(
            "Route-A preflight failed. No experiment was started. See: "
            f"{output_path}"
        )
    print(f"ROUTE-A PREFLIGHT: PASS -> {output_path}")


if __name__ == "__main__":
    main()
