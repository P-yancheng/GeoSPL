#!/usr/bin/env python3
"""Verify every frozen input before opening the final holdout."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scene_ids(path: Path) -> list[str]:
    values = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not values:
        raise ValueError(f"No scene IDs in {path}")
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate scene IDs in {path}")
    return values


def resolve(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing frozen input: {path}")
    return path


def verify_hash(root: Path, item: dict[str, object], label: str) -> Path:
    path = resolve(root, str(item["path"]))
    actual = sha256_file(path)
    expected = str(item["sha256"])
    if actual != expected:
        raise RuntimeError(
            f"{label} SHA256 mismatch\n  expected: {expected}\n"
            f"  actual:   {actual}\n  path:     {path}"
        )
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("runs/local_protocol.json"),
    )
    parser.add_argument("--seal", action="store_true",
                        help="Bind a fresh replication to its six local checkpoints before testing.")
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    root = args.project_root.resolve()
    protocol_path = args.protocol
    if not protocol_path.is_absolute():
        protocol_path = root / protocol_path
    template = root / "configs/final_holdout_protocol_v1.json"
    if args.seal and protocol_path.exists():
        raise FileExistsError(f"Refusing to replace an existing protocol: {protocol_path}")
    protocol = json.loads((template if args.seal else protocol_path).read_text(encoding="utf-8"))
    if args.seal:
        # Only outputs of the new training run get new hashes. The split,
        # parameter and evaluator digests must still match the release.
        for entry in [protocol["development_gate"], *protocol["checkpoints"]]:
            entry["sha256"] = sha256_file(resolve(root, str(entry["path"])))

    verified: list[dict[str, object]] = []
    split_ids: dict[str, list[str]] = {}
    for name in ("train", "validation", "holdout"):
        item = protocol["splits"][name]
        path = verify_hash(root, item, f"{name} split")
        values = scene_ids(path)
        expected_count = int(item["scene_count"])
        if len(values) != expected_count:
            raise RuntimeError(
                f"{name} split count is {len(values)}, expected {expected_count}"
            )
        split_ids[name] = values
        verified.append(
            {"label": f"{name}_split", "path": str(path), "sha256": item["sha256"]}
        )

    def room(value: str) -> str:
        return value.rsplit("_", 1)[0]

    for left, right in (
        ("train", "validation"),
        ("train", "holdout"),
        ("validation", "holdout"),
    ):
        scene_overlap = set(split_ids[left]).intersection(split_ids[right])
        room_overlap = {room(x) for x in split_ids[left]}.intersection(
            room(x) for x in split_ids[right]
        )
        if scene_overlap or room_overlap:
            raise RuntimeError(
                f"Split leakage {left} vs {right}: scenes={sorted(scene_overlap)[:10]}, "
                f"rooms={sorted(room_overlap)[:10]}"
            )

    for label in ("development_gate", "frozen_b2_parameters", "downstream_evaluator"):
        item = protocol[label]
        path = verify_hash(root, item, label)
        verified.append({"label": label, "path": str(path), "sha256": item["sha256"]})

    gate_path = root / protocol["development_gate"]["path"]
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    required = protocol["development_gate"]["required_decision"]
    if gate.get("decision") != required:
        raise RuntimeError(
            f"Development gate is {gate.get('decision')!r}; required {required!r}"
        )
    if not gate.get("matched_protocol_pass") or not gate.get("all_seed_deltas_positive"):
        raise RuntimeError("Development gate did not pass all frozen safeguards")

    for item in protocol["checkpoints"]:
        label = f"{item['mode']}_seed{item['seed']}"
        path = verify_hash(root, item, label)
        summary_path = path.parent / "training_summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Missing training summary: {summary_path}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        expected = {
            "mode": item["mode"],
            "seed": int(item["seed"]),
            "validation_target_mode": "T4",
            "epoch_count": 100,
        }
        for key, value in expected.items():
            if summary.get(key) != value:
                raise RuntimeError(
                    f"{label} summary mismatch for {key}: "
                    f"{summary.get(key)!r} != {value!r}"
                )
        verified.append({"label": label, "path": str(path), "sha256": item["sha256"]})

    if args.seal:
        # Publish the lock only after all inputs and summaries pass.
        protocol_path.parent.mkdir(parents=True, exist_ok=True)
        with protocol_path.open("x", encoding="utf-8") as f:
            json.dump(protocol, f, indent=2)
    report = {
        "protocol_id": protocol["protocol_id"],
        "freeze_verification_pass": True,
        "development_gate_decision": gate["decision"],
        "split_scene_counts": {key: len(value) for key, value in split_ids.items()},
        "verified_files": verified,
    }
    output = json.dumps(report, ensure_ascii=False, indent=2)
    print(output)
    if args.output_json:
        output_path = args.output_json
        if not output_path.is_absolute():
            output_path = root / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output, encoding="utf-8")
        print(f"Report: {output_path}")
    print("FROZEN INPUT VERIFICATION: PASS")


if __name__ == "__main__":
    main()
