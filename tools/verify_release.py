"""Check source, settings and scan IDs using only the Python standard library."""
from pathlib import Path
import ast
import hashlib
import itertools
import json
import re

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data/scannet/splits"
TR = ROOT / "data/scannetpp/splits"
SEEDS = (2026, 2027, 2028)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def load(path):
    return path.read_text(encoding="utf-8-sig")


def obj(path):
    return json.loads(load(path))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_ids(path, n, pattern=r"scene\d{4}_\d{2}"):
    ids = load(path).splitlines()
    require(len(ids) == len(set(ids)) == n, f"{path}: count or uniqueness")
    require(all(re.fullmatch(pattern, s) for s in ids), f"{path}: malformed ID")
    return ids


def check_inputs():
    specs = {"dev": ("dev3", 3), "training": ("train_pilot200", 200),
             "internal": ("train_internal_val122", 122), "test": ("final_holdout30", 30),
             "extension": ("development15", 15)}
    ids = {k: read_ids(SPLITS / f"scannetv2_{name}.txt", n) for k, (name, n) in specs.items()}
    for a, b in itertools.combinations(ids, 2):
        scans = set(ids[a]) & set(ids[b])
        expected = {("dev", "training"): {"scene0001_00"},
                    ("dev", "extension"): set(ids["dev"]),
                    ("training", "extension"): {"scene0001_00"}}.get((a, b), set())
        rooms = lambda names: {s.split("_")[0] for s in names}
        require(scans == expected and rooms(ids[a]) & rooms(ids[b]) == rooms(expected),
                f"Unexpected overlap: {a}/{b}")
    require(len({s.split("_")[0] for s in ids["internal"]}) == 56, "Room count")
    protocol = obj(ROOT / "configs/final_holdout_protocol_v1.json")
    for entry in [*protocol["splits"].values(), protocol["frozen_b2_parameters"],
                  protocol["downstream_evaluator"]]:
        require(digest(ROOT / entry["path"]) == entry["sha256"], f"Hash mismatch: {entry['path']}")
    frozen = ROOT / protocol["frozen_b2_parameters"]["path"]
    original = ROOT / "provenance/frozen/pseudo_label_v2.py.txt"
    cfg = obj(ROOT / "configs/route_a_evidence_v1.json")["inputs"]
    for fname, key in ((original, "frozen_geospl_source_sha256"),
                       (ROOT / cfg["frg_source"], "frg_source_sha256"),
                       (frozen, "frozen_parameter_sha256"),
                       (ROOT / cfg["evidence_scene_list"], "evidence_scene_list_sha256")):
        require(digest(fname) == cfg[key], f"Protocol mismatch: {fname}")
    syntax = lambda p: ast.dump(ast.parse(p.read_bytes()))
    require(syntax(original) == syntax(ROOT / cfg["frozen_geospl_source"]), "Generator logic changed")
    require(obj(frozen)["development_scenes"] == ids["dev"], "Development IDs changed")
    manifest = obj(ROOT / "scannetpp/manifest.json")
    official = read_ids(TR / "nvs_sem_val.txt", 50, r"[0-9a-f]{10}")
    transfer = read_ids(TR / "transfer30.txt", 30, r"[0-9a-f]{10}")
    require(transfer == manifest["scene_ids"] and set(transfer) <= set(official), "Transfer IDs")
    require(manifest["parameter_sha256"] == digest(frozen) and
            manifest["parameters"] == obj(frozen)["best_parameters"], "Transfer parameters")
    selected = obj(ROOT / "revision_round2/configs/p0_dev_selection.json")["selected_candidate"]
    variants = obj(ROOT / "revision_round2/configs/p0_candidate_lock.json")["candidates"]
    require(selected == manifest["region_config"]["id"], "Region variant")
    chosen = next(x for x in variants if x["id"] == selected)
    require(all(chosen[k] == v for k, v in manifest["region_config"].items()), "Region thresholds")
    for seed in SEEDS:
        configs = []
        for mode in ("T0", "T1", "T4"):
            c = obj(ROOT / f"downstream_configs/{mode}_seed{seed}/training_config.json")
            require(c["mode"] == mode and c["seed"] == seed and c["val_mode"] == "T4",
                    f"Run identity: {mode}/{seed}")
            require(c["train_list"] == protocol["splits"]["train"]["path"] and
                    c["val_list"] == protocol["splits"]["validation"]["path"], "Training lists")
            configs.append({k: v for k, v in c.items() if k not in ("mode", "class_weights", "output_dir")})
        require(configs[0] == configs[1] == configs[2], f"Training protocol: seed {seed}")
    print("Splits: Dev3, Pilot200, Internal122 (56 rooms), Holdout30, Dev15; no test overlap.")
    print("Documented overlap: Dev3 and Pilot200 share scene0001_00; Dev3 is a subset of Dev15.")
    print("Transfer: 30 unique IDs from 50; this verifies the manifest, not completion.")
    return ids, protocol


if __name__ == "__main__":
    _, protocol = check_inputs()
    runs = {(r["mode"],r["seed"]): r["path"] for r in protocol["checkpoints"]}
    expected = {(mode,seed): f"runs/paired/{mode}_seed{seed}/best_model.pth"
                for mode in ("T0","T1") for seed in SEEDS}
    require(runs == expected and len(protocol["checkpoints"]) == len(expected),
            "Incorrect T0/T1 checkpoint plan")
    print("PASS: source equivalence, splits and configurations. No training or evaluation performed.")
