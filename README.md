# GeoSPL

**Geometry-guided Supersegment Pseudo-Labeling for indoor point clouds**

GeoSPL assigns a label to each vertex by combining local surface orientation, scene height statistics, distance to the horizontal convex hull and segment-level geometry. The main ScanNet v2 experiment uses the dataset's geometric segments. No semantic network is fitted to **generate** labels. Parameter selection, supervised validation and the separate PointNet++ experiment have different roles.

## Quick start

From the repository root, using Python 3.10 or later:

```bash
python reproduce.py verify
python reproduce.py train --dry-run
```

The first command uses the Python standard library to compare the annotated generator with its original source, check scan IDs and overlaps, and validate fixed settings and per-seed configurations. It requires no datasets, checkpoints or GPU. The second command prints the training commands without executing them. Neither command computes segmentation scores.

This repository contains source code, configuration files, scene lists and instructions. Obtain the datasets separately. Raw scans, cached points, model checkpoints, training logs, figures and result tables are not included.

| Task | Where to start |
| --- | --- |
| Inspect geometry rules, thresholds and fallback cases | [Method notes](docs/METHOD.md), [generator](utils/pseudo_label_v2.py), [fixed parameters](configs/best_v2_parameters.json) |
| Check the implementation on small synthetic inputs | `python reproduce.py smoke` after installation |
| Label an unannotated mesh | `python tools/predict_scene.py data/scannet/scans/scene0000_00 --output runs/example.npz` |
| Prepare data, train PointNet++ and evaluate | [Experiment instructions](docs/EXPERIMENTS.md), [protocol](configs/final_holdout_protocol_v1.json) |
| Run additional controls or ScanNet++ transfer | [Additional experiments](docs/EXTENSIONS.md) |

## Code and configuration

| Manuscript term | Implementation and identifiers |
| --- | --- |
| FRG (fixed-ratio geometry) | [Baseline](utils/pseudo_label_baseline.py); B0 / B0_legacy; T0 for training |
| GeoSPL | [Generator](utils/pseudo_label_v2.py); B2 / B2_frozen; T1 for training |
| RANSAC-context and ablations | [Methods](route_a/methods.py), [settings](configs/route_a_evidence_v1.json) |
| PointNet++ | [Network](models/pointnet2_sem_seg.py), [training](tools/train_downstream.py), [evaluation](tools/evaluate_downstream.py), `downstream_configs/` |
| Manual labels | T4 for validation and as a separate supervised training comparison |
| Scan lists | `data/scannet/splits/` and `data/scannetpp/splits/` |

The main training, validation and test lists are separate by scan ID and room prefix. Dev3 and Pilot200 share `scene0001_00`. Dev15 includes Dev3. Neither development list intersects Holdout30. The ScanNet++ manifest specifies the intended subset only; a verified list does not establish that the experiment ran.

## Installation

The recorded primary environment used Linux, Python 3.12.3 and PyTorch 2.3.0 with CUDA 12.1 on an RTX 3090. The CPU versions are from the separate internal run. Use an isolated environment; these observations are not a complete transitive lock for all studies.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py smoke
```

For PointNet++ only, install the corresponding [PyTorch build](https://pytorch.org/get-started/previous-versions/) in the same environment:

```bash
python -m pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Use `python -m pip install -r requirements-extras.txt` for optional mesh, transfer and resource experiments. Preserve original line endings: the frozen protocol hashes bytes. `.gitattributes` disables automatic newline translation. The release inventory can be checked on Linux with `sha256sum -c SHA256SUMS`. Use a clean checkout for any new experiment.
