# Reproducing the primary experiments

Run from the repository root on Linux. Add `--dry-run` to any `reproduce.py` command to print the underlying commands without executing them. Use a clean data/cache directory: cache preparation skips existing files and training supports resumption. Do not reuse caches or checkpoints from another experiment.

## Inputs and split roles

Request [ScanNet v2](https://github.com/ScanNet/ScanNet) through its official access process. Preserve filenames and mesh vertex order. Configure these two directories, or symlink both to the same complete `scans` directory. No downloader or private credentials are needed in this repository.

| Directory | Contents |
| --- | --- |
| `data/scannet_train/scans/<id>/` | Pilot200 and Internal122 |
| `data/scannet/scans/<id>/` | Dev3, Holdout30 and, if running the extensions, Dev15 |

Each scan directory needs `<id>.txt` (axisAlignment), `<id>_vh_clean_2.ply` (binary little-endian mesh with XYZ and RGB), `<id>_vh_clean_2.0.010000.segs.json` (vertex segment IDs), and `<id>_vh_clean_2.labels.ply` (NYU40 for scoring, tuning or the shared experiment cache). No instance aggregation file is required. To predict without any annotation files, use `tools/predict_scene.py` as in the README. It only uses XYZ from the mesh and writes `labels` and `confidence` in input order.

All lists are UTF-8, one ID per line, under `data/scannet/splits/`. Keep their original order; the evaluator uses the scene position as part of the sampling seed.

| File | Role |
| --- | --- |
| `scannetv2_dev3.txt` | Three annotated development scans for the original parameter search |
| `scannetv2_train_pilot200.txt` | Training scans shared by T0, T1 and the separate T4 reference |
| `scannetv2_train_internal_val122.txt` | Internal comparisons, ablations and supervised checkpoint selection; 122 scans from 56 room prefixes |
| `scannetv2_final_holdout30.txt` | Primary test: 30 scans, 30 room prefixes, from the official validation list |
| `scannetv2_development15.txt` | Extended development split for later region and alignment experiments |

Pilot200, Internal122 and Holdout30 are mutually disjoint by scan ID and room prefix. Dev3 and Pilot200 share `scene0001_00`. Dev15 includes Dev3 and also shares that scan with Pilot200. Neither development set intersects Holdout30. A room prefix is the part before the underscore. The unit of the recorded comparisons is a scan, not a grouped room. The exact lists are the reproducible specification; training seeds do not define the test draw.

## Geometry and internal comparisons

```bash
python reproduce.py verify
python reproduce.py smoke
python reproduce.py tune
python reproduce.py internal
```

- `tune` is optional. It searches 144 combinations for floor/ceiling followed by 64 for walls on Dev3 only. It writes to `runs/dev3`. Compare its `best_parameters` to `configs/best_v2_parameters.json`; downstream commands always read the fixed settings. The neighbor count (16) and bin width (0.02 m) are fixed in this search.
- `internal` runs the input audit, direct comparisons and ablations, Linux CPU benchmark, then reporting. Outputs: `experiments/route_a_evidence_v1/`. The per-scene contributions and confidence intervals refer to Internal122. The later joint-component script uses its `scene_results/`.

## PointNet++ and final evaluation

```bash
python reproduce.py cache-train
python reproduce.py train
```

The train and validation caches go to `data/scannet_train/cache_trainval1201/`. The directory name is historical; only the explicitly listed 200 and 122 scans are required. A shared cache holds XYZ, RGB, geometry targets, optional confidence and ground truth. Ground truth does not enter the B2 label calculation. The cache also computes an auxiliary B4 field and verifies exact hard-label agreement. T0 and T1 do not use that confidence field.

T0 uses FRG labels; T1 uses GeoSPL labels. Each pair shares training seed (2026, 2027 or 2028), splits, PointNet++ SSG architecture, XYZ+RGB inputs and optimizer settings. The same inverse-log weighting rule is applied to the label frequencies of each run, so the numeric class weights can differ. See `downstream_configs/<mode>_seed<seed>/training_config.json`. Both networks use mapped manual labels for validation. Each of the six runs uses 100 epochs, a batch size of 4, 8,192 points per 1.5 m block, eight training or four validation blocks per scan, AdamW (0.001, weight decay 0.0001) and cosine scheduling. GPU arithmetic and sampling can vary with the environment.

Inspect `runs/paired/T0_T1_multiseed_gate.json` and the validation histories before testing. The release supplies a [protocol template](../configs/final_holdout_protocol_v1.json), not the original decision or checkpoint hashes. Checkpoints are selected on Internal122, never Holdout30.

To follow the original validation rule, run `python reproduce.py freeze` **before** testing. This requires 100 epochs for each run, matching settings and a positive validation difference for each seed. It records digests of the validation record and the six selected local checkpoints in `runs/local_protocol.json`. An existing lock cannot be overwritten. If validation differs, document that outcome; do not discard seeds or tune on the test set. The standalone direct comparison does not require a lock.

```bash
python reproduce.py cache-test
python reproduce.py direct
python reproduce.py evaluate
```

`cache-test` writes `data/scannet/cache_holdout30/`. For a direct-only replication these cache and direct steps do not require PointNet++ training. `direct` checks the list digest and writes `runs/direct/`. `evaluate` uses `runs/paired/<mode>_seed<seed>/best_model.pth` for sliding-block voting (1.5 m blocks, 0.75 m stride, batch size 4, 8,192 points, base seed 91024) and saves each result under `evaluation/`. It prints within-seed differences and their mean and sample standard deviation. The seed field in `evaluation_summary.json` is the **training** seed read from the checkpoint.

## Reporting a local replication

With a local lock and both direct and downstream outputs, run `python reproduce.py report` to check file identities and generate the paired report under `runs/`. The lock is also checked by `evaluate` when present. Report mean and sample standard deviation of the within-seed differences, in percentage points (pp). For aggregate IoU, pool confusion counts over all valid points first. The separate scene-level analysis gives each scan equal weight.

The verifier reads the split lists, configuration files, and original and commented generator source. It does not test accuracy. Training histories, metrics, model files and predictions are generated locally. The per-run settings in `downstream_configs/` describe the training setup; `reproduce.py` redirects new outputs to `runs/`. Class weights in those settings are loss coefficients, not trained network weights.
