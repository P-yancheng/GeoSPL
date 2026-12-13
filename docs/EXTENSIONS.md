# Revision and transfer experiments

These scripts use the same frozen GeoSPL parameters. Later diagnostics on Holdout30 reuse the original test scans. They do not constitute a second independent test. Commands below assume the project root and the data layout described in [the primary protocol](EXPERIMENTS.md). Use a clean checkout for separate runs. Do not mix partial and full results.

## Supervised PointNet++ reference

Prepare the two caches as in the primary protocol. `python reproduce.py t4` runs the supplied T4 matrix with preflight checks enabled and outputs in `runs/supervised/`. It uses mapped manual labels for training and validation. See `downstream_configs/T4_matrix_run_config.json` and the three `T4_seed*/training_config.json` files. A T4 validation field in a T0/T1 checkpoint does not imply a T4 training run.

The supplied matrix runner uses each training seed as its evaluation base seed. The original T0/T1 final evaluation used 91024 for all six models. If a comparison must use identical test sampling, run `python reproduce.py t4-matched` **after** T4. This evaluates the same three T4 checkpoints with base seed 91024 in `runs/t4_matched/` without replacing the matrix outputs. Label this as a new matched evaluation, not an archived measurement. The primary test result summaries store training seeds, not the inference base seed.

## Additional controls and sensitivity

After `cache-test`, prepare the raw Dev3 and Holdout30 scans. Install `requirements-extras.txt` for the optional experiments. The first command below generates RANSAC-context predictions used by the numerical comparison. The verifier checks the recomputed metrics; optional publication graphics are outside this repository.

```bash
python revision_cpu/scripts/exp01_ransac_holdout.py --root . --out revision_cpu
python revision_paper_comparison/scripts/compute_statistics.py --root . --out revision_paper_comparison
python revision_paper_comparison/scripts/verify_outputs.py --root . --out revision_paper_comparison
python revision_cpu/scripts/exp01_public_plane.py --root . --out revision_cpu --phase dev
python revision_cpu/scripts/exp01_public_plane.py --root . --out revision_cpu --phase holdout
python revision_cpu/scripts/exp02_03.py --root . --out runs/sensitivity_dev --dev-only
python revision_cpu/scripts/exp02_03.py --root . --out revision_cpu
python revision_cpu/scripts/exp05_perturb.py --root . --out revision_cpu
```

The sensitivity experiment changes each of **nine** settings individually by +/-20% (rounding the neighbor count). It is different from the original **seven**-threshold search. For the joint 2 x 2 component study, first complete `python reproduce.py internal` to supply the original per-scan ablations, then run:

```bash
python revision_followup/scripts/run_joint_component_ablation.py --root . --out revision_followup
```

## Alternative regions, rotation and noise

Use the Dev15 and Holdout30 scans. The selection record `revision_round2/configs/p0_dev_selection.json` fixes `MESH_rgb_45`. This alternative constructs regions with geometric and RGB constraints, unlike the main path that reads the provided segment indices. Official/autonomous here refers to alignment. Candidate selection uses Dev15, with quality and runtime constraints in `p0_candidate_lock.json`. To repeat the optional selection step use `--phase dev --alignment official --candidate all` for both `p0_infer.py` and `p0_evaluate.py`. The recomputed selection goes into `metrics/`, not the historical lock. Run selection in a separate checkout if comparing timings.

The following is a Bash loop for the fixed candidate. Predictions precede scoring. Keep the two phases distinct, and only use the locked candidate for the holdout.

```bash
set -e
for phase in dev holdout; do
  for alignment in official autonomous; do
    python revision_round2/scripts/p0_infer.py --root . --out revision_round2 --phase "$phase" --alignment "$alignment" --candidate MESH_rgb_45
    python revision_round2/scripts/p0_evaluate.py --root . --out revision_round2 --phase "$phase" --alignment "$alignment" --candidate MESH_rgb_45
  done
done
python revision_round2/scripts/verify_fast_frozen.py --root . --out revision_round2
python revision_followup/scripts/analyze_region_quality.py --root . --out revision_followup
for phase in dev holdout; do
  python revision_round2/scripts/p1_alignment_infer.py --root . --out revision_round2 --phase "$phase"
  python revision_round2/scripts/p1_alignment_evaluate.py --root . --out revision_round2 --phase "$phase"
  python revision_round2/scripts/p1_aggregation_stress.py --root . --out revision_round2 --phase "$phase"
done
python revision_round2/scripts/summarize_p1_stress.py --out revision_round2
```

`verify_fast_frozen.py` compares the grouped-median path with standard predictions before the alignment study. `test_align_any_v2_dev.py` is a development-only diagnostic. The separate locked Windows working-set experiment uses `python revision_round2/scripts/efficiency_round2.py --root . --out revision_round2` and `python revision_round2/scripts/summarize_efficiency.py --out revision_round2`. Its peak-memory definition differs from the Linux benchmark.

## ScanNet++ transfer

Obtain [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/) separately. Use the version with the matching semantic classes and aligned 0.05 m meshes. The root must contain `metadata/semantic_classes.txt` and `data/<id>/scans/mesh_aligned_0.05.ply` plus `mesh_aligned_0.05_semantic.ply`. Use `data/scannetpp/splits/nvs_sem_val.txt` for the 50-ID parent list and `transfer30.txt` for the ordered subset specified by `scannetpp/manifest.json`. These IDs are unrelated to the ScanNet v2 Holdout30.

```bash
python scannetpp/evaluate_scannetpp.py --data-root /path/to/scannetpp --check-only
python scannetpp/evaluate_scannetpp.py --data-root /path/to/scannetpp --output runs/transfer_smoke --limit 1
python scannetpp/evaluate_scannetpp.py --data-root /path/to/scannetpp --output runs/transfer
```

This release takes the actual manifest order rather than sorting the locally available meshes by file size. A missing input causes a failure; `--limit` is for smoke checks only. Every run requires a fresh directory. Aligned meshes receive no additional transform. Region parameters: 0.45 m tiles, normal cosine 0.75, plane offset 0.05 m and maximum RGB distance 0.25. Geometry thresholds are those fixed on ScanNet v2. The mapping is floor ID 1, wall 0, ceiling 2, other nonnegative labels to object and negative IDs ignored. Semantic vertices must correspond to input vertices.

Verify that `summary.json` has 30 completed scenes and that `per_scene.csv` and all `scenes/<id>.json` records match the manifest. Recompute pooled scores by summing their confusion matrices. The archived input manifest describes the planned inputs only; do not infer the actual completed count or any score from its existence.
