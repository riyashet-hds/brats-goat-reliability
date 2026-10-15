# Evaluation

Reliability and robustness evaluation for the trained models.

| Script | Purpose |
|---|---|
| `seg_metrics.py` | Dice, HD95 and NSD per region, including cases with an empty reference |
| `reliability_metrics.py` | ECE, error-detection AUROC and the risk-coverage curve (AURC) |
| `run_eval_fold0.py`, `eval_fold0.slurm`, `eval_folds.slurm` | Per-case metrics on each fold's held-out cases |
| `combine_folds.py` | Pools the five folds into the cross-validated results |
| `corruptions.py`, `make_corrupted.py`, `preview_corruptions.py` | Graded synthetic acquisition shift (noise, bias field, blur, gamma) |
| `stress_test.slurm`, `combine_stress.py` | Runs and summarises the shift study for the single model |
| `run_eval_ensemble.py`, `combine_stress_ens.py` | The same for the 3-seed deep ensemble |
| `compare_paired.py` | Wilcoxon signed-rank tests, ensemble vs single model, on the same cases |
| `aggregate.py`, `reliability_bins.py`, `qubrats_score.py` | Aggregation, reliability diagrams, QU-BraTS uncertainty score |
| `eval_plots.py`, `plot_reliability.py`, `plot_stress.py`, `plot_violin.py` | Figures |
| `make_supp_tables.py` | LaTeX tables for the supplementary material, from `results/*.json` |

Most metric modules include a self-test, for example `python code/03_evaluation/seg_metrics.py`.
Set `GOAT_ROOT` to your project root before running the drivers.
