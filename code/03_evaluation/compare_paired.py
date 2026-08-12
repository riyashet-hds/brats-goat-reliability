"""Paired comparison: deep ensemble vs single fold-0 model on the SAME 271 validation cases.

Both per_case.csv files hold per-case metrics on fold-0's held-out set, so we pair by case and run a paired
test (Wilcoxon signed-rank, robust to the non-normal metric distributions) per region and metric. This is
the rigorous "is the ensemble significantly better than the single model" statement, far stronger than
comparing two means, because it controls for case difficulty (the same patients on both sides).

  python compare_paired.py
     --single   .../eval/fold_0/per_case.csv        (the single fold-0 model)
     --ensemble .../eval/ensemble_fold0/per_case.csv (the 3-member ensemble)
"""

from __future__ import annotations

import argparse
import csv

import numpy as np
from scipy.stats import wilcoxon
import os

RXS = os.environ.get("GOAT_ROOT", "/path/to/goat-project")
REGIONS = ("WT", "TC", "ET")
# (label, single column, ensemble column, higher_is_better)
METRICS = [
    ("dice", "dice", "dice", True),
    ("hd95", "hd95", "hd95", False),
    ("nsd", "nsd", "nsd", True),
    ("ece", "ece", "ece", False),
    ("auroc", "auroc", "auroc_conf", True),   # ensemble confidence vs single confidence
    ("aurc", "aurc", "aurc", False),
]


def _load(path):
    with open(path) as fh:
        return {r["case"]: r for r in csv.DictReader(fh)}


def _val(row, col):
    v = row.get(col, "")
    return float(v) if v not in ("", "nan", "NaN") else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", default=f"{RXS}/eval/fold_0/per_case.csv")
    ap.add_argument("--ensemble", default=f"{RXS}/eval/ensemble_fold0/per_case.csv")
    args = ap.parse_args()

    S, E = _load(args.single), _load(args.ensemble)
    cases = sorted(set(S) & set(E))
    print(f"paired on {len(cases)} common cases\n")
    print(f"{'region':<6}{'metric':<7}{'single':>9}{'ensemble':>10}{'delta':>9}{'p(wilcox)':>12}  better")
    for r in REGIONS:
        for name, scol, ecol, higher in METRICS:
            s = np.array([_val(S[c], f"{r}_{scol}") for c in cases])
            e = np.array([_val(E[c], f"{r}_{ecol}") for c in cases])
            keep = ~(np.isnan(s) | np.isnan(e))
            s, e = s[keep], e[keep]
            if s.size < 5:
                continue
            d = e - s
            try:
                p = wilcoxon(e, s).pvalue if np.any(d != 0) else 1.0
            except ValueError:
                p = float("nan")
            better = ("ens" if (e.mean() > s.mean()) == higher else "single")
            star = "*" if (p == p and p < 0.05) else " "
            print(f"{r:<6}{name:<7}{s.mean():>9.4f}{e.mean():>10.4f}{d.mean():>+9.4f}{p:>11.2g}{star}  {better}")
    print("\n* = paired difference significant at p<0.05 (Wilcoxon signed-rank).")
    print("delta = ensemble - single (per-case mean). 'better' accounts for whether higher or lower is good.")


if __name__ == "__main__":
    main()
