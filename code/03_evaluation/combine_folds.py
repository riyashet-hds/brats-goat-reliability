"""Combine the 5 folds' per_case.csv into the cross-validated baseline (region metrics + reliability).

Each training case sits in exactly ONE fold's validation set, so pooling the five per_case.csv files gives
one held-out prediction per case, from a model that did not train on it, over all ~1351 cases. That is the
proper cross-validated baseline (stronger and less noisy than fold 0 alone).

Reliability (ECE/AUROC/AURC) is per case in the CSV; here we average across cases (AUROC skips NaN cases,
i.e. cases with no error to detect). This matches the per-case aggregation used per fold.

  python combine_folds.py                 # reads eval/fold_0..4/per_case.csv, writes eval/cv_summary.json
  python combine_folds.py /path/to/eval   # override the eval root
"""

from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

RXS = os.environ.get("GOAT_ROOT", "/path/to/goat-project")
REGIONS = ("WT", "TC", "ET")


def main():
    eval_root = sys.argv[1] if len(sys.argv) > 1 else f"{RXS}/eval"
    rows, folds_found = [], []
    for fold in range(5):
        p = os.path.join(eval_root, f"fold_{fold}", "per_case.csv")
        if not os.path.exists(p):
            print(f"  [warn] missing {p}, skipping fold {fold}")
            continue
        folds_found.append(fold)
        with open(p) as fh:
            for row in csv.DictReader(fh):
                row["_fold"] = fold
                rows.append(row)
    if not rows:
        sys.exit(f"No per_case.csv found under {eval_root}")
    print(f"Combined {len(rows)} cases from folds {folds_found}")

    def col(name):
        out = []
        for r in rows:
            v = r.get(name, "")
            out.append(float(v) if v not in ("", "nan", "NaN") else np.nan)
        return np.array(out, float)

    et_present = np.array([int(float(r["et_present"])) for r in rows], bool)
    summary = {"n_cases": len(rows), "folds": folds_found,
               "n_et_present": int(et_present.sum()), "n_no_et": int((~et_present).sum()),
               "regions": {}}
    for reg in REGIONS:
        summary["regions"][reg] = {}
        for k in ("dice", "hd95", "nsd"):
            v = col(f"{reg}_{k}")
            summary["regions"][reg][k] = {"mean": float(np.nanmean(v)), "median": float(np.nanmedian(v))}
        for k in ("ece", "auroc", "aurc"):                       # per-case reliability, NaN-skipping
            v = col(f"{reg}_{k}")
            v = v[~np.isnan(v)]
            summary["regions"][reg][k] = {"mean": float(v.mean()) if v.size else float("nan"),
                                          "median": float(np.median(v)) if v.size else float("nan"),
                                          "n": int(v.size)}
        au = col(f"{reg}_auroc")
        au = au[~np.isnan(au)]
        summary["regions"][reg]["frac_auroc_gt_0.5"] = float((au > 0.5).mean()) if au.size else float("nan")

    summary["ET_present_only"] = {}
    for k in ("dice", "hd95", "nsd"):
        v = col(f"ET_{k}")[et_present]
        summary["ET_present_only"][k] = {"mean": float(np.nanmean(v)), "median": float(np.nanmedian(v))}

    out = os.path.join(eval_root, "cv_summary.json")
    with open(out, "w") as fh:
        json.dump(summary, fh, indent=2)

    print(f"\n=== cross-validated (folds {folds_found}, n={summary['n_cases']}; "
          f"{summary['n_et_present']} ET-present, {summary['n_no_et']} no-ET) ===")
    print(f"{'region':<6}{'Dice':>9}{'HD95':>9}{'NSD':>9}{'ECE':>9}{'AUROC':>9}{'AURC':>9}")
    for reg in REGIONS:
        s = summary["regions"][reg]
        print(f"{reg:<6}{s['dice']['mean']:>9.4f}{s['hd95']['mean']:>9.2f}{s['nsd']['mean']:>9.4f}"
              f"{s['ece']['mean']:>9.4f}{s['auroc']['mean']:>9.4f}{s['aurc']['mean']:>9.4f}")
    e = summary["ET_present_only"]
    print(f"{'ET*':<6}{e['dice']['mean']:>9.4f}{e['hd95']['mean']:>9.2f}{e['nsd']['mean']:>9.4f}"
          f"                           (* ET-present only)")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
