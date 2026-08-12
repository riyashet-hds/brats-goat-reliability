"""Assemble the ENSEMBLE stress-test curves (deep ensemble under synthetic shift).

Reads eval/stress_ens/<tag>/summary.json (run_eval_ensemble output) and prints, per corruption,
Dice + confidence-uncertainty + member DISAGREEMENT + ECE + AUROC(conf/disagree) vs severity.

The headline question: does member DISAGREEMENT rise with severity, so the ensemble recognises it is
out of distribution, even where the single model's confidence stayed flat (its silent-failure signature)?

  python combine_stress_ens.py     # reads eval/stress_ens, writes eval/stress_ens/curves.csv
"""

from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

RXS = os.environ.get("GOAT_ROOT", "/path/to/goat-project")
REGIONS = ("WT", "TC", "ET")
CORRUPTIONS = ("noise", "bias", "blur", "gamma")


def _load(tag, root):
    p = os.path.join(root, tag, "summary.json")
    return json.load(open(p)) if os.path.exists(p) else None


def _ravg(summary, metric):
    return float(np.mean([summary["regions"][r][metric]["mean"] for r in REGIONS]))


def _metrics(s):
    return (_ravg(s, "dice"), 1.0 - _ravg(s, "conf"), _ravg(s, "disagree"),
            _ravg(s, "ece"), _ravg(s, "auroc_conf"), _ravg(s, "auroc_dis"))


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else f"{RXS}/eval/stress_ens"
    clean = _load("clean", root)
    if clean is None:
        sys.exit(f"no clean summary under {root} (run the ensemble stress test first)")
    rows = []
    for corr in CORRUPTIONS:
        print(f"\n=== {corr} (ensemble, region-averaged) ===")
        print(f"{'level':<6}{'Dice':>9}{'Uncert':>9}{'Disagr':>10}{'ECE':>9}{'AUROCc':>9}{'AUROCd':>9}")
        d, u, dis, e, ac, ad = _metrics(clean)
        print(f"{'0':<6}{d:>9.4f}{u:>9.4f}{dis:>10.5f}{e:>9.4f}{ac:>9.4f}{ad:>9.4f}")
        rows.append([corr, 0, d, u, dis, e, ac, ad])
        lvl = 1
        while True:
            s = _load(f"{corr}_L{lvl}", root)
            if s is None:
                break
            d, u, dis, e, ac, ad = _metrics(s)
            print(f"{lvl:<6}{d:>9.4f}{u:>9.4f}{dis:>10.5f}{e:>9.4f}{ac:>9.4f}{ad:>9.4f}")
            rows.append([corr, lvl, d, u, dis, e, ac, ad])
            lvl += 1

    out = os.path.join(root, "curves.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["corruption", "level", "dice", "uncertainty", "disagreement", "ece", "auroc_conf", "auroc_dis"])
        w.writerows(rows)
    print(f"\nwrote {out}")
    print("Key result to look for: does DISAGREEMENT rise with severity (the ensemble detects the shift) "
          "where the single model's confidence stayed flat?")


if __name__ == "__main__":
    main()
