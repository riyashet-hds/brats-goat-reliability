"""Assemble the synthetic-shift stress-test curves from the per-condition eval summaries.

Reads eval/stress/<tag>/summary.json (tags: clean, noise_L1..3, bias_L1..3, blur_L1..3, gamma_L1..2) and,
per corruption, prints performance-vs-severity and uncertainty-vs-severity (clean = level 0). The headline
question is whether uncertainty RISES (mean confidence falls, ECE grows) as Dice falls, i.e. whether the
model knows it is on shaky ground. Region-averaged (WT/TC/ET) for a compact trend; full detail in the CSV.

  python combine_stress.py            # reads eval/stress, writes eval/stress/curves.csv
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


def _region_avg(summary, path):
    vals = []
    for r in REGIONS:
        node = summary
        for k in path:
            node = node[k.format(r=r)]
        vals.append(node)
    return float(np.mean(vals))


def _metrics(summary):
    dice = _region_avg(summary, ("regions", "{r}", "dice", "mean"))
    ece = _region_avg(summary, ("calibration", "regions", "{r}", "ece_mean"))
    auroc = _region_avg(summary, ("calibration", "regions", "{r}", "auroc_mean"))
    conf = _region_avg(summary, ("calibration", "regions", "{r}", "confidence_mean"))
    return dice, 1.0 - conf, ece, auroc      # uncertainty = 1 - mean confidence


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else f"{RXS}/eval/stress"
    clean = _load("clean", root)
    if clean is None:
        sys.exit(f"no clean summary under {root} (run the stress test first)")
    rows = []
    for corr in CORRUPTIONS:
        print(f"\n=== {corr} (region-averaged) ===")
        print(f"{'level':<6}{'Dice':>9}{'Uncert':>9}{'ECE':>9}{'AUROC':>9}")
        d, u, e, a = _metrics(clean)                            # level 0 = clean
        print(f"{'0':<6}{d:>9.4f}{u:>9.4f}{e:>9.4f}{a:>9.4f}")
        rows.append([corr, 0, d, u, e, a])
        lvl = 1
        while True:
            s = _load(f"{corr}_L{lvl}", root)
            if s is None:
                break
            d, u, e, a = _metrics(s)
            print(f"{lvl:<6}{d:>9.4f}{u:>9.4f}{e:>9.4f}{a:>9.4f}")
            rows.append([corr, lvl, d, u, e, a])
            lvl += 1

    out = os.path.join(root, "curves.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["corruption", "level", "dice", "uncertainty", "ece", "auroc"])
        w.writerows(rows)
    print(f"\nwrote {out}")
    print("uncertainty = 1 - mean confidence. Good sign: Dice falls while uncertainty and ECE rise "
          "(the model knows it is degrading); worrying: Dice falls but confidence stays high.")


if __name__ == "__main__":
    main()
