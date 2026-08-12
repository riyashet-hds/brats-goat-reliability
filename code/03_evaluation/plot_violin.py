"""Per-case distribution figures (the BraTS convention): violin plots of Dice per region, single vs ensemble.

Reads the two per_case.csv (single fold-0 model and the 3-member ensemble) and draws grouped violins so the
spread and the low-Dice tail are visible, not just the mean. Light-filled bodies, median marked.

  python plot_violin.py --single .../eval/fold_0/per_case.csv --ensemble .../eval/ensemble_fold0/per_case.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research_practice", "tooling"))
from plot_style import apply_style, save_fig, PALETTE   # noqa: E402
import matplotlib.pyplot as plt   # noqa: E402
from matplotlib.patches import Patch   # noqa: E402

RXS = os.environ.get("GOAT_ROOT", "/path/to/goat-project")
REGIONS = ("WT", "TC", "ET")
SINGLE_C, ENS_C = "#6E6E6E", PALETTE[0]   # grey vs blue


def read_dice(path):
    out = {r: [] for r in REGIONS}
    with open(path) as fh:
        for row in csv.DictReader(fh):
            for r in REGIONS:
                v = row.get(f"{r}_dice", "")
                if v not in ("", "nan", "NaN"):
                    out[r].append(float(v))
    return {r: np.array(v, float) for r, v in out.items()}


def _style_violin(parts, color):
    for b in parts["bodies"]:
        b.set_facecolor(color)
        b.set_edgecolor(color)
        b.set_alpha(0.35)
        b.set_linewidth(1.0)
    if "cmedians" in parts:
        parts["cmedians"].set_color(color)
        parts["cmedians"].set_linewidth(1.6)
    for key in ("cbars", "cmins", "cmaxes"):
        if key in parts:
            parts[key].set_color(color)
            parts[key].set_alpha(0.6)
            parts[key].set_linewidth(0.9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", default=f"{RXS}/eval/fold_0/per_case.csv")
    ap.add_argument("--ensemble", default=f"{RXS}/eval/ensemble_fold0/per_case.csv")
    ap.add_argument("--outdir", default="figures")
    args = ap.parse_args()
    apply_style()
    S, E = read_dice(args.single), read_dice(args.ensemble)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(REGIONS))
    off, w = 0.20, 0.32
    ps = ax.violinplot([S[r] for r in REGIONS], positions=x - off, widths=w, showmedians=True, showextrema=True)
    pe = ax.violinplot([E[r] for r in REGIONS], positions=x + off, widths=w, showmedians=True, showextrema=True)
    _style_violin(ps, SINGLE_C)
    _style_violin(pe, ENS_C)

    ax.set_xticks(x)
    ax.set_xticklabels(REGIONS)
    ax.set_ylabel("per-case Dice")
    ax.set_xlabel("region")
    ax.set_title("Per-case Dice distribution (fold-0 validation, n = 271)")
    ax.legend(handles=[Patch(facecolor=SINGLE_C, alpha=0.35, edgecolor=SINGLE_C, label="single"),
                       Patch(facecolor=ENS_C, alpha=0.35, edgecolor=ENS_C, label="ensemble")],
              loc="lower left")
    fig.tight_layout()
    save_fig(fig, "fig_violin_dice", outdir=args.outdir,
             config={"single": args.single, "ensemble": args.ensemble})
    print(f"wrote fig_violin_dice to {args.outdir}/")


if __name__ == "__main__":
    main()
