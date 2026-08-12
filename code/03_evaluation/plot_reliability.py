"""Reliability diagrams (confidence vs empirical accuracy) per region, single vs ensemble.

Reads the JSONs from reliability_bins.py and draws one panel per region with the perfect-calibration
diagonal, both curves, and each method's pooled ECE in the legend.

  python plot_reliability.py --single .../eval/reliability/single.json --ensemble .../eval/reliability/ensemble.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research_practice", "tooling"))
from plot_style import apply_style, save_fig, PALETTE   # noqa: E402
import matplotlib.pyplot as plt   # noqa: E402

RXS = os.environ.get("GOAT_ROOT", "/path/to/goat-project")
REGIONS = ("WT", "TC", "ET")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", default=f"{RXS}/eval/reliability/single.json")
    ap.add_argument("--ensemble", default=f"{RXS}/eval/reliability/ensemble.json")
    ap.add_argument("--outdir", default="figures")
    args = ap.parse_args()
    apply_style()
    S, E = json.load(open(args.single)), json.load(open(args.ensemble))

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    for ax, r in zip(axes, REGIONS):
        ax.plot([0, 1], [0, 1], ls="--", color="0.6", lw=1.0, zorder=0)
        for D, lab, col, mk in ((S, "single", PALETTE[7], "o"), (E, "ensemble", PALETTE[0], "s")):
            reg = D["regions"][r]
            conf = np.array(reg["bin_conf"], float)
            acc = np.array(reg["bin_acc"], float)
            keep = ~np.isnan(conf)
            ax.plot(conf[keep], acc[keep], marker=mk, color=col, label=f"{lab} (ECE {reg['pooled_ece']:.3f})")
        ax.set_title(r)
        ax.set_xlim(0.5, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("confidence")
        ax.legend(loc="lower right", fontsize=9)
    axes[0].set_ylabel("empirical accuracy")
    fig.suptitle("Reliability diagrams (relevant mask, fold-0 validation, n = 271)")
    fig.tight_layout()
    save_fig(fig, "fig_reliability", outdir=args.outdir,
             config={"single": args.single, "ensemble": args.ensemble})
    print(f"wrote fig_reliability to {args.outdir}/")


if __name__ == "__main__":
    main()
