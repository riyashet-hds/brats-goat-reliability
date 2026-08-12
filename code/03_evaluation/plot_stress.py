"""Stress-test figures on the house style (Times New Roman via plot_style).

Reads the single-model and ensemble curves.csv (from combine_stress[_ens].py) and produces:
  fig_stress_dice   : Dice vs severity per corruption, single vs ensemble (2x2)
  fig_stress_detect : % rise of each uncertainty signal vs severity (single confidence,
                      ensemble confidence, ensemble disagreement) for the shift corruptions --
                      the headline "does the model notice the shift?" figure

Saves vector PDF + PNG + a provenance sidecar via save_fig.

  python plot_stress.py                     # cluster defaults; writes to ./figures
  python plot_stress.py --single a.csv --ensemble b.csv --outdir figures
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
import matplotlib.pyplot as plt   # noqa: E402  (after apply-style import so the backend is set)

RXS = os.environ.get("GOAT_ROOT", "/path/to/goat-project")
CORRS = ("noise", "bias", "blur", "gamma")


def read_curves(path):
    d = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            row = {k: (v if k == "corruption" else float(v)) for k, v in r.items()}
            d.setdefault(r["corruption"], []).append(row)
    for c in d:
        d[c].sort(key=lambda x: x["level"])
    return d


def _col(rows, key):
    return [r[key] for r in rows]


def _rel(vals):
    v = np.asarray(vals, float)
    return (v / v[0] - 1.0) * 100.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", default=f"{RXS}/eval/stress/curves.csv")
    ap.add_argument("--ensemble", default=f"{RXS}/eval/stress_ens/curves.csv")
    ap.add_argument("--outdir", default="figures")
    args = ap.parse_args()
    apply_style()
    S, E = read_curves(args.single), read_curves(args.ensemble)

    # gamma is NOT an ordinal severity ladder (L1 = brighter, L2 = darker), so label it categorically.
    GAMMA_TICKS = {0: "clean", 1: "$\\gamma$=0.8\n(brighter)", 2: "$\\gamma$=1.25\n(darker)"}

    # --- Fig 1: Dice vs severity, single vs ensemble, one panel per corruption ---
    # sharex=False: noise/bias/blur are ordinal 0-3; gamma is categorical with its own labels.
    fig, axes = plt.subplots(2, 2, figsize=(8, 6), sharex=False)
    for ax, c in zip(axes.ravel(), CORRS):
        ax.plot(_col(S[c], "level"), _col(S[c], "dice"), marker="o", color=PALETTE[7], label="single")
        ax.plot(_col(E[c], "level"), _col(E[c], "dice"), marker="s", color=PALETTE[0], label="ensemble")
        ax.set_title(c)
        levels = _col(S[c], "level")
        ax.set_xticks(levels)
        if c == "gamma":
            ax.set_xticklabels([GAMMA_TICKS.get(int(l), str(l)) for l in levels])
            ax.set_xlabel("intensity remap (not ordinal)")
        else:
            ax.set_xlabel("severity level")
    for ax in axes[:, 0]:
        ax.set_ylabel("Dice (mean)")
    axes[0, 0].legend()
    fig.suptitle("Segmentation performance under synthetic shift (n = 271)")
    fig.tight_layout()
    save_fig(fig, "fig_stress_dice", outdir=args.outdir,
             config={"single": args.single, "ensemble": args.ensemble})

    # --- Fig 2: shift detection -- % rise of each uncertainty signal (bias, blur) ---
    fig2, axes2 = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, c in zip(axes2, ("bias", "blur")):
        lv = _col(S[c], "level")
        ax.plot(lv, _rel(_col(S[c], "uncertainty")), marker="o", color=PALETTE[7],
                label="single: confidence")
        ax.plot(lv, _rel(_col(E[c], "uncertainty")), marker="s", color=PALETTE[0],
                label="ensemble: confidence")
        ax.plot(lv, _rel(_col(E[c], "disagreement")), marker="^", color=PALETTE[1],
                label="ensemble: disagreement")
        ax.axhline(0, color="0.7", lw=0.8, zorder=0)
        ax.set_title(c)
        ax.set_xlabel("severity level")
        ax.set_xticks(lv)
    axes2[0].set_ylabel("uncertainty rise from clean (%)")
    axes2[0].legend()
    fig2.suptitle("Does the model notice the shift?")
    fig2.tight_layout()
    save_fig(fig2, "fig_stress_detect", outdir=args.outdir,
             config={"single": args.single, "ensemble": args.ensemble})

    print(f"wrote fig_stress_dice and fig_stress_detect to {args.outdir}/")


if __name__ == "__main__":
    main()
