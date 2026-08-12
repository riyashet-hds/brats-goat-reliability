"""Evaluation plots: reliability diagram, risk-coverage, QU-BraTS curves, group bars.

Reuses the house plot style (research_practice/tooling/plot_style.py) so every figure
is consistent and saved with provenance. Each function accepts an existing `ax`/`axes`
(to compose), or makes and saves its own figure when `save=<name>` is given.

Run the self-test (builds a demo overview figure):
  python workspace/03_evaluation/eval_plots.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "research_practice" / "tooling"))
from plot_style import apply_style, save_fig, REGION_COLORS  # noqa: E402

OUT = HERE.parent.parent / "data" / "_audit"


def reliability_diagram(bins, ece, ax=None, save=None):
    """bins = list of (mean_conf, accuracy, count); diagonal is perfect calibration."""
    own = ax is None
    if own:
        apply_style(); fig, ax = plt.subplots(figsize=(4.5, 4.5))
    xs = [b[0] for b in bins if b[2] > 0]
    ys = [b[1] for b in bins if b[2] > 0]
    ax.plot([0, 1], [0, 1], ls="--", color="#888888", lw=1, label="perfect")
    ax.bar(xs, ys, width=1.0 / max(len(bins), 1), color=REGION_COLORS["TC"], alpha=0.8, edgecolor="white")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy")
    ax.set_title(f"Reliability (ECE = {ece:.3f})"); ax.legend(loc="upper left")
    if own and save:
        save_fig(fig, save, outdir=str(OUT))
    return ax


def risk_coverage_plot(curves, ax=None, save=None):
    """curves = {method_name: (coverages, risks, aurc)} -> overlay for method comparison."""
    own = ax is None
    if own:
        apply_style(); fig, ax = plt.subplots(figsize=(5, 4))
    for name, (cov, risk, aurc) in curves.items():
        ax.plot(cov, risk, label=f"{name} (AURC={aurc:.3f})")
    ax.set_xlabel("coverage (fraction kept)"); ax.set_ylabel("risk (error rate)")
    ax.set_title("Risk-coverage"); ax.legend(loc="upper left")
    if own and save:
        save_fig(fig, save, outdir=str(OUT))
    return ax


def qubrats_curves(region_result, name="WT", axes=None, save=None):
    """The three QU-BraTS curves (DSC, FTP, FTN vs threshold) for one region result."""
    own = axes is None
    if own:
        apply_style(); fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    th = region_result["thresholds"]
    for ax, key, ylab in ((axes[0], "dice_curve", "DSC"),
                          (axes[1], "ftp_curve", "filtered TP ratio"),
                          (axes[2], "ftn_curve", "filtered TN ratio")):
        ax.plot(th, region_result[key], color=REGION_COLORS.get(name, "#0072B2"))
        ax.set_xlabel("uncertainty threshold"); ax.set_ylabel(ylab); ax.invert_xaxis()
    axes[0].set_title(f"{name}: DICE_AUC={region_result['DICE_AUC']:.3f}")
    axes[1].set_title(f"FTP_AUC={region_result['FTP_AUC']:.3f}")
    axes[2].set_title(f"FTN_AUC={region_result['FTN_AUC']:.3f}")
    if own and save:
        save_fig(fig, save, outdir=str(OUT))
    return axes


def per_group_bars(agg, metric="dice", ax=None, save=None):
    """Grouped bars of a metric per region, split by cohort, from aggregate() output."""
    own = ax is None
    if own:
        apply_style(); fig, ax = plt.subplots(figsize=(6, 4))
    regions = agg["regions"]; groups = agg["groups"]
    x = np.arange(len(regions)); w = 0.8 / len(groups)
    for i, g in enumerate(groups):
        means = [agg["per_group"][r][metric][g]["mean"] for r in regions]
        ax.bar(x + i * w, means, w, label=str(g))
    ax.set_xticks(x + w * (len(groups) - 1) / 2); ax.set_xticklabels(regions)
    ax.set_ylabel(f"mean {metric}"); ax.set_ylim(0, 1)
    ax.set_title("Per-cohort performance (generalization gap)"); ax.legend()
    if own and save:
        save_fig(fig, save, outdir=str(OUT))
    return ax


def _demo():
    """Build a 2x2 overview on synthetic data to confirm every plot renders."""
    sys.path.insert(0, str(HERE))
    from reliability_metrics import ece, risk_coverage
    from qubrats_score import qubrats_region
    from aggregate import aggregate
    rng = np.random.default_rng(0)

    # calibration: slightly overconfident
    conf = rng.uniform(0.5, 1.0, 20000)
    correct = rng.random(20000) < (conf - 0.1)
    e, bins = ece(conf, correct)

    # risk-coverage: a good detector vs a random one
    good_conf = np.where(correct, conf, conf - 0.3)
    curves = {
        "good unc": risk_coverage(good_conf, correct)[:2] + (risk_coverage(good_conf, correct)[2],),
        "random unc": risk_coverage(rng.random(20000), correct)[:2] + (risk_coverage(rng.random(20000), correct)[2],),
    }

    # qubrats on a synthetic region with oracle-ish uncertainty
    vol = np.zeros((30, 30, 30)); gt = vol.copy(); gt[10:20, 10:20, 10:20] = 1
    pred = vol.copy(); pred[12:20, 10:20, 10:20] = 1
    qr = qubrats_region(pred, gt, (pred != gt).astype(float) * 100.0)

    # per-cohort aggregate
    pc, lab = [], []
    for grp, mu in (("in_dist", 0.85), ("unseen", 0.65)):
        for _ in range(40):
            pc.append({r: {"dice": float(np.clip(rng.normal(mu, 0.05), 0, 1))} for r in ("WT", "TC", "ET")})
            lab.append(grp)
    agg = aggregate(pc, lab)

    apply_style()
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    reliability_diagram(bins, e, ax=ax[0, 0])
    risk_coverage_plot(curves, ax=ax[0, 1])
    ax[1, 0].plot(qr["thresholds"], qr["dice_curve"], color=REGION_COLORS["WT"])
    ax[1, 0].invert_xaxis(); ax[1, 0].set_xlabel("uncertainty threshold"); ax[1, 0].set_ylabel("DSC")
    ax[1, 0].set_title(f"QU-BraTS DSC curve (DICE_AUC={qr['DICE_AUC']:.3f})")
    per_group_bars(agg, "dice", ax=ax[1, 1])
    fig.suptitle("Evaluation framework — synthetic demo")
    save_fig(fig, "eval_demo", outdir=str(OUT))
    print("saved demo to", OUT / "eval_demo.pdf")


if __name__ == "__main__":
    _demo()
