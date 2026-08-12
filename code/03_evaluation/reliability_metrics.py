"""Reliability / uncertainty metrics: the dissertation's differentiator.

Two questions this answers:
1. CALIBRATION - do the model's probabilities mean what they say? -> ECE + reliability
   diagram data.
2. FAILURE DETECTION - can the model's uncertainty flag its own mistakes? -> AUROC
   (error detection) and the risk-coverage curve + AURC (selective prediction).

These operate on flat arrays, so they work at voxel level (per case) or case level
(per cohort). Tested against known answers in __main__.

QU-BraTS uncertainty score is the BraTS-specific UQ metric and is added next; it needs
careful matching to the paper (Mehta et al., QU-BraTS, arXiv:2112.10074) before use.

Run the self-test:  python workspace/03_evaluation/reliability_metrics.py
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

# np.trapz was removed in NumPy 2.x in favour of np.trapezoid
_trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))


def ece(confidence, correct, n_bins=15):
    """Expected Calibration Error + reliability-diagram bins.

    confidence: predicted probability of the predicted class (0..1).
    correct:    bool, whether that prediction was right.
    Returns (ece, bins) where bins = list of (mean_conf, accuracy, count).
    """
    conf = np.asarray(confidence, float)
    cor = np.asarray(correct, bool)
    n = len(conf)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    e, bins = 0.0, []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(m.sum())
        if cnt:
            acc, mc = cor[m].mean(), conf[m].mean()
            e += cnt / n * abs(acc - mc)
            bins.append((float(mc), float(acc), cnt))
        else:
            bins.append((float((lo + hi) / 2), 0.0, 0))
    return float(e), bins


def risk_coverage(confidence, correct):
    """Selective-prediction risk-coverage curve.

    Keep the most-confident predictions first; risk = error rate among the kept.
    Returns (coverages, risks, aurc). Lower AURC is better. At coverage 1.0 the risk
    equals the overall error rate.
    """
    conf = np.asarray(confidence, float)
    err = (~np.asarray(correct, bool)).astype(float)
    order = np.argsort(-conf, kind="stable")  # most confident first
    cum = np.cumsum(err[order])
    k = np.arange(1, len(err) + 1)
    risks = cum / k
    coverages = k / len(err)
    aurc = float(_trapz(risks, coverages))
    return coverages, risks, aurc


def auroc_error_detection(uncertainty, correct):
    """AUROC for using uncertainty to detect errors (positive class = incorrect).

    1.0 = uncertainty perfectly ranks errors above correct predictions; 0.5 = useless.
    Mann-Whitney form, so ties are handled.
    """
    u = np.asarray(uncertainty, float)
    err = ~np.asarray(correct, bool)
    n_pos, n_neg = int(err.sum()), int((~err).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(u)
    r_pos = ranks[err].sum()
    return float((r_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# --------------------------- self-test (known answers) ---------------------------
def _selftest():
    ok = True

    def check(name, got, want, tol=1e-6):
        nonlocal ok
        good = (got != got and want != want) or abs(got - want) <= tol  # NaN-safe
        ok = ok and good
        print(f"  [{'OK' if good else 'FAIL'}] {name}: got {got:.4f}, want {want:.4f}")

    # --- ECE: perfectly calibrated -> ~0 ---
    conf = np.concatenate([np.full(1000, 0.9), np.full(1000, 0.5)])
    correct = np.concatenate([[True] * 900 + [False] * 100, [True] * 500 + [False] * 500])
    e, _ = ece(conf, correct.astype(bool))
    check("ECE well-calibrated", e, 0.0, tol=1e-6)

    # --- ECE: overconfident (0.9 group only 50% right) -> 0.2 ---
    bad = np.concatenate([[True] * 500 + [False] * 500, [True] * 500 + [False] * 500]).astype(bool)
    e2, _ = ece(conf, bad)
    check("ECE overconfident", e2, 0.2, tol=1e-6)

    # --- AUROC: uncertainty perfectly flags errors -> 1.0 ; random -> ~0.5 ---
    unc = np.concatenate([np.ones(100), np.zeros(100)])
    cor = np.concatenate([np.zeros(100, bool), np.ones(100, bool)])  # first 100 errors
    check("AUROC perfect", auroc_error_detection(unc, cor), 1.0)
    rng = np.random.default_rng(0)
    check("AUROC random ~0.5", auroc_error_detection(rng.random(20000), rng.random(20000) > 0.5), 0.5, tol=0.03)

    # --- risk-coverage: confidence perfectly separates correct/incorrect ---
    c2 = np.concatenate([np.ones(100), np.zeros(100)])             # 100 confident, 100 not
    cor2 = np.concatenate([np.ones(100, bool), np.zeros(100, bool)])  # confident ones are correct
    cov, risk, aurc = risk_coverage(c2, cor2)
    check("risk at full coverage = error rate", risk[-1], 0.5)
    check("risk at 50% coverage = 0", risk[cov <= 0.5][-1], 0.0)
    check("AURC small for perfect ranking", aurc, 0.15, tol=0.15)  # well below random (~0.5)

    print("ALL PASS" if ok else "SOME FAILED")
    return ok


if __name__ == "__main__":
    _selftest()
