"""QU-BraTS uncertainty score, matching the official reference implementation.

Source: Mehta et al., QU-BraTS (arXiv:2112.10074); reference code
github.com/RagMeh11/QU-BraTS (BraTS_Seg_Uncertainty.py). Implemented to match that
code's conventions, not just the paper text:
  - threshold grid: 41 points 0..100 step 2.5, swept high->low (baseline = 100, keep all);
  - filter rule: voxels with `uncertainty > threshold` are removed (keep `unc <= th`);
  - DSC at a threshold: mask BOTH gt and pred by the kept-voxel mask, then Dice;
  - FTP = (TP_total - TP_kept)/TP_total ; FTN = (TN_total - TN_kept)/TN_total, within a
    brain mask (so the air background does not dominate TN);
  - each AUC = |trapz(curve, thresholds)| / 100 (sklearn.auc normalized by the 100 range).
The paper's Eq. 1 combines them: score = (DICE_AUC + (1-FTP_AUC) + (1-FTN_AUC)) / 3.

Uncertainty maps must be normalized to 0..100 (higher = more uncertain), per region.

CAVEAT (from the paper): the score is partially gameable (treating all positives as
certain minimises FTP), so report it alongside calibration + AUROC, never alone.

Run the self-test:  python workspace/03_evaluation/qubrats_score.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seg_metrics import to_regions, REGIONS  # reuse the verified region conversion

EPS = 1e-7
_trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))


def _dice(gt, pred):
    gt, pred = gt.astype(bool), pred.astype(bool)
    denom = gt.sum() + pred.sum()
    if denom == 0:
        return 1.0
    return float(2 * np.logical_and(gt, pred).sum() / denom)


def qubrats_region(pred, gt, unc, brain_mask=None, num_points=40):
    """QU-BraTS metrics for one binary region. `unc` is 0..100 (higher = more uncertain)."""
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    unc = np.asarray(unc, dtype=np.float64)
    brain = np.ones_like(pred) if brain_mask is None else np.asarray(brain_mask, dtype=np.float64)

    thresholds = np.arange(0.0, 100.0 + EPS, 100.0 / num_points)[::-1]  # 100 -> 0
    TP = (pred * gt) * brain
    TN = ((1 - pred) * (1 - gt)) * brain
    tp_total, tn_total = TP.sum(), TN.sum()

    dices, ftps, ftns = [], [], []
    for th in thresholds:
        keep = (unc <= th).astype(np.float64)        # filter unc > th
        dices.append(_dice(gt * keep, pred * keep))
        ftps.append(float((tp_total - (TP * keep).sum()) / (tp_total + EPS)))
        ftns.append(float((tn_total - (TN * keep).sum()) / (tn_total + EPS)))

    dice_auc = abs(_trapz(dices, thresholds)) / 100.0
    ftp_auc = abs(_trapz(ftps, thresholds)) / 100.0
    ftn_auc = abs(_trapz(ftns, thresholds)) / 100.0
    score = (dice_auc + (1 - ftp_auc) + (1 - ftn_auc)) / 3.0
    return {
        "DICE_AUC": dice_auc, "FTP_AUC": ftp_auc, "FTN_AUC": ftn_auc, "score": score,
        "thresholds": thresholds,
        "dice_curve": np.array(dices), "ftp_curve": np.array(ftps), "ftn_curve": np.array(ftns),
    }


def qubrats_case(pred_seg, gt_seg, unc_maps, brain_mask=None, num_points=40):
    """Per-region (WT/TC/ET) QU-BraTS. `unc_maps` = {region: 0..100 uncertainty map}."""
    rp, rg = to_regions(pred_seg), to_regions(gt_seg)
    return {r: qubrats_region(rp[r], rg[r], unc_maps[r], brain_mask, num_points) for r in REGIONS}


# --------------------------- self-test (known answers) ---------------------------
def _selftest():
    ok = True

    def check(name, got, want, tol=1e-3):
        nonlocal ok
        good = abs(got - want) <= tol
        ok = ok and good
        print(f"  [{'OK' if good else 'FAIL'}] {name}: {got:.4f} vs {want:.4f}")

    vol = np.zeros((30, 30, 30))
    gt = vol.copy(); gt[10:20, 10:20, 10:20] = 1
    pred = vol.copy(); pred[12:20, 10:20, 10:20] = 1     # under-segment -> FN voxels exist
    base = _dice(gt, pred)
    print(f"  baseline dice = {base:.4f}")

    # zero uncertainty everywhere -> nothing ever filtered -> flat curves
    z = qubrats_region(pred, gt, np.zeros_like(vol))
    check("zero-unc DICE_AUC = baseline", z["DICE_AUC"], base)
    check("zero-unc FTP_AUC = 0", z["FTP_AUC"], 0.0)
    check("zero-unc FTN_AUC = 0", z["FTN_AUC"], 0.0)
    check("zero-unc score", z["score"], (base + 1 + 1) / 3)

    # oracle uncertainty: high exactly on the errors, zero on correct voxels
    err = (pred != gt).astype(float)
    o = qubrats_region(pred, gt, err * 100.0)
    print(f"  oracle: DICE_AUC={o['DICE_AUC']:.4f} FTP={o['FTP_AUC']:.4f} "
          f"FTN={o['FTN_AUC']:.4f} score={o['score']:.4f}")
    good = o["DICE_AUC"] > base and o["FTP_AUC"] < 0.01 and o["FTN_AUC"] < 0.01 and o["score"] > z["score"]
    ok = ok and good
    print(f"  [{'OK' if good else 'FAIL'}] oracle beats zero-unc, DICE_AUC up, FTP/FTN ~0")

    # random uncertainty: should not beat the oracle
    rng = np.random.default_rng(0)
    r = qubrats_region(pred, gt, rng.random(vol.shape) * 100.0)
    good = r["score"] < o["score"]
    ok = ok and good
    print(f"  [{'OK' if good else 'FAIL'}] random score {r['score']:.4f} < oracle {o['score']:.4f}")

    # per-case wrapper with a label map (WT/TC/ET), oracle uncertainty per region
    seg = vol.copy(); seg[10:14, 10:20, 10:20] = 1; seg[14:17, 10:20, 10:20] = 2; seg[17:20, 10:20, 10:20] = 3
    predseg = seg.copy(); predseg[seg == 3] = 0           # miss the ET region
    rp, rg = to_regions(predseg), to_regions(seg)
    unc_maps = {k: (rp[k] != rg[k]).astype(float) * 100.0 for k in REGIONS}
    case = qubrats_case(predseg, seg, unc_maps)
    good = all(0.0 <= case[k]["score"] <= 1.0 for k in REGIONS)
    ok = ok and good
    print(f"  [{'OK' if good else 'FAIL'}] per-case scores in [0,1]: "
          + ", ".join(f"{k}={case[k]['score']:.3f}" for k in REGIONS))

    print("ALL PASS" if ok else "SOME FAILED")
    return ok


if __name__ == "__main__":
    _selftest()
