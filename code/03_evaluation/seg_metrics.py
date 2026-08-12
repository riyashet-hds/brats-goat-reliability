"""Segmentation metrics for BraTS-GoAT, per region (WT / TC / ET).

Dice (DSC), HD95 (95th-percentile Hausdorff), and NSD (normalized surface Dice),
with explicit BraTS empty-reference handling: a case with no enhancing tumour (our
Step-1 finding: 33 such cases) makes ET Dice/HD95 undefined unless handled. This is
the foundation the whole evaluation rests on, so it is tested against known answers
in __main__.

Label mapping (GoAT, verified): 1=NCR, 2=ED, 3=ET. Regions:
  WT = 1∪2∪3   TC = 1∪3 (NCR+ET)   ET = 3

Run the self-test:  python workspace/03_evaluation/seg_metrics.py
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

REGIONS = ("WT", "TC", "ET")


def to_regions(seg) -> dict:
    """Label map {0,1,2,3} -> dict of boolean region masks."""
    seg = np.asarray(seg)
    return {"WT": seg > 0, "TC": (seg == 1) | (seg == 3), "ET": seg == 3}


def _surface(mask: np.ndarray) -> np.ndarray:
    """Border voxels of a binary mask (mask minus its erosion)."""
    return mask & ~binary_erosion(mask)


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Dice. Both empty -> 1 (agreed absence); exactly one empty -> 0."""
    pe, ge = bool(pred.any()), bool(gt.any())
    if not pe and not ge:
        return 1.0
    if pe != ge:
        return 0.0
    inter = np.logical_and(pred, gt).sum()
    return float(2 * inter / (pred.sum() + gt.sum()))


def _image_diagonal(shape, spacing) -> float:
    return float(np.sqrt(sum((s * d) ** 2 for s, d in zip(spacing, shape))))


def hd95(pred, gt, spacing=(1.0, 1.0, 1.0), penalty=None) -> float:
    """95th-percentile symmetric Hausdorff distance (mm).

    Both empty -> 0 (perfect agreement). Exactly one empty -> `penalty` (default
    the image diagonal, the BraTS convention for a total miss).
    """
    pe, ge = bool(pred.any()), bool(gt.any())
    if not pe and not ge:
        return 0.0
    if pe != ge:
        return _image_diagonal(gt.shape, spacing) if penalty is None else float(penalty)
    sp, sg = _surface(pred), _surface(gt)
    dt_to_g = distance_transform_edt(~sg, sampling=spacing)
    dt_to_p = distance_transform_edt(~sp, sampling=spacing)
    d = np.concatenate([dt_to_g[sp], dt_to_p[sg]])
    return float(np.percentile(d, 95))


def nsd(pred, gt, spacing=(1.0, 1.0, 1.0), tau=1.0) -> float:
    """Normalized surface Dice at tolerance `tau` mm.

    Fraction of each surface lying within `tau` of the other surface. Both empty
    -> 1; exactly one empty -> 0.
    """
    pe, ge = bool(pred.any()), bool(gt.any())
    if not pe and not ge:
        return 1.0
    if pe != ge:
        return 0.0
    sp, sg = _surface(pred), _surface(gt)
    dt_to_g = distance_transform_edt(~sg, sampling=spacing)
    dt_to_p = distance_transform_edt(~sp, sampling=spacing)
    close = (dt_to_g[sp] <= tau).sum() + (dt_to_p[sg] <= tau).sum()
    return float(close / (sp.sum() + sg.sum()))


def evaluate_case(pred_seg, gt_seg, spacing=(1.0, 1.0, 1.0), nsd_tau=1.0) -> dict:
    """Per-region metrics for one case. Returns {region: {dice, hd95, nsd}}."""
    rp, rg = to_regions(pred_seg), to_regions(gt_seg)
    return {
        r: {"dice": dice(rp[r], rg[r]),
            "hd95": hd95(rp[r], rg[r], spacing),
            "nsd": nsd(rp[r], rg[r], spacing, nsd_tau)}
        for r in REGIONS
    }


# --------------------------- self-test (known answers) ---------------------------
def _selftest():
    ok = True

    def check(name, got, want, tol=1e-6):
        nonlocal ok
        good = abs(got - want) <= tol
        ok = ok and good
        print(f"  [{'OK' if good else 'FAIL'}] {name}: got {got:.4f}, want {want:.4f}")

    vol = np.zeros((40, 40, 40), dtype=np.int16)

    # identical solid cube -> perfect scores
    a = vol.copy(); a[10:20, 10:20, 10:20] = 1
    check("identical dice", dice(a > 0, a > 0), 1.0)
    check("identical hd95", hd95(a > 0, a > 0), 0.0)
    check("identical nsd", nsd(a > 0, a > 0), 1.0)

    # empty GT + empty pred (the no-ET case) -> dice 1, hd95 0, nsd 1
    e = vol.copy()
    check("both-empty dice", dice(e > 0, e > 0), 1.0)
    check("both-empty hd95", hd95(e > 0, e > 0), 0.0)
    check("both-empty nsd", nsd(e > 0, e > 0), 1.0)

    # empty GT, non-empty pred (model hallucinates ET) -> dice 0, hd95 penalty, nsd 0
    p = vol.copy(); p[0:5, 0:5, 0:5] = 1
    check("hallucination dice", dice(p > 0, e > 0), 0.0)
    diag = _image_diagonal(vol.shape, (1, 1, 1))
    check("hallucination hd95=diag", hd95(p > 0, e > 0), diag, tol=1e-3)
    check("hallucination nsd", nsd(p > 0, e > 0), 0.0)

    # two single voxels 5mm apart -> dice 0, hd95 5, nsd(tau=1)=0, nsd(tau=5)=1
    q1 = vol.copy(); q1[10, 10, 10] = 1
    q2 = vol.copy(); q2[10, 10, 15] = 1
    check("points dice", dice(q1 > 0, q2 > 0), 0.0)
    check("points hd95", hd95(q1 > 0, q2 > 0), 5.0, tol=1e-3)
    check("points nsd tau=1", nsd(q1 > 0, q2 > 0, tau=1.0), 0.0)
    check("points nsd tau=5", nsd(q1 > 0, q2 > 0, tau=5.0), 1.0)

    # region conversion: TC = NCR(1) + ET(3); WT = all; ET = 3
    seg = vol.copy(); seg[10:14, 10:14, 10:14] = 1; seg[14:18, 10:14, 10:14] = 2; seg[18:22, 10:14, 10:14] = 3
    reg = to_regions(seg)
    check("WT count", reg["WT"].sum(), (seg > 0).sum())
    check("TC count", reg["TC"].sum(), ((seg == 1) | (seg == 3)).sum())
    check("ET count", reg["ET"].sum(), (seg == 3).sum())

    # spacing applied: same points but 2mm slice spacing -> hd95 = 10
    check("points hd95 spacing", hd95(q1 > 0, q2 > 0, spacing=(1, 1, 2)), 10.0, tol=1e-3)

    print("ALL PASS" if ok else "SOME FAILED")
    return ok


if __name__ == "__main__":
    _selftest()
