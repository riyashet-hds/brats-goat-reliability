"""Evaluate the deep ensemble (K seed-members on the fold-0 split) and its uncertainty.

The members all trained on the SAME fold-0 training set with different seeds, so the fold-0 validation
cases (271) are unseen by every member and their softmaxes can be averaged and compared cleanly (see
glossary: "Cross-validation ... not a clean ensemble"). This driver:

  1. averages the members' (geometry-aligned) softmaxes -> ensemble probability P_ens;
  2. scores the ensemble SEGMENTATION (Dice/HD95/NSD from argmax P_ens) with the tested seg_metrics;
  3. scores RELIABILITY per region, per case, on the same relevant mask + binary P(region) as the
     single-model baseline (run_eval_fold0.py), so the numbers are directly comparable; and
  4. reports TWO uncertainty signals for failure detection:
       - confidence : 1 - max(P_ens, 1-P_ens)          (the ensemble's own softmax confidence)
       - disagreement : variance across members of P_m(region)   (the epistemic ensemble signal)
     The question the thesis asks is whether disagreement beats single-model confidence at flagging
     errors (higher AUROC) and whether the ensemble is better calibrated (lower ECE) than fold 0.

Everything reuses the tested helpers in run_eval_fold0.py and the metric modules; no new metric maths.

Run on BlueBEAR once the seed members have trained:
  python run_eval_ensemble.py            # defaults to the 3 fold-0 members below
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.ndimage import binary_dilation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seg_metrics import evaluate_case, to_regions, REGIONS       # noqa: E402
from reliability_metrics import ece, risk_coverage, auroc_error_detection  # noqa: E402
from run_eval_fold0 import _load, _load_softmax, _align_softmax, _region_probs  # noqa: E402

RXS = os.environ.get("GOAT_ROOT", "/path/to/goat-project")
RESULTS = f"{RXS}/nnUNet_results/Dataset501_BraTSGoAT"
DEFAULT_GT = f"{RXS}/nnUNet_raw/Dataset501_BraTSGoAT/labelsTr"
# the 3 deep-ensemble members' fold-0 validation dirs (member 0 = default trainer):
DEFAULT_MEMBERS = [
    f"{RESULTS}/nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation",
    f"{RESULTS}/nnUNetTrainer_seed1__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation",
    f"{RESULTS}/nnUNetTrainer_seed2__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation",
]
DEFAULT_OUT = f"{RXS}/eval/ensemble_fold0"


def _cases_in(pred_dir):
    return {f[:-len(".nii.gz")] for f in os.listdir(pred_dir)
            if f.endswith(".nii.gz") and not f.startswith(".")}


def _member_softmax(member_dir, case, gt_shape):
    """Load one member's softmax for a case, aligned to the label geometry; None if unusable."""
    nii = os.path.join(member_dir, case + ".nii.gz")
    npz = os.path.join(member_dir, case + ".npz")
    if not (os.path.exists(nii) and os.path.exists(npz)):
        return None
    pred = np.asarray(_load(nii)[0]).astype(np.int16)
    if pred.shape != gt_shape:
        return None
    return _align_softmax(_load_softmax(npz), pred)     # (C, X, Y, Z) in label geometry, or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", default=",".join(DEFAULT_MEMBERS),
                    help="comma-separated member validation dirs (>=2)")
    ap.add_argument("--gt_dir", default=DEFAULT_GT)
    ap.add_argument("--out_dir", default=DEFAULT_OUT)
    ap.add_argument("--nsd_tau", type=float, default=1.0)
    ap.add_argument("--calib_voxels_per_case", type=int, default=20000)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    members = [m for m in args.members.split(",") if m]
    if len(members) < 2:
        sys.exit("Need >=2 member dirs for an ensemble.")
    for m in members:
        if not os.path.isdir(m):
            sys.exit(f"Member dir not found (has it trained yet?): {m}")
    os.makedirs(args.out_dir, exist_ok=True)

    # cases present in every member
    cases = set(_cases_in(members[0]))
    for m in members[1:]:
        cases &= _cases_in(m)
    cases = sorted(cases)
    if args.limit:
        cases = cases[: args.limit]
    print(f"Ensemble of {len(members)} members; {len(cases)} common validation cases")

    rows = []
    calib = {r: {"ece": [], "aurc": [], "auroc_conf": [], "auroc_dis": [],
                 "disagree": [], "conf": []} for r in REGIONS}   # disagree/conf magnitude vs shift
    used, skipped = 0, 0
    rng = np.random.default_rng(0)

    for i, case in enumerate(cases, 1):
        gt, spacing = _load(os.path.join(args.gt_dir, case + ".nii.gz"))
        gt = gt.astype(np.int16)
        smx = [_member_softmax(m, case, gt.shape) for m in members]
        if any(s is None for s in smx):
            skipped += 1
            continue
        used += 1
        stack = np.stack(smx, axis=0)          # (K, C, X, Y, Z)
        p_ens = stack.mean(axis=0)             # (C, X, Y, Z)
        ens_pred = p_ens.argmax(0).astype(np.int16)

        # ensemble segmentation quality
        m = evaluate_case(ens_pred, gt, spacing=spacing, nsd_tau=args.nsd_tau)
        row = {"case": case, "et_present": int((gt == 3).any())}
        for r in REGIONS:
            row[f"{r}_dice"] = m[r]["dice"]
            row[f"{r}_hd95"] = m[r]["hd95"]
            row[f"{r}_nsd"] = m[r]["nsd"]
        for r in REGIONS:
            row[f"{r}_ece"] = float("nan")
            row[f"{r}_auroc_conf"] = float("nan")
            row[f"{r}_auroc_dis"] = float("nan")
            row[f"{r}_aurc"] = float("nan")

        # per-region reliability on the relevant mask (same recipe as the single-model baseline)
        probs_ens = _region_probs(p_ens)                                   # P_ens(region)
        member_region = [_region_probs(s) for s in smx]                    # P_m(region) per member
        gt_reg = to_regions(gt)
        for r in REGIONS:
            p = probs_ens[r]
            truth = gt_reg[r]
            predpos = p >= 0.5
            relevant = binary_dilation(truth | predpos, iterations=2)
            idx = np.flatnonzero(relevant)
            if idx.size == 0:
                continue
            if idx.size > args.calib_voxels_per_case:
                idx = rng.choice(idx, args.calib_voxels_per_case, replace=False)
            pv = p.ravel()[idx]
            tv = truth.ravel()[idx]
            predv = pv >= 0.5
            conf = np.where(predv, pv, 1.0 - pv)
            correct = (predv == tv)
            # disagreement = variance across members of P_m(region) at those voxels
            member_pv = np.stack([mr[r].ravel()[idx] for mr in member_region], axis=0)  # (K, n)
            disagree = member_pv.var(axis=0)
            e, _ = ece(conf, correct)
            _c, _rk, aurc = risk_coverage(conf, correct)
            au_conf = auroc_error_detection(1.0 - conf, correct)
            au_dis = auroc_error_detection(disagree, correct)
            calib[r]["ece"].append(float(e))
            calib[r]["aurc"].append(float(aurc))
            calib[r]["auroc_conf"].append(float(au_conf))
            calib[r]["auroc_dis"].append(float(au_dis))
            calib[r]["disagree"].append(float(disagree.mean()))   # mean member disagreement magnitude
            calib[r]["conf"].append(float(conf.mean()))           # mean ensemble confidence
            row[f"{r}_ece"] = float(e)
            row[f"{r}_auroc_conf"] = float(au_conf)
            row[f"{r}_auroc_dis"] = float(au_dis)
            row[f"{r}_aurc"] = float(aurc)
        rows.append(row)
        if i % 25 == 0:
            print(f"  ...{i}/{len(cases)} cases done")

    if not rows:
        sys.exit("No cases ensembled (are all members' softmaxes present and aligned?).")

    fields = (["case", "et_present"]
              + [f"{r}_{k}" for r in REGIONS for k in ("dice", "hd95", "nsd")]
              + [f"{r}_{k}" for r in REGIONS for k in ("ece", "auroc_conf", "auroc_dis", "aurc")])
    per_case_path = os.path.join(args.out_dir, "per_case.csv")
    with open(per_case_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    def agg(vals):
        v = np.array(vals, float)
        v = v[~np.isnan(v)]
        return (float(v.mean()), float(np.median(v)), int(v.size)) if v.size else (float("nan"), float("nan"), 0)

    arr = {f: np.array([r[f] for r in rows], float) for f in fields if f not in ("case", "et_present")}
    et_present = np.array([r["et_present"] for r in rows], bool)
    summary = {"members": members, "n_cases": len(rows),
               "n_et_present": int(et_present.sum()), "n_no_et": int((~et_present).sum()),
               "cases_used": used, "cases_skipped": skipped, "regions": {}}
    for r in REGIONS:
        s = {}
        for k in ("dice", "hd95", "nsd"):
            v = arr[f"{r}_{k}"]
            s[k] = {"mean": float(np.nanmean(v)), "median": float(np.nanmedian(v))}
        for k in ("ece", "auroc_conf", "auroc_dis", "aurc", "disagree", "conf"):
            mean, median, n = agg(calib[r][k])
            s[k] = {"mean": mean, "median": median, "n": n}
        au = np.array(calib[r]["auroc_dis"], float); au = au[~np.isnan(au)]
        s["frac_auroc_dis_gt_0.5"] = float((au > 0.5).mean()) if au.size else float("nan")
        summary["regions"][r] = s
    summary["ET_present_only"] = {
        k: {"mean": float(np.nanmean(arr[f"ET_{k}"][et_present])),
            "median": float(np.nanmedian(arr[f"ET_{k}"][et_present]))}
        for k in ("dice", "hd95", "nsd")
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    print(f"\n=== deep ensemble ({len(members)} members), fold-0 val (n={summary['n_cases']}) ===")
    print(f"{'region':<6}{'Dice':>9}{'HD95':>9}{'NSD':>9}{'ECE':>9}{'AUROCc':>9}{'AUROCd':>9}{'AURC':>9}")
    for r in REGIONS:
        s = summary["regions"][r]
        print(f"{r:<6}{s['dice']['mean']:>9.4f}{s['hd95']['mean']:>9.2f}{s['nsd']['mean']:>9.4f}"
              f"{s['ece']['mean']:>9.4f}{s['auroc_conf']['mean']:>9.4f}{s['auroc_dis']['mean']:>9.4f}"
              f"{s['aurc']['mean']:>9.4f}")
    print("  (AUROCc = ensemble confidence; AUROCd = member disagreement/variance. "
          "Compare to fold 0's single-model AUROC ~0.75 and ECE ~0.21.)")
    print(f"\nwrote {per_case_path}\nwrote {os.path.join(args.out_dir, 'summary.json')}")


if __name__ == "__main__":
    main()
