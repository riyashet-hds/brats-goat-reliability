"""Track A driver: run the 03_evaluation metrics on nnU-Net fold-0 validation predictions.

Turns the fold-0 pseudo-Dice (0.825, per-class, internal split) into the honest headline:
region WT/TC/ET Dice / HD95 / NSD per case, aggregated, plus per-region calibration (ECE) and
failure-detection (AUROC, AURC) computed on the per-region relevant mask.

It reuses the TESTED functions in this folder (seg_metrics, reliability_metrics); it adds no new
metric maths, only the plumbing from files -> arrays -> those functions -> tables.

Inputs (defaults are the BlueBEAR paths for user your-username):
  --pred_dir  nnU-Net fold_0/validation/  (holds {case}.nii.gz argmax preds, {case}.npz softmax)
  --gt_dir    nnUNet_raw/.../labelsTr/    (holds {case}.nii.gz ground-truth labels {0,1,2,3})
  --out_dir   where per_case.csv + summary.json are written

Honesty notes baked in:
  * ET is reported BOTH over all cases AND over ET-present cases only. The 33 no-ET cases score
    Dice 1 trivially (agreed absence), which inflates the naive ET mean; BraTS/QU-BraTS report the
    ET-present subset, so we show both and never quote only the flattering one.
  * Calibration is PER REGION and BINARY: it calibrates P(WT)/P(TC)/P(ET), the model's probability
    that a voxel is in each nested region, NOT the multiclass max-confidence (which the background
    class dominates, giving a misleading ECE ~0.38 / AUROC < 0.5, see hypothesis_log 2026-07-04).
  * It is scored on the per-region RELEVANT mask: union of the GT region and the predicted region
    (P >= 0.5), dilated 2 voxels. All-brain per-region ECE is drowned by easy true-negatives (every
    method looks near-perfect and identical); the relevant mask is where the methods actually differ.
  * Reliability is aggregated PER CASE then averaged across cases (not pooled over all voxels), because
    pooling voxels from many cases can invert the AUROC even when it is informative within each case
    (a Simpson-style confound). This matches the QU-BraTS convention. AUROC skips cases with no error.
  * Calibration runs ONLY when the softmax .npz is verified to line up with the trusted .nii.gz
    prediction (same shape, argmax agrees > 99%); otherwise it is skipped, not reported misaligned.

Run on BlueBEAR (after uploading this folder to .../code/03_evaluation/):
  source /path/to/goat-project/code/nnunet_env.sh
  python /path/to/goat-project/code/03_evaluation/run_eval_fold0.py
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import sys

import numpy as np
import nibabel as nib
from scipy.ndimage import binary_dilation

# import the tested metric modules that sit next to this file
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seg_metrics import evaluate_case, to_regions, REGIONS  # noqa: E402
from reliability_metrics import ece, risk_coverage, auroc_error_detection  # noqa: E402

RXS = os.environ.get("GOAT_ROOT", "/path/to/goat-project")
TRAINER_DIR = f"{RXS}/nnUNet_results/Dataset501_BraTSGoAT/nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres"
DEFAULT_GT = f"{RXS}/nnUNet_raw/Dataset501_BraTSGoAT/labelsTr"


def _fold_pred_dir(fold):
    return f"{TRAINER_DIR}/fold_{fold}/validation"


def _fold_out_dir(fold):
    return f"{RXS}/eval/fold_{fold}"


def _load(path):
    img = nib.load(path)
    return np.asarray(img.dataobj), tuple(float(z) for z in img.header.get_zooms()[:3])


def _list_cases(pred_dir):
    cases = []
    for f in sorted(os.listdir(pred_dir)):
        if f.endswith(".nii.gz") and not f.startswith("."):
            cases.append(f[: -len(".nii.gz")])
    return cases


def _load_softmax(npz_path):
    """nnU-Net v2 saves the validation softmax under 'probabilities'; be tolerant of key names."""
    with np.load(npz_path) as z:
        for k in ("probabilities", "softmax", "arr_0"):
            if k in z:
                return z[k]
        # fall back to the first array in the file
        return z[z.files[0]]


def _align_softmax(prob, pred):
    """Return the softmax transposed to the label geometry, or None if it can't be verified.

    nnU-Net stores the validation softmax in its internal axis order (e.g. (C, Z, Y, X) =
    (4, 155, 240, 240)) while the .nii.gz label is (X, Y, Z). We search the spatial-axis
    permutations and take the one whose shape matches `pred` AND whose argmax agrees BEST with the
    trusted .nii.gz prediction. Taking the best (not the first over a threshold) matters: the volume
    has two equal 240 axes, so on near-symmetric cases a wrong X/Y swap can also clear a threshold and
    corrupt the orientation (it tanks ensemble Dice). The true orientation always agrees more (~1.0 vs
    ~0.98). Returns None if even the best match is unconvincing (< 0.99), so calibration is skipped
    rather than computed on a mismatched grid.
    """
    if prob.ndim != 4:
        return None
    best, best_agree = None, -1.0
    for perm in itertools.permutations(range(1, 4)):   # permute only the 3 spatial axes
        pt = np.transpose(prob, (0,) + perm)
        if pt.shape[1:] == pred.shape:
            agree = float((pt.argmax(0) == pred).mean())
            if agree > best_agree:
                best, best_agree = pt, agree
    return best if best_agree > 0.99 else None


def _region_probs(aligned):
    """Binary region probabilities from the aligned softmax (channels 0=bg, 1=NCR, 2=ED, 3=ET).

    P(WT) = 1 - P(bg) = NCR+ED+ET, P(TC) = NCR+ET, P(ET) = ET. Each is the model's probability that a
    voxel belongs to that nested region: the honest quantity to calibrate, and free of the background
    class that swamps a multiclass max-confidence.
    """
    return {"WT": 1.0 - aligned[0], "TC": aligned[1] + aligned[3], "ET": aligned[3]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0, help="fold to evaluate; sets pred/out dirs unless overridden")
    ap.add_argument("--pred_dir", default=None, help="override; default = fold_<fold>/validation")
    ap.add_argument("--gt_dir", default=DEFAULT_GT)
    ap.add_argument("--out_dir", default=None, help="override; default = eval/fold_<fold>")
    ap.add_argument("--nsd_tau", type=float, default=1.0)
    ap.add_argument("--no_calib", action="store_true", help="skip the ECE/AUROC softmax pass")
    ap.add_argument("--calib_voxels_per_case", type=int, default=20000,
                    help="max relevant-mask voxels sampled per region per case before its per-case score")
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N cases (0 = all); smoke test")
    args = ap.parse_args()
    if args.pred_dir is None:
        args.pred_dir = _fold_pred_dir(args.fold)
    if args.out_dir is None:
        args.out_dir = _fold_out_dir(args.fold)

    os.makedirs(args.out_dir, exist_ok=True)
    cases = _list_cases(args.pred_dir)
    if not cases:
        sys.exit(f"No .nii.gz predictions found in {args.pred_dir}")
    if args.limit:
        cases = cases[: args.limit]
    print(f"Found {len(cases)} validation cases (fold {args.fold}) in {args.pred_dir}")

    # ---- per-case region metrics (the trustworthy headline) ----
    rows = []            # one dict per case
    # per-region PER-CASE reliability scalars (one score per case on its relevant mask, then averaged
    # across cases; pooling voxels across cases can invert a global AUROC, see hypothesis_log 2026-07-04)
    calib = {r: {"ece": [], "aurc": [], "auroc": [], "acc": [], "conf": []} for r in REGIONS}
    calib_ok, calib_skipped = 0, 0
    rng = np.random.default_rng(0)
    do_calib = not args.no_calib

    for i, case in enumerate(cases, 1):
        pred, _ = _load(os.path.join(args.pred_dir, case + ".nii.gz"))
        gt, spacing = _load(os.path.join(args.gt_dir, case + ".nii.gz"))
        if pred.shape != gt.shape:
            print(f"  [skip] {case}: pred {pred.shape} vs gt {gt.shape} shape mismatch")
            continue
        pred = pred.astype(np.int16)
        gt = gt.astype(np.int16)
        m = evaluate_case(pred, gt, spacing=spacing, nsd_tau=args.nsd_tau)
        row = {"case": case, "et_present": int((gt == 3).any())}
        for r in REGIONS:
            row[f"{r}_dice"] = m[r]["dice"]
            row[f"{r}_hd95"] = m[r]["hd95"]
            row[f"{r}_nsd"] = m[r]["nsd"]
        for r in REGIONS:                            # per-case reliability, filled in the calib block below
            row[f"{r}_ece"] = float("nan")
            row[f"{r}_auroc"] = float("nan")
            row[f"{r}_aurc"] = float("nan")
        rows.append(row)

        # ---- per-region, PER-CASE calibration, only if the softmax lines up with the argmax pred ----
        if do_calib:
            npz = os.path.join(args.pred_dir, case + ".npz")
            if os.path.exists(npz):
                aligned = _align_softmax(_load_softmax(npz), pred)   # (C, X, Y, Z) matched to labels
                if aligned is not None:
                    probs = _region_probs(aligned)
                    gt_reg = to_regions(gt)
                    for r in REGIONS:
                        p = probs[r]
                        truth = gt_reg[r]                            # voxel truly in region r
                        predpos = p >= 0.5                           # region decision from P(r)
                        # relevant mask: GT-or-predicted region, dilated 2 voxels to catch the boundary
                        relevant = binary_dilation(truth | predpos, iterations=2)
                        idx = np.flatnonzero(relevant)
                        if idx.size == 0:                            # region absent and not predicted
                            continue
                        if idx.size > args.calib_voxels_per_case:
                            idx = rng.choice(idx, args.calib_voxels_per_case, replace=False)
                        pv = p.ravel()[idx]
                        tv = truth.ravel()[idx]
                        predv = pv >= 0.5
                        conf = np.where(predv, pv, 1.0 - pv)         # confidence of the predicted class
                        correct = (predv == tv)
                        # ONE score per case per region; averaged across cases below (not pooled)
                        e, _bins = ece(conf, correct)
                        _cov, _risk, aurc = risk_coverage(conf, correct)
                        auroc = auroc_error_detection(1.0 - conf, correct)  # nan if 0 errors or all errors
                        calib[r]["ece"].append(float(e))
                        calib[r]["aurc"].append(float(aurc))
                        calib[r]["auroc"].append(float(auroc))
                        calib[r]["acc"].append(float(correct.mean()))
                        calib[r]["conf"].append(float(conf.mean()))   # mean confidence -> uncertainty vs shift
                        row[f"{r}_ece"] = float(e)       # also store per-case for the cross-fold combine
                        row[f"{r}_auroc"] = float(auroc)
                        row[f"{r}_aurc"] = float(aurc)
                    calib_ok += 1
                else:
                    calib_skipped += 1
        if i % 25 == 0:
            print(f"  ...{i}/{len(cases)} cases done")

    if not rows:
        sys.exit("No cases evaluated (all shape-mismatched?). Check pred/gt directories.")

    # ---- write per-case CSV ----
    fields = (["case", "et_present"]
              + [f"{r}_{k}" for r in REGIONS for k in ("dice", "hd95", "nsd")]
              + [f"{r}_{k}" for r in REGIONS for k in ("ece", "auroc", "aurc")])
    per_case_path = os.path.join(args.out_dir, "per_case.csv")
    with open(per_case_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # ---- aggregate (mean + median per region/metric; ET also on the ET-present subset) ----
    arr = {f: np.array([r[f] for r in rows], float) for f in fields if f not in ("case", "et_present")}
    et_present = np.array([r["et_present"] for r in rows], bool)
    summary = {"n_cases": len(rows), "n_et_present": int(et_present.sum()),
               "n_no_et": int((~et_present).sum()), "regions": {}}
    for r in REGIONS:
        summary["regions"][r] = {}
        for k in ("dice", "hd95", "nsd"):
            v = arr[f"{r}_{k}"]
            summary["regions"][r][k] = {"mean": float(v.mean()), "median": float(np.median(v))}
    # honest ET on ET-present cases only
    summary["ET_present_only"] = {
        k: {"mean": float(arr[f"ET_{k}"][et_present].mean()),
            "median": float(np.median(arr[f"ET_{k}"][et_present]))}
        for k in ("dice", "hd95", "nsd")
    }

    # ---- per-region reliability, aggregated ACROSS cases (per-case score, then mean/median) ----
    if do_calib and calib_ok:
        summary["calibration"] = {
            "cases_used": calib_ok, "cases_skipped_geometry": calib_skipped,
            "aggregation": "per-case score then averaged across cases (AUROC skips cases with no error)",
            "eval_region": "per-region union(GT, pred>=0.5) dilated 2 voxels; per-case subsample",
            "prob": "binary P(region): WT=1-P(bg), TC=NCR+ET, ET=ET", "regions": {},
        }
        for r in REGIONS:
            if not calib[r]["ece"]:
                continue
            eces = np.array(calib[r]["ece"], float)
            aurcs = np.array(calib[r]["aurc"], float)
            aurocs = np.array(calib[r]["auroc"], float)
            accs = np.array(calib[r]["acc"], float)
            confs = np.array(calib[r]["conf"], float)
            valid = aurocs[~np.isnan(aurocs)]                       # cases where AUROC is defined
            summary["calibration"]["regions"][r] = {
                "ece_mean": float(eces.mean()), "ece_median": float(np.median(eces)),
                "aurc_mean": float(aurcs.mean()), "aurc_median": float(np.median(aurcs)),
                "auroc_mean": float(valid.mean()) if valid.size else float("nan"),
                "auroc_median": float(np.median(valid)) if valid.size else float("nan"),
                "frac_auroc_gt_0.5": float((valid > 0.5).mean()) if valid.size else float("nan"),
                "confidence_mean": float(confs.mean()),            # uncertainty = 1 - this
                "voxel_accuracy_mean": float(accs.mean()),
                "cases": int(eces.size), "cases_with_auroc": int(valid.size),
            }
    elif do_calib:
        summary["calibration"] = {"skipped": True,
                                  "reason": "no softmax .npz lined up with the .nii.gz predictions",
                                  "cases_skipped_geometry": calib_skipped}

    with open(os.path.join(args.out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    # ---- console report ----
    print("\n=== fold-0 region metrics (n = %d; %d ET-present, %d no-ET) ===" %
          (summary["n_cases"], summary["n_et_present"], summary["n_no_et"]))
    print(f"{'region':<6}{'Dice(mean)':>12}{'Dice(med)':>11}{'HD95(mean)':>12}{'NSD(mean)':>11}")
    for r in REGIONS:
        s = summary["regions"][r]
        print(f"{r:<6}{s['dice']['mean']:>12.4f}{s['dice']['median']:>11.4f}"
              f"{s['hd95']['mean']:>12.2f}{s['nsd']['mean']:>11.4f}")
    et = summary["ET_present_only"]
    print(f"{'ET*':<6}{et['dice']['mean']:>12.4f}{et['dice']['median']:>11.4f}"
          f"{et['hd95']['mean']:>12.2f}{et['nsd']['mean']:>11.4f}   (* ET-present cases only)")
    if "calibration" in summary and not summary["calibration"].get("skipped"):
        c = summary["calibration"]
        print(f"\ncalibration (per-region binary P(region), relevant mask; per-case then averaged; "
              f"{c['cases_used']} cases):")
        print(f"{'region':<6}{'ECE':>9}{'AUROC':>9}{'%>0.5':>8}{'AURC':>9}{'cases':>8}")
        for r in REGIONS:
            rr = c["regions"].get(r)
            if rr:
                print(f"{r:<6}{rr['ece_mean']:>9.4f}{rr['auroc_mean']:>9.4f}"
                      f"{100 * rr['frac_auroc_gt_0.5']:>7.0f}%{rr['aurc_mean']:>9.4f}{rr['cases']:>8}")
    elif "calibration" in summary:
        print(f"\ncalibration skipped: {summary['calibration']['reason']}")
    print(f"\nwrote {per_case_path}\nwrote {os.path.join(args.out_dir, 'summary.json')}")


if __name__ == "__main__":
    main()
