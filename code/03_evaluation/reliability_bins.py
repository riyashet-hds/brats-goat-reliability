"""Accumulate reliability-diagram bins (confidence vs empirical accuracy) per region: single model or ensemble.

Runs on the cluster (reads the validation softmax .npz). Uses the SAME recipe as the reported ECE (per-region
binary P(region) on the relevant mask), pools voxels into confidence bins over [0,1], and writes per-bin
mean-confidence, accuracy, count and the pooled ECE to JSON. plot_reliability.py draws the diagram.

  # single fold-0 model (one member dir):
  python reliability_bins.py --members $R/nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation \
      --out $R/eval/reliability/single.json
  # 3-member ensemble (comma-separated):
  python reliability_bins.py --members d0,d1,d2 --out $R/eval/reliability/ensemble.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy.ndimage import binary_dilation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seg_metrics import to_regions, REGIONS   # noqa: E402
from run_eval_fold0 import _load, _load_softmax, _align_softmax, _region_probs   # noqa: E402

RXS = os.environ.get("GOAT_ROOT", "/path/to/goat-project")
GT = f"{RXS}/nnUNet_raw/Dataset501_BraTSGoAT/labelsTr"
NBINS = 15


def _member_softmax(d, case, shape):
    nii, npz = os.path.join(d, case + ".nii.gz"), os.path.join(d, case + ".npz")
    if not (os.path.exists(nii) and os.path.exists(npz)):
        return None
    pred = np.asarray(_load(nii)[0]).astype(np.int16)
    if pred.shape != shape:
        return None
    return _align_softmax(_load_softmax(npz), pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", required=True, help="comma-separated validation dirs (1 = single, >1 = ensemble)")
    ap.add_argument("--gt_dir", default=GT)
    ap.add_argument("--out", required=True)
    ap.add_argument("--voxels_per_case", type=int, default=20000)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    mems = [m for m in args.members.split(",") if m]
    cs = set(f[:-len(".nii.gz")] for f in os.listdir(mems[0]) if f.endswith(".nii.gz") and not f.startswith("."))
    for m in mems[1:]:
        cs &= set(f[:-len(".nii.gz")] for f in os.listdir(m) if f.endswith(".nii.gz") and not f.startswith("."))
    cases = sorted(cs)
    if args.limit:
        cases = cases[: args.limit]
    print(f"{len(mems)} member(s), {len(cases)} common cases")

    edges = np.linspace(0.0, 1.0, NBINS + 1)
    acc = {r: {"sc": np.zeros(NBINS), "sk": np.zeros(NBINS), "n": np.zeros(NBINS)} for r in REGIONS}
    rng = np.random.default_rng(0)
    used = 0
    for i, case in enumerate(cases, 1):
        gt = np.asarray(_load(os.path.join(args.gt_dir, case + ".nii.gz"))[0]).astype(np.int16)
        smx = [_member_softmax(m, case, gt.shape) for m in mems]
        if any(s is None for s in smx):
            continue
        used += 1
        probs = _region_probs(np.stack(smx, 0).mean(0))
        gt_reg = to_regions(gt)
        for r in REGIONS:
            p, truth = probs[r], gt_reg[r]
            predpos = p >= 0.5
            idx = np.flatnonzero(binary_dilation(truth | predpos, iterations=2))
            if idx.size == 0:
                continue
            if idx.size > args.voxels_per_case:
                idx = rng.choice(idx, args.voxels_per_case, replace=False)
            pv = p.ravel()[idx]
            predv = pv >= 0.5
            conf = np.where(predv, pv, 1.0 - pv)
            correct = (predv == truth.ravel()[idx]).astype(float)
            bi = np.clip(np.digitize(conf, edges) - 1, 0, NBINS - 1)
            for b in range(NBINS):
                m = bi == b
                if m.any():
                    acc[r]["sc"][b] += conf[m].sum()
                    acc[r]["sk"][b] += correct[m].sum()
                    acc[r]["n"][b] += int(m.sum())
        if i % 50 == 0:
            print(f"  ...{i}/{len(cases)}")

    out = {"members": mems, "cases_used": used, "nbins": NBINS, "regions": {}}
    for r in REGIONS:
        n = acc[r]["n"]
        tot = n.sum()
        conf = np.where(n > 0, acc[r]["sc"] / np.maximum(n, 1), np.nan)
        a = np.where(n > 0, acc[r]["sk"] / np.maximum(n, 1), np.nan)
        ece = float(np.nansum(n / tot * np.abs(a - conf))) if tot > 0 else float("nan")
        out["regions"][r] = {"bin_conf": conf.tolist(), "bin_acc": a.tolist(),
                             "bin_count": n.tolist(), "pooled_ece": ece}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
