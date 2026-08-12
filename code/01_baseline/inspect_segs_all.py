"""Full-set segmentation audit over ALL 1351 labeled BraTS-GoAT cases.

Closes the integrity gap (shape + label values on every case, not a sample) and
measures how often each tumour sub-region is present. Sub-region presence is the
dissertation-relevant signal: a case with no enhancing tumour is where an
over-confident model silently hallucinates one.

Run: python workspace/01_baseline/inspect_segs_all.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import nibabel as nib

DATA = Path(r"C:/Users/riya1/Desktop/semester_2/Dissertation/data/train_labeled")
OUT = Path(r"C:/Users/riya1/Desktop/semester_2/Dissertation/data/_audit")
TOOLING = Path(r"C:/Users/riya1/Desktop/semester_2/Dissertation/workspace/research_practice/tooling")
sys.path.insert(0, str(TOOLING))
from plot_style import apply_style, save_fig, REGION_COLORS  # noqa: E402

cases = sorted(p for p in DATA.iterdir() if p.is_dir() and p.name.startswith("BraTS-GoAT-"))
shapes, max_label = set(), 0
integrity_fail = []
has = {"NCR": 0, "ED": 0, "ET": 0}
empty = 0
wt_vox, tc_vox, et_vox = [], [], []

for c in cases:
    cid = c.name
    seg = np.asanyarray(nib.load(c / f"{cid}-seg.nii.gz").dataobj).astype(np.int16)
    shapes.add(seg.shape)
    counts = np.bincount(seg.ravel(), minlength=4).astype(np.int64)
    mx = int(seg.max())
    max_label = max(max_label, mx)
    if seg.shape != (240, 240, 155) or mx > 3 or int(seg.min()) < 0:
        integrity_fail.append((cid, seg.shape, sorted(set(np.unique(seg).tolist()))))
    ncr, ed, et = int(counts[1]), int(counts[2]), int(counts[3])
    has["NCR"] += ncr > 0
    has["ED"] += ed > 0
    has["ET"] += et > 0
    wt = ncr + ed + et
    if wt == 0:
        empty += 1
    wt_vox.append(wt)
    tc_vox.append(ncr + et)
    et_vox.append(et)

n = len(cases)
wt_vox, tc_vox, et_vox = map(np.array, (wt_vox, tc_vox, et_vox))
no_et = int((et_vox == 0).sum())
tiny_et = int(((et_vox > 0) & (et_vox < 50)).sum())  # present but <50 voxels

summary = {
    "n_cases": n,
    "distinct_shapes": sorted(str(s) for s in shapes),
    "max_label_value": max_label,
    "integrity_failures": len(integrity_fail),
    "has_NCR": has["NCR"], "has_ED": has["ED"], "has_ET": has["ET"],
    "no_ET_count": no_et, "no_ET_frac": round(no_et / n, 4),
    "no_NCR_count": int(n - has["NCR"]), "no_ED_count": int(n - has["ED"]),
    "empty_mask_count": empty,
    "tiny_ET_present_lt50vox": tiny_et,
    "WT_cm3_median": round(float(np.median(wt_vox)) / 1000, 2),
    "WT_cm3_min": round(float(wt_vox.min()) / 1000, 2),
    "ET_cm3_median_when_present": round(float(np.median(et_vox[et_vox > 0])) / 1000, 2),
}
print(json.dumps(summary, indent=2))
if integrity_fail:
    print("\nintegrity failures (first 15):")
    for row in integrity_fail[:15]:
        print("   ", row)

# Figures, using the house plot style (dogfooding tooling/, point #13)
apply_style()
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
labels = ["NCR\n(label 1)", "ED\n(label 2)", "ET\n(label 3)", "none\n(empty)"]
vals = [has["NCR"] / n, has["ED"] / n, has["ET"] / n, empty / n]
colors = [REGION_COLORS["TC"], REGION_COLORS["WT"], REGION_COLORS["ET"], "#888888"]
ax1.bar(labels, vals, color=colors)
ax1.set_ylabel("fraction of cases with region present")
ax1.set_ylim(0, 1)
ax1.set_title("Sub-region presence across 1351 cases")
for i, v in enumerate(vals):
    ax1.text(i, v + 0.02, f"{v:.0%}", ha="center", fontsize=9)

et_present = et_vox[et_vox > 0] / 1000  # cm^3
ax2.hist(np.log10(et_present), bins=40, color=REGION_COLORS["ET"], alpha=0.85)
ax2.set_xlabel("ET volume, log10(cm^3)")
ax2.set_ylabel("cases")
ax2.set_title(f"ET size when present (n={et_present.size}); {tiny_et} cases <50 voxels")

save_fig(fig, "seg_audit_all", outdir=str(OUT),
         config={"n_cases": n, "script": "inspect_segs_all.py", "seed": "n/a-full-set"})
(OUT / "seg_audit_summary.json").write_text(json.dumps(summary, indent=2))
print(f"\nsaved figure + summary to {OUT}")
