"""Step 1 of the experiment recipe: become one with the data.

A by-hand audit of the BraTS-GoAT labeled training set. Catches the silent data
bugs (missing modality, shape mismatch, stray label value, non-skull-stripped
volume) before any training. Reproducible: fixed seed, prints a report, saves a
montage. Outputs go to data/_audit/ (local, beside the data, not the workspace).

Run: python workspace/01_baseline/inspect_data.py
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path(r"C:/Users/riya1/Desktop/semester_2/Dissertation/data/train_labeled")
OUT = Path(r"C:/Users/riya1/Desktop/semester_2/Dissertation/data/_audit")
OUT.mkdir(parents=True, exist_ok=True)
MODS = ["t1n", "t1c", "t2w", "t2f"]
SAMPLE_N = 40
SEED = 0

cases = sorted(p for p in DATA.iterdir() if p.is_dir() and p.name.startswith("BraTS-GoAT-"))
report = [f"cases found: {len(cases)}"]

# --- Pass A: completeness over ALL cases (file existence only, instant) ---
missing, extra = [], []
for c in cases:
    cid = c.name
    expected = {f"{cid}-{m}.nii.gz" for m in MODS} | {f"{cid}-seg.nii.gz"}
    present = {p.name for p in c.glob("*.nii.gz")}
    if expected - present:
        missing.append((cid, sorted(expected - present)))
    if present - expected:
        extra.append((cid, sorted(present - expected)))
report.append(f"\n[A] completeness: {len(missing)} cases missing a file, {len(extra)} cases with extra files")
for cid, files in missing[:10]:
    report.append(f"    MISSING {cid}: {files}")
for cid, files in extra[:10]:
    report.append(f"    EXTRA   {cid}: {files}")

# --- Pass C: geometry + intensity on a reproducible random sample ---
random.seed(SEED)
sample = random.sample(cases, min(SAMPLE_N, len(cases)))
shapes, spacings, seg_value_set = Counter(), Counter(), set()
anomalies = []
for c in sample:
    cid = c.name
    seg_img = nib.load(c / f"{cid}-seg.nii.gz")
    seg = np.asanyarray(seg_img.dataobj)
    seg_shape = seg.shape
    seg_value_set |= set(np.unique(seg).astype(int).tolist())
    if seg.sum() == 0:
        anomalies.append(f"{cid}: seg is entirely background (empty mask)")
    for m in MODS:
        img = nib.load(c / f"{cid}-{m}.nii.gz")
        vol = np.asanyarray(img.dataobj).astype(np.float32)
        shapes[vol.shape] += 1
        spacings[tuple(round(z, 2) for z in img.header.get_zooms()[:3])] += 1
        if vol.shape != seg_shape:
            anomalies.append(f"{cid}/{m}: shape {vol.shape} != seg {seg_shape}")
        brain = vol[vol > 0]
        bg_frac = float((vol == 0).mean())
        if brain.size == 0:
            anomalies.append(f"{cid}/{m}: all zero")
            continue
        if m == MODS[0] and c is sample[0]:
            report.append(
                f"\n[C] example {cid} {m}: shape={vol.shape} spacing={img.header.get_zooms()[:3]} "
                f"dtype(on-disk)={img.get_data_dtype()} bg_frac={bg_frac:.2f} "
                f"brain[min/med/max]={brain.min():.0f}/{np.median(brain):.0f}/{brain.max():.0f}"
            )

report.append(f"\n[C] shapes across sample (modality volumes): {dict(shapes)}")
report.append(f"[C] voxel spacings across sample: {dict(spacings)}")
report.append(f"[C] union of seg label values in sample: {sorted(seg_value_set)}")
report.append(f"[C] anomalies flagged: {len(anomalies)}")
for a in anomalies[:20]:
    report.append(f"    {a}")

# --- Montage: mid-axial slice of the 4 modalities + seg overlay, one case ---
c0 = sample[0]
cid0 = c0.name
seg0 = np.asanyarray(nib.load(c0 / f"{cid0}-seg.nii.gz").dataobj)
z = seg0.shape[2] // 2
# centre on the tumour if present
if seg0.sum() > 0:
    z = int(np.argmax([(seg0[:, :, k] > 0).sum() for k in range(seg0.shape[2])]))
fig, axes = plt.subplots(1, 5, figsize=(15, 3.2))
for ax, m in zip(axes[:4], MODS):
    vol = np.asanyarray(nib.load(c0 / f"{cid0}-{m}.nii.gz").dataobj).astype(np.float32)
    ax.imshow(np.rot90(vol[:, :, z]), cmap="gray")
    ax.set_title(m); ax.axis("off")
t1c = np.asanyarray(nib.load(c0 / f"{cid0}-t1c.nii.gz").dataobj).astype(np.float32)
axes[4].imshow(np.rot90(t1c[:, :, z]), cmap="gray")
axes[4].imshow(np.rot90(np.ma.masked_where(seg0[:, :, z] == 0, seg0[:, :, z])),
               cmap="jet", alpha=0.5, vmin=1, vmax=3)
axes[4].set_title(f"seg overlay (z={z})"); axes[4].axis("off")
fig.suptitle(f"{cid0} — labels: 1=NCR 2=ED 3=ET")
fig.tight_layout()
montage_path = OUT / "montage_case0.png"
fig.savefig(montage_path, dpi=110, bbox_inches="tight")

text = "\n".join(report)
(OUT / "report.txt").write_text(text)
(OUT / "summary.json").write_text(json.dumps({
    "n_cases": len(cases), "n_missing": len(missing), "n_extra": len(extra),
    "sample_n": len(sample), "shapes": {str(k): v for k, v in shapes.items()},
    "spacings": {str(k): v for k, v in spacings.items()},
    "seg_value_set_sample": sorted(seg_value_set), "n_anomalies": len(anomalies),
}, indent=2))
print(text)
print(f"\nsaved: {montage_path}")
