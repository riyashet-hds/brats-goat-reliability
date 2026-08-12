"""Render a montage of the synthetic corruptions on ONE real case, for manual review of severity.

For a chosen modality and the axial slice with the most tumour, lay out a grid: rows = corruptions,
cols = severity levels (0 = clean .. 3 = severe). A FIXED intensity window is used across every panel
(taken from the clean image's brain), so the degradation is comparable panel-to-panel rather than being
hidden by per-panel auto-contrast, which is how a radiologist would view it.

  python preview_corruptions.py --case BraTS-GoAT-00000 --modality t1c
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from corruptions import corrupt, CORRUPTIONS, SEVERITY   # noqa: E402

MODS = ["t1n", "t1c", "t2w", "t2f"]      # nnU-Net channel order 0..3
_HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "data", "train_labeled")
OUT = os.path.join(_HERE, "corruption_previews")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="BraTS-GoAT-00000")
    ap.add_argument("--modality", default="t1c", choices=MODS)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cdir = os.path.join(args.data, args.case)
    vol4 = np.stack([np.asarray(nib.load(os.path.join(cdir, f"{args.case}-{m}.nii.gz")).dataobj).astype(np.float32)
                     for m in MODS], axis=0)
    seg = np.asarray(nib.load(os.path.join(cdir, f"{args.case}-seg.nii.gz")).dataobj)
    z = int(np.argmax((seg > 0).sum(axis=(0, 1))))     # axial slice with the most tumour
    mi = MODS.index(args.modality)

    brain = vol4[mi][vol4[mi] > 0]                      # fixed window from the clean modality's brain
    vmin, vmax = np.percentile(brain, 1), np.percentile(brain, 99)

    ncol = max(len(SEVERITY[c]) for c in CORRUPTIONS)   # ragged: gamma has fewer levels than the rest
    fig, axes = plt.subplots(len(CORRUPTIONS), ncol, figsize=(3 * ncol, 3 * len(CORRUPTIONS)))
    for r, corr in enumerate(CORRUPTIONS):
        for c in range(ncol):
            ax = axes[r, c]
            ax.set_xticks([]); ax.set_yticks([])
            if c >= len(SEVERITY[corr]):
                ax.axis("off")
                continue
            y = corrupt(vol4, corr, c, seed=args.seed)
            ax.imshow(np.rot90(y[mi][:, :, z]), cmap="gray", vmin=vmin, vmax=vmax)
            ax.set_title(f"{corr} clean" if c == 0 else f"{corr} L{c} ({SEVERITY[corr][c]})", fontsize=9)
    fig.suptitle(f"{args.case}  {args.modality}  axial z={z}  (fixed window {vmin:.0f}-{vmax:.0f})", fontsize=11)
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, f"{args.case}_{args.modality}.png")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
