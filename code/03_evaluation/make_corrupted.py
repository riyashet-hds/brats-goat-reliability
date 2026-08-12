"""Write nnU-Net prediction inputs for ONE corruption condition (a corruption + severity level).

Loads each fold-0 validation case's 4 channels from nnUNet_raw/imagesTr, applies the corruption at the
given level (level 0 = clean), and writes {case}_0000.._0003.nii.gz into --out_dir with the original
affine/header preserved (dtype forced to float32 so the fractional corruptions survive). That folder is then
fed to nnUNetv2_predict. The ground-truth segmentation is unchanged (we corrupt the image, not the anatomy),
so the existing labelsTr are still valid for scoring.

  python make_corrupted.py --corruption blur --level 2 --out_dir <dir> --n_cases 80
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import nibabel as nib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from corruptions import corrupt   # noqa: E402

RXS = os.environ.get("GOAT_ROOT", "/path/to/goat-project")
RAW = f"{RXS}/nnUNet_raw/Dataset501_BraTSGoAT/imagesTr"
VAL = f"{RXS}/nnUNet_results/Dataset501_BraTSGoAT/nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation"


def _cases(n):
    cs = sorted(f[:-len(".nii.gz")] for f in os.listdir(VAL)
                if f.endswith(".nii.gz") and not f.startswith("."))
    return cs[:n] if n else cs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corruption", default="noise")
    ap.add_argument("--level", type=int, required=True)      # 0 = clean
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_cases", type=int, default=0, help="subsample the first N fold-0 val cases (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--raw", default=RAW)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cases = _cases(args.n_cases)
    print(f"{args.corruption} L{args.level}: {len(cases)} cases -> {args.out_dir}")
    for i, case in enumerate(cases, 1):
        imgs = [nib.load(os.path.join(args.raw, f"{case}_{c:04d}.nii.gz")) for c in range(4)]
        vol4 = np.stack([np.asarray(im.dataobj).astype(np.float32) for im in imgs], axis=0)
        y = corrupt(vol4, args.corruption, args.level, seed=args.seed)
        for c in range(4):
            hdr = imgs[c].header.copy()
            hdr.set_data_dtype(np.float32)                    # keep the corruption, do not round to int16
            nib.save(nib.Nifti1Image(y[c].astype(np.float32), imgs[c].affine, hdr),
                     os.path.join(args.out_dir, f"{case}_{c:04d}.nii.gz"))
        if i % 25 == 0:
            print(f"  ...{i}/{len(cases)}")
    print("done")


if __name__ == "__main__":
    main()
