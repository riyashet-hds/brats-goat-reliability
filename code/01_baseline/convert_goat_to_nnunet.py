"""Convert BraTS-GoAT cases into nnU-Net v2 dataset format.

Builds nnUNet_raw/Dataset<ID>_<Name>/ with imagesTr (4 channels per case named
_0000.._0003), labelsTr (the seg AS-IS), and dataset.json. Reused on both Colab
(subset) and BlueBEAR (full set).

IMPORTANT label note: GoAT labels are already {0,1,2,3} with 3 = ET. We do NOT use
nnU-Net's stock Dataset137_BraTS21 converter, which assumes legacy {1,2,4} and
remaps 4->3. Copying the seg as-is preserves the correct mapping.

Channel order (fixed): 0=t1n (T1), 1=t1c (T1ce), 2=t2w (T2), 3=t2f (FLAIR).

Run (local test on 5 cases):
  python convert_goat_to_nnunet.py --src .../data/train_labeled --dst .../data/_nnunet_test --n 5
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

# fixed channel order -> nnU-Net channel index
CHANNELS = ["t1n", "t1c", "t2w", "t2f"]
CHANNEL_NAMES = {"0": "T1n", "1": "T1c", "2": "T2w", "3": "T2f"}


def _place(src_file: Path, dst_file: Path, link: bool):
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    if dst_file.exists() or dst_file.is_symlink():
        dst_file.unlink()
    if link:
        os.symlink(src_file, dst_file)   # Linux (Colab/BlueBEAR); avoids duplicating GBs
    else:
        shutil.copy2(src_file, dst_file)  # Windows-safe for the local test


def dataset_json(n: int, regions: bool) -> dict:
    base = {"channel_names": CHANNEL_NAMES, "numTraining": n, "file_ending": ".nii.gz"}
    if not regions:
        # Plain labels: simplest, fewest ways to misconfigure. Used for the sanity run.
        base["labels"] = {"background": 0, "NCR": 1, "ED": 2, "ET": 3}
    else:
        # Region-based (matches the BraTS WT/TC/ET metric) for the real run.
        # WARNING: confirm `regions_class_order` against nnU-Net's
        # documentation/region_based_training.md for OUR mapping (1=NCR,2=ED,3=ET)
        # before training; the paint-order semantics are easy to get wrong.
        base["labels"] = {
            "background": 0,
            "whole_tumor": [1, 2, 3],
            "tumor_core": [1, 3],      # NCR + ET (our mapping)
            "enhancing_tumor": 3,
        }
        # Paint order to rebuild the integer map (later regions overwrite earlier). For OUR
        # mapping 1=NCR, 2=ED, 3=ET this is [2,1,3]: WT->2 (edema), TC->1 (NCR), ET->3.
        # [1,2,3] (the stock BraTS value) is WRONG here, since GoAT uses 1=NCR not 1=edema.
        # Verify on one case before any real region-based run.
        base["regions_class_order"] = [2, 1, 3]
    return base


def convert(case_ids, src_root: Path, dst_root: Path, dataset_id=501,
            dataset_name="BraTSGoAT", regions=False, link=False) -> Path:
    ds = dst_root / "nnUNet_raw" / f"Dataset{dataset_id:03d}_{dataset_name}"
    imagesTr, labelsTr = ds / "imagesTr", ds / "labelsTr"
    imagesTr.mkdir(parents=True, exist_ok=True)
    labelsTr.mkdir(parents=True, exist_ok=True)

    for cid in case_ids:
        cdir = src_root / cid
        for idx, mod in enumerate(CHANNELS):
            _place(cdir / f"{cid}-{mod}.nii.gz", imagesTr / f"{cid}_{idx:04d}.nii.gz", link)
        _place(cdir / f"{cid}-seg.nii.gz", labelsTr / f"{cid}.nii.gz", link)

    (ds / "dataset.json").write_text(json.dumps(dataset_json(len(case_ids), regions), indent=2))
    return ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder of BraTS-GoAT-* case dirs")
    ap.add_argument("--dst", required=True, help="output root (nnUNet_raw created under it)")
    ap.add_argument("--n", type=int, default=0, help="limit to first N cases (0 = all)")
    ap.add_argument("--regions", action="store_true", help="region-based labels (real run)")
    ap.add_argument("--link", action="store_true", help="symlink instead of copy (Linux)")
    args = ap.parse_args()

    src = Path(args.src)
    cases = sorted(p.name for p in src.iterdir() if p.is_dir() and p.name.startswith("BraTS-GoAT-"))
    if args.n:
        cases = cases[: args.n]
    ds = convert(cases, src, Path(args.dst), regions=args.regions, link=args.link)
    print(f"converted {len(cases)} cases -> {ds}")
    print(f"dataset.json:\n{(ds / 'dataset.json').read_text()}")


if __name__ == "__main__":
    main()
