#!/usr/bin/env python3
"""BraTS-GoAT (Task 3) container entrypoint: 5-fold nnU-Net ensemble inference.

Contract (BraTS-GoAT 2026 container instructions):
  - /input  : read-only, one sub-folder per case, each with the 4 modality .nii.gz files.
  - /output : write predictions FLAT as <caseID>.nii.gz (no sub-folders), geometry matching the input.
  - no network at runtime.

The four modalities are staged into a writable /tmp dir renamed to nnU-Net's channel order
(0=t1n, 1=t1c, 2=t2w, 3=t2f, from 01_baseline/convert_goat_to_nnunet.py). We never write to /input.
nnU-Net outputs plain labels {1:NCR, 2:ED, 3:ET}, which already match GoAT's expected labels (no remap).

Env toggles (set by the test scripts):
  NNUNET_DEVICE       cuda (default) | cpu        -- CPU for the laptop smoke test
  NNUNET_DISABLE_TTA  1 (default) | 0             -- see below; 0 re-enables test-time mirroring
  NNUNET_FOLDS        "0 1 2 3 4" (default)        -- e.g. "0" for a fast single-fold CPU smoke test

Test-time mirroring is DISABLED by default. The evaluation runs on an A10G, materially slower than the
A100 we timed on, and the organisers run the image with no env overrides, so the safe setting has to be
the default rather than something passed in. Mirroring costs ~8x inference for a small accuracy gain;
without it the 451-case validation set took 15 min 46 s on an A100, leaving a wide margin under the 12 h
cap even after derating for the A10G and an unknown test-set size. It also makes the container match the
configuration used for the reported leaderboard result exactly.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

IN_ROOT = Path(os.environ.get("BRATS_INPUT", "/input"))
OUT_ROOT = Path(os.environ.get("BRATS_OUTPUT", "/output"))
STAGE = Path("/tmp/nnunet_in")
PRED = Path("/tmp/nnunet_out")

# challenge modality suffix -> nnU-Net channel index (FIXED ORDER; do not reorder)
CHANNEL_SUFFIX = {"t1n": "0000", "t1c": "0001", "t2w": "0002", "t2f": "0003"}


def find_modality(case_dir: Path, token: str) -> Path:
    """Return the .nii.gz in case_dir whose name ends with '<token>.nii.gz' (e.g. 't1n')."""
    hits = [p for p in case_dir.glob("*.nii.gz") if p.name.endswith(f"{token}.nii.gz")]
    if len(hits) != 1:
        raise SystemExit(f"[predict] case {case_dir.name}: expected 1 '{token}' file, found {len(hits)}")
    return hits[0]


def stage_inputs() -> list[str]:
    """Symlink every case's 4 modalities into STAGE as <caseID>_000X.nii.gz. Returns the case IDs."""
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)
    case_ids = []
    for case_dir in sorted(p for p in IN_ROOT.iterdir() if p.is_dir()):
        cid = case_dir.name
        for token, idx in CHANNEL_SUFFIX.items():
            src = find_modality(case_dir, token)
            (STAGE / f"{cid}_{idx}.nii.gz").symlink_to(src)   # read pointer; originals untouched
        case_ids.append(cid)
    if not case_ids:
        raise SystemExit(f"[predict] no case folders found under {IN_ROOT}")
    print(f"[predict] staged {len(case_ids)} cases", flush=True)
    return case_ids


def run_nnunet():
    device = os.environ.get("NNUNET_DEVICE", "cuda")
    folds = os.environ.get("NNUNET_FOLDS", "0 1 2 3 4").split()
    cmd = [
        "nnUNetv2_predict",
        "-i", str(STAGE), "-o", str(PRED),
        "-d", "501", "-c", "3d_fullres",
        "-f", *folds,
        "-tr", "nnUNetTrainer", "-p", "nnUNetResEncUNetLPlans",
        "-device", device,
        "-npp", "2", "-nps", "2",
    ]
    if os.environ.get("NNUNET_DISABLE_TTA", "1") == "1":
        cmd.append("--disable_tta")
    print("[predict] running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def collect_outputs(case_ids: list[str]):
    """Move each <caseID>.nii.gz to /output FLAT (no sub-folders)."""
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for cid in case_ids:
        src = PRED / f"{cid}.nii.gz"
        if not src.exists():
            raise SystemExit(f"[predict] missing prediction for {cid} at {src}")
        shutil.move(str(src), str(OUT_ROOT / f"{cid}.nii.gz"))
    print(f"[predict] wrote {len(case_ids)} predictions to {OUT_ROOT}", flush=True)


def main():
    PRED.mkdir(parents=True, exist_ok=True)
    case_ids = stage_inputs()
    run_nnunet()
    collect_outputs(case_ids)
    print("[predict] done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
