# Colab: nnU-Net setup + sanity on a BraTS-GoAT subset
# =====================================================
# Run this in Google Colab CELL BY CELL (it uses Colab's ! shell syntax, so it is
# NOT meant to run as `python colab_nnunet.py`). Set Runtime -> Change runtime type
# -> GPU first.
#
# Goal (Step 3, Part 1): get nnU-Net correct cheaply before the full BlueBEAR run.
# This validates the data format, the label mapping (3 = ET), preprocessing, and the
# GPU training loop on a small subset. The converted dataset transfers to BlueBEAR.
#
# SECURITY: your Synapse token is a credential. Put it in Colab Secrets (left
# sidebar, key icon) as SYNAPSE_AUTH_TOKEN. Never paste it into the code or commit it.
# Generate it at synapse.org -> Account Settings -> Personal Access Tokens (download scope).

# %% 1. Install
!pip install -q nnunetv2 synapseclient nibabel

# %% 2. Confirm GPU
import torch
print("CUDA:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU - set Runtime to GPU")

# %% 3. (optional) Mount Drive to persist the converted dataset across sessions
# You can skip this; cell 10 mounts Drive on its own if needed.
from google.colab import drive
drive.mount("/content/drive")

# %% 4. Log in to Synapse and download the With-GroundTruth training zip (~13.8 GB)
import os, zipfile, synapseclient
try:
    from google.colab import userdata
    token = userdata.get("SYNAPSE_AUTH_TOKEN")          # preferred: Colab Secrets
except Exception:
    import getpass
    token = getpass.getpass("Synapse auth token: ")     # fallback: type it (not stored)

syn = synapseclient.login(authToken=token)
os.makedirs("/content/dl", exist_ok=True)
entity = syn.get("syn60084146", downloadLocation="/content/dl")   # GoAT TrainingData-With-GroundTruth.zip
print("downloaded:", entity.path)

# %% 5. Unzip and locate the case folders
os.makedirs("/content/data", exist_ok=True)
with zipfile.ZipFile(entity.path) as z:
    z.extractall("/content/data")
from pathlib import Path
root = next(Path("/content/data").rglob("BraTS-GoAT-*")).parent   # robust to nesting
all_cases = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name.startswith("BraTS-GoAT-"))
print("found", len(all_cases), "cases under", root)

# %% 6. Subset + convert to nnU-Net v2 format (inline; mirrors convert_goat_to_nnunet.py)
import json, shutil
CHANNELS = ["t1n", "t1c", "t2w", "t2f"]            # -> _0000.._0003 (fixed order)
SUBSET = all_cases[:100]                            # small, for the sanity run

def convert(case_ids, src_root, dst_root, dataset_id=501, name="BraTSGoAT"):
    ds = Path(dst_root) / "nnUNet_raw" / f"Dataset{dataset_id:03d}_{name}"
    (ds / "imagesTr").mkdir(parents=True, exist_ok=True)
    (ds / "labelsTr").mkdir(parents=True, exist_ok=True)
    for cid in case_ids:
        for idx, mod in enumerate(CHANNELS):
            shutil.copy2(src_root / cid / f"{cid}-{mod}.nii.gz", ds / "imagesTr" / f"{cid}_{idx:04d}.nii.gz")
        shutil.copy2(src_root / cid / f"{cid}-seg.nii.gz", ds / "labelsTr" / f"{cid}.nii.gz")
    # Plain labels (sanity run). GoAT seg is already {0,1,2,3} with 3=ET, so copy AS-IS;
    # do NOT use nnU-Net's stock BraTS converter (it remaps legacy 4 -> 3).
    (ds / "dataset.json").write_text(json.dumps({
        "channel_names": {"0": "T1n", "1": "T1c", "2": "T2w", "3": "T2f"},
        "labels": {"background": 0, "NCR": 1, "ED": 2, "ET": 3},
        "numTraining": len(case_ids), "file_ending": ".nii.gz",
    }, indent=2))
    return ds

ds = convert(SUBSET, root, "/content/nnunet")
print("converted", len(SUBSET), "cases ->", ds)
print((ds / "dataset.json").read_text())

# %% 7. nnU-Net environment variables (must be set before the CLI tools)
os.environ["nnUNet_raw"] = "/content/nnunet/nnUNet_raw"
os.environ["nnUNet_preprocessed"] = "/content/nnunet/nnUNet_preprocessed"
os.environ["nnUNet_results"] = "/content/nnunet/nnUNet_results"
for k in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
    os.makedirs(os.environ[k], exist_ok=True)

# %% 8. Verify dataset integrity + preprocess (nnU-Net's own version of our Step-1 audit)
!nnUNetv2_plan_and_preprocess -d 501 --verify_dataset_integrity

# %% 9. Short SANITY train (just confirm the GPU loop runs and Dice moves; not a result)
# If the 5-epoch trainer variant is unavailable in your nnunetv2 version, run the normal
# command and interrupt once it starts logging per-epoch Dice.
!nnUNetv2_train 501 3d_fullres 0 -tr nnUNetTrainer_5epochs --npz

# %% 10. Persist the converted dataset to Drive (so BlueBEAR can reuse it; skip re-download)
# Self-contained: defines DRIVE_OUT and mounts Drive even if you skipped cell 3.
DRIVE_OUT = "/content/drive/MyDrive/brats_goat_nnunet"
if not os.path.ismount("/content/drive"):
    from google.colab import drive
    drive.mount("/content/drive")
os.makedirs(DRIVE_OUT, exist_ok=True)
!cp -r /content/nnunet/nnUNet_raw/Dataset501_BraTSGoAT "{DRIVE_OUT}/"
print("saved Dataset501 to", DRIVE_OUT)

# %% NOTES
# - Sanity only: labels are PLAIN {0,1,2,3}. For the real BlueBEAR run, switch dataset.json
#   to region-based (WT/TC/ET) to match the challenge metric; confirm regions_class_order
#   against nnU-Net's documentation/region_based_training.md for our mapping (1=NCR,2=ED,3=ET).
# - Full training (all 1351 cases, full epochs, 5 folds) belongs on BlueBEAR, not free Colab.
