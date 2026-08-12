#!/bin/bash
# BlueBEAR (UoB HPC) SLURM job: full nnU-Net training on BraTS-GoAT.
# =================================================================
# DRAFT TEMPLATE. The lines marked <CONFIRM> depend on your BlueBEAR project and
# the current BEAR module versions. Before first use, verify against the official
# UoB BEAR documentation (BlueBEAR job submission + GPU jobs) and `module avail`,
# and use the project your-slurm-account. Do not run until BlueBEAR
# GPU access is confirmed, it is confirmed now.
#
# Submit with:  sbatch bluebear_nnunet.slurm

#SBATCH --job-name=nnunet-goat
#SBATCH --account=<your-slurm-account>        # Zhang's team project allocation
#SBATCH --qos=<CONFIRM-gpu-qos>                    # e.g. a GPU QoS on BlueBEAR
#SBATCH --gres=gpu:a100:1                          # <CONFIRM> GPU type/count available to you
#SBATCH --cpus-per-task=12                         # nnU-Net dataloaders benefit from CPUs
#SBATCH --mem=64G                                  # <CONFIRM> per BraTS preprocessing needs
#SBATCH --time=24:00:00                            # <CONFIRM> one 3d_fullres fold can be long
#SBATCH --output=logs/nnunet-%j.out
#SBATCH --mail-type=END,FAIL                       # email on completion/failure

set -euo pipefail
mkdir -p logs

# --- environment (BEAR module system; versions are placeholders) ---
module purge
module load bear-apps/<CONFIRM-version>            # <CONFIRM> current bear-apps bundle
module load Python/<CONFIRM-version>               # <CONFIRM> a CUDA-enabled Python/PyTorch
# A persistent venv on /rds avoids reinstalling each job:
VENV=/rds/projects/<CONFIRM-project>/nnunet-venv
if [ ! -d "$VENV" ]; then python -m venv "$VENV"; fi
source "$VENV/bin/activate"
pip install -q --upgrade pip
pip install -q nnunetv2

# --- nnU-Net storage on RDS project space (NOT /tmp; survives the job) ---
export nnUNet_raw=/rds/projects/<CONFIRM-project>/brats_goat/nnUNet_raw
export nnUNet_preprocessed=/rds/projects/<CONFIRM-project>/brats_goat/nnUNet_preprocessed
export nnUNet_results=/rds/projects/<CONFIRM-project>/brats_goat/nnUNet_results
mkdir -p "$nnUNet_preprocessed" "$nnUNet_results"

# Dataset501 should already be in $nnUNet_raw (transferred from the Colab step, or
# converted here on the full 1351 cases via convert_goat_to_nnunet.py --link).
# For the real run, use the REGION-BASED dataset.json (WT/TC/ET), not plain labels.

# --- preprocess (full set) then train ---
nnUNetv2_plan_and_preprocess -d 501 --verify_dataset_integrity
nnUNetv2_train 501 3d_fullres 0 --npz            # fold 0; submit folds 1-4 as separate jobs

# After all 5 folds:  nnUNetv2_find_best_configuration 501 -c 3d_fullres
echo "done"
