#!/bin/bash
# nnU-Net preprocessing for BraTS-GoAT (CPU only -> bbdefault, NOT a GPU node).
# Run once after the data is converted. Submit from the code dir:
#   mkdir -p /path/to/goat-project/logs
#   sbatch preprocess.slurm
#SBATCH --job-name=goat-preprocess
#SBATCH --account=your-slurm-account
#SBATCH --qos=bbdefault
#SBATCH --constraint=icelake        # match the venv's Ice Lake modules (EL8-ice); if rejected, drop this line and rebuild the venv on the assigned node type
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/path/to/goat-project/logs/preprocess-%j.out
#SBATCH --mail-type=END,FAIL

set -eo pipefail   # no -u: it breaks the Lmod `module` function
module purge; module load bluebear   # BlueBEAR requires this before any other module load
source /path/to/goat-project/code/nnunet_env.sh

# ResEnc-L planner exploits the A100's VRAM (vs ResEnc-M on Colab's T4). If the installed
# nnunetv2 has no ResEnc presets, drop "-pl nnUNetPlannerResEncL" to use the default planner.
nnUNetv2_plan_and_preprocess -d 501 -pl nnUNetPlannerResEncL --verify_dataset_integrity

echo "preprocess done"
