# Shared BlueBEAR environment for nnU-Net. Source this from the interactive shell and
# from both SLURM scripts:  source /path/to/goat-project/code/nnunet_env.sh
#
# Module resolved from recon (module spider PyTorch). 2.7.1 = newest; comfortably exceeds
# nnU-Net's torch>=2.0 floor so pip will not reinstall torch into the venv.
MODULE_BEARAPPS="bear-apps/2024a/live"                  # exposes the 2024a tree (2.1.2 -> bear-apps/2023a/live)
MODULE_PYTORCH="PyTorch/2.7.1-foss-2024a-CUDA-12.6.0"   # fallback: PyTorch/2.1.2-foss-2023a-CUDA-12.1.1

PROJECT_ROOT=/path/to/goat-project

# The SLURM scripts run `module purge; module load bluebear` first (BlueBEAR requires it
# before any other module load). On a login shell that base env is already active.
module load "${MODULE_BEARAPPS}"               # prerequisite bundle for the PyTorch module
module load "${MODULE_PYTORCH}"                # provides CUDA-matched torch + the base Python
source "${PROJECT_ROOT}/venv/bin/activate"     # the venv built once in setup (Step 2)

# nnU-Net reads/writes everything via these three env vars; keep them on RDS.
export nnUNet_raw="${PROJECT_ROOT}/nnUNet_raw"
export nnUNet_preprocessed="${PROJECT_ROOT}/nnUNet_preprocessed"
export nnUNet_results="${PROJECT_ROOT}/nnUNet_results"
mkdir -p "${nnUNet_preprocessed}" "${nnUNet_results}"
