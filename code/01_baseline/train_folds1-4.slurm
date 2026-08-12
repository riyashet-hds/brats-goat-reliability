#!/bin/bash
# nnU-Net folds 1-4 for BraTS-GoAT as a SLURM job array (one A100 per fold, all queued at once).
# Completes the 5-fold CV ensemble alongside the already-trained fold 0.
#   sbatch train_folds1-4.slurm
# The array index IS the fold, so folds 1,2,3,4 launch as four independent jobs.
# To RESUME one fold after a walltime timeout, add --c to its train line and resubmit that index:
#   sbatch --array=<fold> train_folds1-4.slurm      # after adding --c below
#SBATCH --job-name=goat-cv-folds                  # squeue shows each array task as goat-cv-folds_<fold>
#SBATCH --account=your-slurm-account
#SBATCH --qos=bbgpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=icelake                      # A100 nodes are Ice Lake; guarantees the modules load
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=72G
#SBATCH --time=2-00:00:00                         # bbgpu MaxWall = 2 days; resume with --c if a fold needs more
#SBATCH --array=1-4                               # one job per fold; %a below = the fold number
#SBATCH --output=/path/to/goat-project/logs/train-f%a-%j.out
#SBATCH --mail-type=END,FAIL

set -eo pipefail   # no -u: it breaks the Lmod `module` function
module purge; module load bluebear   # BlueBEAR requires this before any other module load
source /path/to/goat-project/code/nnunet_env.sh

FOLD=${SLURM_ARRAY_TASK_ID}
echo "training fold ${FOLD}"
python -c "import torch; print('CUDA', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# Same config as fold 0: plain-label baseline, ResEnc-L planner, save softmax (--npz) for ensembling
# and for the 03_evaluation/ reliability metrics. Region (WT/TC/ET) metrics are computed afterwards.
nnUNetv2_train 501 3d_fullres ${FOLD} -p nnUNetResEncUNetLPlans --npz

echo "train fold ${FOLD} done"
