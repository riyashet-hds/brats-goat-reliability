#!/bin/bash
# nnU-Net fold-0 training for BraTS-GoAT on a single A100 (bbgpu). Submit after preprocessing:
#   sbatch train_fold0.slurm
# To RESUME after a walltime timeout, add --c to the train line and resubmit (checkpoints persist).
#SBATCH --job-name=goat-train-f0
#SBATCH --account=your-slurm-account
#SBATCH --qos=bbgpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=icelake                      # A100 nodes are Ice Lake; guarantees the modules load
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=72G
#SBATCH --time=2-00:00:00                         # bbgpu MaxWall = 2 days; resume with --c if a fold needs more
#SBATCH --output=/path/to/goat-project/logs/train-f0-%j.out
#SBATCH --mail-type=END,FAIL

set -eo pipefail   # no -u: it breaks the Lmod `module` function
module purge; module load bluebear   # BlueBEAR requires this before any other module load
source /path/to/goat-project/code/nnunet_env.sh

python -c "import torch; print('CUDA', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# Plain-label baseline; region (WT/TC/ET) metrics are computed afterwards by 03_evaluation/.
# Match the planner used in preprocessing: ResEnc-L -> -p nnUNetResEncUNetLPlans
# (drop "-p ..." if you used the default planner).
nnUNetv2_train 501 3d_fullres 0 -p nnUNetResEncUNetLPlans --npz

echo "train fold 0 done"
