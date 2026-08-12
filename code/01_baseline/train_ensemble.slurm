#!/bin/bash
# Deep-ensemble members 1 and 2 for BraTS-GoAT: same fold-0 split as the baseline, different seeds.
# Member 0 is the already-trained default-trainer fold 0. Requires nnUNetTrainer_ens.py to be installed
# inside the nnunetv2 package first (see that file's header).
#   sbatch train_ensemble.slurm
# The array index IS the seed: task 1 -> nnUNetTrainer_seed1, task 2 -> nnUNetTrainer_seed2.
#SBATCH --job-name=goat-ens
#SBATCH --account=your-slurm-account
#SBATCH --qos=bbgpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=icelake
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=72G
#SBATCH --time=2-00:00:00
#SBATCH --array=1-2
#SBATCH --output=/path/to/goat-project/logs/train-ens-seed%a-%j.out
#SBATCH --mail-type=END,FAIL

set -eo pipefail
module purge; module load bluebear
source /path/to/goat-project/code/nnunet_env.sh

SEED=${SLURM_ARRAY_TASK_ID}
echo "training deep-ensemble member seed ${SEED} on fold 0"
python -c "import torch; print('CUDA', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# Same split (fold 0), planner, plain labels, save softmax (--npz) for ensembling + reliability.
nnUNetv2_train 501 3d_fullres 0 -tr nnUNetTrainer_seed${SEED} -p nnUNetResEncUNetLPlans --npz

echo "train ensemble seed ${SEED} done"
