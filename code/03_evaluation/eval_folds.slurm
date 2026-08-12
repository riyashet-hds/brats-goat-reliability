#!/bin/bash
# Evaluate all 5 folds' validation predictions as a job array (one per fold), CPU-only.
# Requires every fold's training to have finished (its validation/ folder must exist).
#   sbatch eval_folds.slurm
#SBATCH --job-name=goat-eval-cv
#SBATCH --account=your-slurm-account
#SBATCH --qos=bbdefault
#SBATCH --constraint=icelake
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --array=0-4
#SBATCH --output=/path/to/goat-project/logs/eval-f%a-%j.out
#SBATCH --mail-type=END,FAIL

set -eo pipefail
module purge; module load bluebear
source /path/to/goat-project/code/nnunet_env.sh

python /path/to/goat-project/code/03_evaluation/run_eval_fold0.py --fold ${SLURM_ARRAY_TASK_ID}

echo "eval fold ${SLURM_ARRAY_TASK_ID} done"
