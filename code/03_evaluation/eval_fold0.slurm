#!/bin/bash
# Run the 03_evaluation region + reliability metrics on fold-0 validation predictions.
# CPU-only (HD95/NSD distance transforms are heavy) -> a compute node, NOT the login node.
#   sbatch eval_fold0.slurm
#SBATCH --job-name=goat-eval-f0
#SBATCH --account=your-slurm-account
#SBATCH --qos=bbdefault
#SBATCH --constraint=icelake        # match the venv's Ice Lake modules (EL8-ice); if rejected, drop this line and rebuild the venv on the assigned node type
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=/path/to/goat-project/logs/eval-f0-%j.out
#SBATCH --mail-type=END,FAIL

set -eo pipefail   # no -u: it breaks the Lmod `module` function
module purge; module load bluebear   # BlueBEAR requires this before any other module load
source /path/to/goat-project/code/nnunet_env.sh

python /path/to/goat-project/code/03_evaluation/run_eval_fold0.py

echo "eval fold 0 done"
