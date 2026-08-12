#!/bin/bash
# Synthetic-shift stress test on the single fold-0 model: one array task per corruption condition.
# Each task: corrupt the fold-0 val images -> nnUNetv2_predict -> evaluate vs the unchanged ground truth.
#   sbatch stress_test.slurm
#SBATCH --job-name=goat-stress
#SBATCH --account=your-slurm-account
#SBATCH --qos=bbgpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=icelake
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#SBATCH --array=0-11
#SBATCH --output=/path/to/goat-project/logs/stress-%a-%A.out
#SBATCH --mail-type=END,FAIL

set -eo pipefail
module purge; module load bluebear
source /path/to/goat-project/code/nnunet_env.sh

RXS="${GOAT_ROOT:?set GOAT_ROOT to your project root}"
CODE=$RXS/code/03_evaluation
LABELS=$RXS/nnUNet_raw/Dataset501_BraTSGoAT/labelsTr
NCASES=80                      # subsample for a fast, sufficient trend; set 0 for all 271

# condition per array index; noise:0 is the shared clean baseline (level 0 = no-op)
CONDS=(noise:0 noise:1 noise:2 noise:3 bias:1 bias:2 bias:3 blur:1 blur:2 blur:3 gamma:1 gamma:2)
COND=${CONDS[$SLURM_ARRAY_TASK_ID]}
CORR=${COND%:*}; LVL=${COND#*:}
if [ "$LVL" = "0" ]; then TAG=clean; else TAG=${CORR}_L${LVL}; fi
echo "condition $TAG (corruption=$CORR level=$LVL, n=$NCASES)"

IN=$RXS/stress_tmp/in_$TAG
PRED=$RXS/stress_tmp/pred_$TAG
EVAL=$RXS/eval/stress/$TAG
mkdir -p "$EVAL"

python $CODE/make_corrupted.py --corruption $CORR --level $LVL --out_dir "$IN" --n_cases $NCASES
nnUNetv2_predict -i "$IN" -o "$PRED" -d 501 -c 3d_fullres -f 0 -tr nnUNetTrainer -p nnUNetResEncUNetLPlans --save_probabilities
python $CODE/run_eval_fold0.py --pred_dir "$PRED" --out_dir "$EVAL" --gt_dir "$LABELS"

rm -rf "$IN" "$PRED"           # drop the big intermediates; keep the eval summary
echo "stress $TAG done"
