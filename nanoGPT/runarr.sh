#!/bin/bash
#SBATCH --job-name=muon-smol
#SBATCH --time=01:00:00 # NB!!!
#SBATCH --account=deep_learning
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --array=0-10%1

# 1. Load Modules / Conda
source ~/miniconda3/etc/profile.d/conda.sh
conda activate muongpt
# 2. Create log folder
mkdir -p logs

export OMP_NUM_THREADS=4

EXP_GROUP="smol"
MANIFEST_FILE="manifests/smol.tsv"

CONFIG_LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" $MANIFEST_FILE)
if [ -z "$CONFIG_LINE" ]; then
  echo "No config for index ${SLURM_ARRAY_TASK_ID}"
  exit 1
fi

# Optional: make W&B grouping consistent
export WANDB_PROJECT="dl25-muon"
export WANDB_RUN_GROUP="$EXP_GROUP"
export WANDB_NAME="A${SLURM_ARRAY_JOB_ID}_T${SLURM_ARRAY_TASK_ID}"

echo "$CONFIG_LINE"

python train.py \
  --dataset=shakespeare \
  --log_interval 1 \
  --eval_interval 5 \
  --eval_iters 5 \
  --save_interval 25 \
  --max_iters 301 \
  --block_size 256 \
  --dropout 0.5 \
  --device cuda \
  --out_dir /work/scratch/$USER/out/$EXP_GROUP \
  --lr_scale_rule None \
  --compute_hessian \
  --wc_sharpness \
  $CONFIG_LINE


# FIXME!
# max_iters 301
# eval_interval 5
# 
