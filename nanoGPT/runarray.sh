#!/bin/bash
#SBATCH --job-name=muon_sweep
#SBATCH --time=00:15:00
#SBATCH --account=deep_learning
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --array=0-999 # FIXME adjust according to number of configs

# 1. Load Modules / Conda
source ~/miniconda3/etc/profile.d/conda.sh
conda activate muongpt
# 2. Create log folder
mkdir -p logs

export OMP_NUM_THREADS=4

CONFIG_LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" configs.tsv)
if [ -z "$CONFIG_LINE" ]; then
  echo "No config for index ${SLURM_ARRAY_TASK_ID}"
  exit 1
fi

# Optional: make W&B grouping consistent
export WANDB_PROJECT="dl25-muon"
export WANDB_RUN_GROUP="sweep_2026-01-16"
export WANDB_NAME="A${SLURM_ARRAY_JOB_ID}_T${SLURM_ARRAY_TASK_ID}"

echo "$CONFIG_LINE"

python train.py \
  --dataset=shakespeare_char \
  --compile \
  --log_interval 1 \
  --eval_interval 5 \
  --eval_iters 20 \
  --max_iters 200 \
  --block_size 256 \
  --device cuda \
  --out_dir out/muon_test \
  --lr_scale_rule None \
  --compute_hessian \
  $CONFIG_LINE