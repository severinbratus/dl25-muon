#!/bin/bash
#SBATCH --job-name=muon_test
#SBATCH --time=00:40:00
#SBATCH --account=deep_learning
#SBATCH --output=logs/%x-%j.out

# 1. Load Modules / Conda
source ~/miniconda3/etc/profile.d/conda.sh
conda activate muongpt

# 2. Create log folder
mkdir -p logs

# 3. Run Training
export OMP_NUM_THREADS=8

# Updated to use standard argparse flags
python train.py \
    --dataset shakespeare \
    --eval_interval 5 \
    --log_interval 1 \
    --max_iters 16 \
    --batch_size 12 \
    --block_size 256 \
    --device cuda \
    --out_dir out/muon_test \
    --lr_scale_rule None \
    --compute_hessian \
    --wc_sharpness \
