#!/bin/bash
#SBATCH --job-name=muon_test
#SBATCH --time=00:15:00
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
    --dataset shakespeare_char \
    --eval_interval 5 \
    --log_interval 1 \
    --max_iters 200 \
    --batch_size 12 \
    --block_size 256 \
    --device cuda \
    --out_dir out/muon_test \
    --lr_scale_rule keller-jordan \
    --compute_hessian \
    # --use_muon \
    --use_sgd \
