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
export OMP_NUM_THREADS=4

python train.py \
    --dataset=shakespeare_char \
    --compile=False \
    --eval_iters=20 \
    --log_interval=10 \
    --max_iters=100 \
    --batch_size=12 \
    --block_size=256 \
    --device=cuda
