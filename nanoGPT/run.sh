#!/bin/bash
#SBATCH --job-name=muon_test
#SBATCH --time=00:15:00             # 15 minutes is enough for a test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12      
#SBATCH --gpus-per-node=1
#SBATCH --partition=debug           # Use 'debug' for quick tests, 'normal' for real runs
#SBATCH --output=logs/%x-%j.out     # Save logs to a folder
#SBATCH --account=large-sc-2

# 1. Load the System Environment (The "UENV" way)
# Make sure this matches the image you pulled (e.g., pytorch/v2.8.0)
uenv start pytorch/v2.8.0 --view=default

# 2. Activate your virtual environment
source ~/scratch/DL/muon_venv/bin/activate

# 3. Create log folder if missing
mkdir -p logs

# 4. Run the Training
# We disable compilation for the first test to make it start faster (debugging)
# We limit it to 100 iters so it finishes quickly
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
srun python train.py \
    --dataset=shakespeare_char \
    --compile=False \
    --eval_iters=20 \
    --log_interval=10 \
    --max_iters=100 \
    --batch_size=12 \
    --block_size=256 \
    --device=cuda