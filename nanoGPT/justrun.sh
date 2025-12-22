#!/bin/bash
# Check the params!
python train.py \
    --dataset=shakespeare_char \
    --compile=False \
    --eval_iters=20 \
    --eval_interval=10 \
    --log_interval=10 \
    --max_iters=100 \
    --batch_size=12 \
    --block_size=256 \
    --n_layer=2 \
    --n_head=2 \
    --device=cuda
