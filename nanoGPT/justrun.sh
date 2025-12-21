python train.py \
    --dataset=shakespeare_char \
    --compile=False \
    --eval_iters=20 \
    --log_interval=10 \
    --max_iters=100 \
    --batch_size=12 \
    --block_size=256 \
    --device=cuda
