import os
import time
import math
import argparse
import numpy as np
import torch
from contextlib import nullcontext

# Assumes model.py and the NEW muon.py are in the same folder
from model import GPTConfig, GPT
from muon_optim.muon_fused import Muon


def parse_args():
    parser = argparse.ArgumentParser(description="Train GPT with Muon Optimizer")

    # I/O
    parser.add_argument("--out_dir", type=str, default="out", help="Output directory")
    # CHANGED: Default is None so we can infer it from --dataset later
    parser.add_argument(
        "--data_dir", type=str, default=None, help="Data directory override"
    )
    parser.add_argument(
        "--dataset", type=str, default="shakespeare_char", help="Dataset name"
    )
    parser.add_argument(
        "--eval_interval", type=int, default=1, help="Eval every N epochs"
    )
    parser.add_argument(
        "--log_interval", type=int, default=1, help="Log every N epochs"
    )
    parser.add_argument(
        "--eval_iters", type=int, default=5, help="Number of batches for eval"
    )
    parser.add_argument(
        "--save_interval", type=int, default=10, help="Save every N epochs"
    )

    # Model Config
    parser.add_argument("--n_layer", type=int, default=12)
    parser.add_argument("--n_head", type=int, default=12)
    parser.add_argument("--n_embd", type=int, default=768)
    parser.add_argument("--block_size", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--bias", action="store_true", help="Enable bias in LayerNorms/Linear"
    )

    # Optimization
    parser.add_argument("--batch_size", type=int, default=12, help="Micro-batch size")
    parser.add_argument(
        "--grad_accum_steps", type=int, default=40, help="Gradient accumulation steps"
    )
    parser.add_argument(
        "--learning_rate", type=float, default=6e-4, help="Max learning rate"
    )
    parser.add_argument("--max_iters", type=int, default=100, help="Total epochs")
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--grad_clip", type=float, default=1.0)

    # Muon Specifics
    parser.add_argument(
        "--muon_momentum", type=float, default=0.95, help="Momentum for Muon"
    )
    parser.add_argument(
        "--ns_steps", type=int, default=5, help="Newton-Schulz iterations"
    )
    parser.add_argument(
        "--lr_scale_rule",
        type=str,
        default="keller-jordan",
        choices=["keller-jordan", "moonshot", "None"],
    )

    # LR Schedule
    parser.add_argument("--warmup_iters", type=int, default=2000)
    parser.add_argument("--min_lr", type=float, default=6e-5)

    # System
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["float32", "bfloat16", "float16"],
    )
    parser.add_argument("--compile", action="store_true", help="Use torch.compile")

    return parser.parse_args()


def get_batch(args, split, train_data, val_data, device):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - args.block_size, (args.batch_size,))
    x = torch.stack(
        [torch.from_numpy((data[i : i + args.block_size]).astype(np.int64)) for i in ix]
    )
    y = torch.stack(
        [
            torch.from_numpy((data[i + 1 : i + 1 + args.block_size]).astype(np.int64))
            for i in ix
        ]
    )

    if args.device == "cuda":
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(
            device, non_blocking=True
        )
    else:
        x, y = x.to(device), y.to(device)
    return x, y


@torch.no_grad()
def estimate_loss(model, args, train_data, val_data, ctx):
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(args.eval_iters)
        for k in range(args.eval_iters):
            X, Y = get_batch(args, split, train_data, val_data, args.device)
            with ctx:
                logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


def get_tp(logits, targets):
    """
    Compute number of correct predictions in the last token.
    """
    preds = torch.argmax(logits, dim=-1)
    correct = (preds[:, -1] == targets[:, -1]).float()
    return correct.sum()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # --- DATASET PATH LOGIC ---
    # If data_dir is not provided, infer it from the dataset name
    if args.data_dir is None:
        args.data_dir = os.path.join("data", args.dataset)

    print(f"Loading data from: {args.data_dir}")

    # Setup Device and Precision
    torch.manual_seed(1337)
    device = args.device
    ptdtype = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[args.dtype]
    ctx = (
        nullcontext()
        if device == "cpu"
        else torch.amp.autocast(device_type="cuda", dtype=ptdtype)
    )
    scaler = torch.amp.GradScaler(enabled=(device != "cpu" and args.dtype == "float16"))

    # Load Data
    data_path = os.path.join(args.data_dir, "train.bin")
    train_data = np.memmap(data_path, dtype=np.uint16, mode="r")
    val_data = np.memmap(
        os.path.join(args.data_dir, "val.bin"), dtype=np.uint16, mode="r"
    )

    # Determine Vocab Size
    # For shakespeare_char, this should find the meta.pkl and set vocab_size to ~65
    meta_path = os.path.join(args.data_dir, "meta.pkl")
    vocab_size = 50304  # fallback default
    if os.path.exists(meta_path):
        import pickle

        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        vocab_size = meta["vocab_size"]
        print(f"Found vocab_size = {vocab_size} (loaded from {meta_path})")
    else:
        print(
            f"WARNING: No meta.pkl found at {meta_path}, using default vocab_size={vocab_size}"
        )

    # Initialize Model
    print("Initializing model...")
    gptconf = GPTConfig(
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        block_size=args.block_size,
        dropout=args.dropout,
        bias=args.bias,
        vocab_size=vocab_size,
    )
    model = GPT(gptconf)
    model.to(device)

    # --- OPTIMIZER SETUP ---
    print("Configuring Optimizer...")
    muon_params = []
    adamw_params = []

    for name, p in model.named_parameters():
        if p.requires_grad:
            # FILTER: Embeddings and Output Head (tied) must go to AdamW
            # "wte" = Token Embeddings, "wpe" = Positional Embeddings
            is_embedding = any(k in name for k in ["wte", "wpe", "embed"])

            # CONDITION: Must be 2D and NOT an embedding to use Muon
            if p.ndim >= 2 and not is_embedding:
                muon_params.append(p)
            else:
                adamw_params.append(p)

    print(f"Muon params: {len(muon_params)} tensors")
    print(f"AdamW params: {len(adamw_params)} tensors")

    # Define arguments for the internal AdamW
    adamw_kwargs = {
        "lr": args.learning_rate,
        "betas": (args.beta1, args.beta2),
        "weight_decay": args.weight_decay,
        "eps": 1e-8,
    }

    # Initialize Muon with the updated signature
    optimizer = Muon(
        muon_params,
        adamw_params=adamw_params,
        lr=args.learning_rate,
        momentum=args.muon_momentum,
        ns_steps=args.ns_steps,
        lr_scale_rule=args.lr_scale_rule if args.lr_scale_rule != "None" else None,
        adamw_kwargs=adamw_kwargs,
    )

    if args.compile:
        print("Compiling model...")
        model = torch.compile(model)

    # LR Scheduler (Cosine)
    def get_lr(it):
        if it < args.warmup_iters:
            return args.learning_rate * (it + 1) / (args.warmup_iters + 1)
        if it > args.max_iters:
            return args.min_lr
        decay_ratio = (it - args.warmup_iters) / (args.max_iters - args.warmup_iters)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return args.min_lr + coeff * (args.learning_rate - args.min_lr)

    # Training Loop
    X, Y = get_batch(args, "train", train_data, val_data, device)
    t0 = time.time()

    for iter_num in range(args.max_iters):
        # 1. Update Learning Rate
        lr = get_lr(iter_num)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        correct_predictions = 0
        total_predictions = 0

        # 2. Forward Backward (with Grad Accumulation)
        for micro_step in range(args.grad_accum_steps):
            with ctx:
                logits, loss = model(X, Y)
                loss = loss / args.grad_accum_steps  # Scale loss
                correct_predictions += get_tp(logits, Y)
                total_predictions += Y.size(0)

            # Async prefetch
            X, Y = get_batch(args, "train", train_data, val_data, device)

            # Backward
            scaler.scale(loss).backward()

        # 3. Clip Gradients
        if args.grad_clip != 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        # 4. Step
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        # 5. Logging
        if iter_num % args.log_interval == 0:
            lossf = loss.item() * args.grad_accum_steps
            dt = time.time() - t0
            t0 = time.time()

            print(
                f"iter {iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms, lr {lr:.2e}, accuracy {correct_predictions/total_predictions*100:.4f}%"
            )

        # 6. Evaluation
        if iter_num > 0 and iter_num % args.eval_interval == 0:
            losses = estimate_loss(model, args, train_data, val_data, ctx)
            print(
                f"EVAL: step {iter_num}, train loss {losses['train']:.4f}, val loss {losses['val']:.4f}"
            )
        if iter_num > 0 and iter_num % args.save_interval == 0:
            # Save Checkpoint
            checkpoint = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "args": vars(args),
                "iter_num": iter_num,
            }
            torch.save(checkpoint, os.path.join(args.out_dir, f"ckpt_{iter_num}.pt"))


if __name__ == "__main__":
    main()
