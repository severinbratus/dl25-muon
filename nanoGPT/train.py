import os
import time
import math
import argparse
import numpy as np
import torch
import torch.nn.attention as attention  # Needed for Hessian compatibility
from contextlib import nullcontext
import pickle
from tqdm import tqdm

# Assumes model.py and the NEW muon.py are in the same folder
from model import GPTConfig, GPT

try:
    from monitor import (
        estimate_worstcase_adaptive_sharpness,
        estimate_preconditioned_eigenvalues,
    )
except ImportError:
    print("WARNING: monitor.py not found. Advanced metrics will fail if requested.")

# Note: Ensure this matches your file structure.
try:
    from muon_optim.muon_fused import Muon
except ImportError:
    from muon import Muon

# pyHessian
# try:
#     from pyhessian import hessian
# except ImportError:
#     print(
#         "WARNING: pyhessian not installed. Hessian computation will fail if requested."
#     )
#     hessian = None
from hessian_custom import hessian


def parse_args():
    parser = argparse.ArgumentParser(description="Train GPT with Muon Optimizer")

    # I/O
    parser.add_argument("--out_dir", type=str, default="out", help="Output directory")
    parser.add_argument(
        "--data_dir", type=str, default=None, help="Data directory override"
    )
    parser.add_argument(
        "--dataset", type=str, default="shakespeare", help="Dataset name"
    )
    parser.add_argument(
        "--eval_interval", type=int, default=10, help="Eval every N steps"
    )
    parser.add_argument("--log_interval", type=int, default=1, help="Log every N steps")
    parser.add_argument(
        "--eval_iters", type=int, default=5, help="Number of batches for eval"
    )
    parser.add_argument(
        "--save_interval", type=int, default=100, help="Save every N steps"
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
        "--grad_accum_steps",
        type=int,
        default=50,
        help="Gradient accumulation steps",
    )
    parser.add_argument(
        "--learning_rate", type=float, default=1e-4, help="Max learning rate"
    )
    parser.add_argument("--max_iters", type=int, default=100, help="Total iterations")
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--grad_clip", type=float, default=1.0)

    parser.add_argument(
        "--use_sgd",
        action="store_true",
        help="Use SGD for everything (no Muon or AdamW)",
    )
    # Muon Specifics
    parser.add_argument("--use_muon", action="store_true", help="Use Muon optimizer")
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

    # Hessian flags
    parser.add_argument(
        "--compute_hessian",
        action="store_true",
        help="Compute Hessian sharpness (pyHessian) during eval",
    )
    parser.add_argument(
        "--wc_sharpness",
        action="store_true",
        help="Compute Adaptive Worst-Case Sharpness (Monitor.py) during eval",
    )
    parser.add_argument(
        "--precon_sharpness",
        action="store_true",
        help="Compute Preconditioned Eigenvalues (Monitor.py) during eval",
    )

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
    
    # NS plots
    parser.add_argument("--plot_ns_convergence",
                        action="store_true",
                        help="Plot NS convergence (not implemented)",)
    return parser.parse_args()


# --- pyHessian Helper Classes & Functions ---


class GPTHessianAdapter(torch.nn.Module):
    """
    Wraps the GPT model to make it compatible with pyHessian.
    pyHessian expects a model that returns output for a criterion,
    but GPT returns (logits, loss).
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, y=None):
        # 1. Get logits from GPT: (Batch, 1, Vocab)
        logits, _ = self.model(x, y)

        return logits.reshape(-1, logits.size(-1))

    def __call__(self, *args, **kwds):
        return self.forward(*args, **kwds)


def get_hessian_metrics(model, args, train_data, val_data, device, num_batches=10):
    """
    Computes sharpness over 'num_batches' * 'args.batch_size' examples
    without increasing peak memory usage.
    """
    if hessian is None:
        return 0.0, 0.0

    # 1. Prepare many small batches
    hessian_dataloader = []
    for _ in range(num_batches):
        # reuse your existing get_batch logic
        bx, by = get_batch(args, "train", train_data, val_data, device)

        # Prepare targets for the adapter
        by = by.reshape(-1)

        hessian_dataloader.append((bx, by))

    # 2. Setup Adapter
    model_adapter = GPTHessianAdapter(model)
    criterion = torch.nn.CrossEntropyLoss()

    # 3. Compute
    # pyhessian iterates over the entire 'hessian_dataloader' list
    # and averages the results implicitly.
    try:
        with attention.sdpa_kernel(attention.SDPBackend.MATH):
            hessian_comp = hessian(
                model_adapter,
                criterion,
                dataloader=hessian_dataloader,  # Pass the list of batches
                cuda=(device == "cuda"),
            )

            # Now this eigenvalue represents the curvature over 200 examples (50*4)
            # but peak memory usage is still only that of batch_size=4
            top_eigenvalues, _ = hessian_comp.eigenvalues(top_n=1)
            return top_eigenvalues[0], np.mean(hessian_comp.trace())

    except Exception as e:
        print(f"Failed to compute Hessian: {e}")
        return 0.0, 0.0

def get_hessian_wrapper(model, args, train_data, val_data, device, num_batches=10):
    is_embedding = lambda name: any(k in name for k in ["wte", "wpe", "embed"])
    for name, param in model.named_parameters():
        if is_embedding(name):
            param.requires_grad = False

    outputs = get_hessian_metrics(
        model, args, train_data, val_data, device, num_batches
    )
    for name, param in model.named_parameters():
        if is_embedding(name):
            param.requires_grad = True
    return outputs

# --------------------------------------------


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
    print(f"Train data size: {train_data.size}")
    val_data = np.memmap(
        os.path.join(args.data_dir, "val.bin"), dtype=np.uint16, mode="r"
    )

    # Determine Vocab Size
    meta_path = os.path.join(args.data_dir, "meta.pkl")
    vocab_size = 50304  # fallback default
    if os.path.exists(meta_path):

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
            is_embedding = any(k in name for k in ["wte", "wpe", "embed"])

            # CONDITION: Must be 2D and NOT an embedding to use Muon
            if p.ndim >= 2 and not is_embedding:
                muon_params.append(p)
            else:
                adamw_params.append(p)

    print(f"Muon params: {len(muon_params)} tensors")
    print(f"AdamW params: {len(adamw_params)} tensors")

    adamw_kwargs = {
        "lr": args.learning_rate,
        "betas": (args.beta1, args.beta2),
        "weight_decay": args.weight_decay,
        "eps": 1e-8,
    }

    optimizer = Muon(
        muon_params,
        adamw_params=adamw_params,
        lr=args.learning_rate,
        momentum=args.muon_momentum,
        ns_steps=args.ns_steps,
        lr_scale_rule=args.lr_scale_rule if args.lr_scale_rule != "None" else None,
        adamw_kwargs=adamw_kwargs,
    )

    if not args.use_muon:
        if args.use_sgd:
            print("Using SGD for all parameters.")
            optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate)
        else:
            print("Using AdamW for all parameters.")
            optimizer = torch.optim.AdamW(model.parameters(), **adamw_kwargs)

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

    plot_data = {
        "iter": [],
        "loss": [],
        "lr": [],
        "sharpness": [],
        "trace": [],
        "wc_sharpness": [],
        "prec_eig": [],
    }

    for iter_num in range(args.max_iters):
        correct_predictions = 0
        total_predictions = 0

        accum_loss = 0.0
        # 2. Forward Backward (with Grad Accumulation)
        for micro_step in range(args.grad_accum_steps):
            with ctx:
                logits, loss = model(X, Y)
                loss = loss / args.grad_accum_steps  # Scale loss
                accum_loss += loss.item()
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
            dt = time.time() - t0
            t0 = time.time()
            print(
                f"iter {iter_num}: loss {accum_loss:.4f}, time {dt*1000:.2f}ms, lr {args.learning_rate:.2e}, accuracy {correct_predictions/total_predictions*100:.2f}%"
            )

        # 6. Evaluation and Checkpointing
        if iter_num > 0 and (
            iter_num % args.eval_interval == 0 or iter_num % args.save_interval == 0
        ):
            losses = estimate_loss(model, args, train_data, val_data, ctx)
            
            # 1. pyHessian
            sharpness = -1.0
            trace = -1.0
            t_hessian = 0.0
            if args.compute_hessian:
                t_start = time.time()
                old_batch_size = args.batch_size
                args.batch_size = 2
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                sharpness, trace = get_hessian_wrapper(
                    model, args, train_data, val_data, device, num_batches=1
                )
                model.zero_grad(set_to_none=True)
                args.batch_size = old_batch_size
                t_hessian = time.time() - t_start

            # 2. Adaptive Worst-Case Sharpness
            wc_sharpness = -1.0
            t_wc = 0.0
            if args.wc_sharpness:
                t_start = time.time()
                batch_fn = lambda split: get_batch(args, split, train_data, val_data, device)
                
                wc_sharpness = estimate_worstcase_adaptive_sharpness(
                    model, batch_fn, device, n_batches=2, rho=0.01
                )
                
                t_wc = time.time() - t_start

            # 3. Preconditioned Eigenvalues
            prec_eig = -1.0
            t_prec = 0.0
            if args.precon_sharpness:
                t_start = time.time()
                batch_fn = lambda split: get_batch(args, split, train_data, val_data, device)
                
                prec_eig = estimate_preconditioned_eigenvalues(
                    model, optimizer, batch_fn, device, n_iter=10
                )
                t_prec = time.time() - t_start

            # Update Plot Data
            plot_data["iter"].append(iter_num)
            plot_data["loss"].append(losses["val"])
            plot_data["lr"].append(args.learning_rate)
            plot_data["sharpness"].append(sharpness)
            plot_data["trace"].append(trace)
            plot_data["wc_sharpness"].append(wc_sharpness)
            plot_data["prec_eig"].append(prec_eig)

            with open(os.path.join(args.out_dir, "hessian_metrics.pkl"), "wb") as f:
                pickle.dump(plot_data, f)

            # Detailed Logging
            msg = (
                f"EVAL: step {iter_num}, train {losses['train']:.4f}, val {losses['val']:.4f} "
            )
            if args.compute_hessian:
                msg += f"| pyHess: {sharpness:.2f} (t={t_hessian:.1f}s) "
            if args.wc_sharpness:
                msg += f"| WC Sharp: {wc_sharpness:.4f} (t={t_wc:.1f}s) "
            if args.precon_sharpness:
                msg += f"| Prec Eig: {prec_eig:.4f} (t={t_prec:.1f}s) "
            
            print(msg)

            # Save Checkpoint
            if iter_num % args.save_interval == 0:
                checkpoint = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "args": vars(args),
                    "iter_num": iter_num,
                    "sharpness": sharpness,
                    "trace": trace,
                    "wc_sharpness": wc_sharpness,
                    "prec_eig": prec_eig,
                }
                ckpt_path = os.path.join(args.out_dir, f"ckpt_{iter_num}.pt")
                print(f"Saving checkpoint to {ckpt_path}")
                torch.save(checkpoint, ckpt_path)


if __name__ == "__main__":
    main()