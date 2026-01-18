from collections import defaultdict
import os
import random
from pathlib import Path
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
from monitor import estimate_worstcase_adaptive_sharpness, estimate_preconditioned_eigenvalues

# Note: Ensure this matches your file structure.
try:
    from muon_optim.muon_fused import Muon
except ImportError:
    from muon import Muon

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
        "--learning_rate", type=float, default=0.05, help="Max learning rate"
    )
    parser.add_argument("--max_iters", type=int, default=301, help="Total iterations")
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--grad_clip", type=float, default=1.0)

    parser.add_argument(
        "--optimizer", type=str, default="muon",
        choices=["sgd", "adam", "muon", "baseline_a", "baseline_b", "baseline_c"],
        help="Optimizer to use"
    )
    # Muon Specifics
    parser.add_argument(
        "--muon_momentum", type=float, default=0.95, help="Momentum for Muon"
    )
    # NOTE: --muon_momentum also used for baseline optimizers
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
    parser.add_argument("--warmup_iters", type=int, default=50)
    parser.add_argument("--min_lr", type=float, default=1e-4)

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

    # Experiment
    parser.add_argument("--run_id", type=str, default=time.strftime("%Y%m%d-%H%M%S"), help="Run ID")
    parser.add_argument("--seed", type=int, default=None, help="Seed")
    parser.add_argument(
        "--use_wandb", action="store_true", help="Use Weights & Biases logging"
    )
    # NS plots
    parser.add_argument("--plot_ns_convergence",
                        action="store_true",
                        help="Plot NS convergence (not implemented)",)
    return parser.parse_args()


def seed_everything(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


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
                dataloader=hessian_dataloader,
                cuda=(device == "cuda"),
            )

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


def set_lr(optimizer, lr):
    try:
        optimizer.set_lr(lr)
    except AttributeError:
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr


def main():
    args = parse_args()
    os.makedirs(Path(args.out_dir), exist_ok=True)
    print("out_dir:", args.out_dir)
    if args.save_interval == 0:
        args.save_interval = args.max_iters - 1
    RUN_ID = args.run_id
    if args.seed is not None:
        seed_everything(args.seed)
        print(f"Using seed: {args.seed}")

    # --- DATASET PATH LOGIC ---
    if args.data_dir is None:
        args.data_dir = os.path.join("data", args.dataset)

    # --- WANDB CONFIG ---
    WANDB_LOG = args.use_wandb
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    project_name = "dl25-muon"
    group_name = os.getenv("WANDB_GROUP_NAME") or "general-group"
    run_name = os.getenv("WANDB_RUN_NAME") or f"run-{timestamp}"
    wandb_config = {
        "project": project_name,
        "group": group_name,
        "run_name": run_name,
        **vars(args),
    }
    if WANDB_LOG:
        import wandb

        wandb.init(
            project=project_name, group=group_name, name=run_name, config=wandb_config
        )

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
        else torch.amp.autocast(device_type="cuda", dtype=ptdtype) # type: ignore
    )
    scaler = torch.amp.GradScaler(enabled=(device != "cpu" and args.dtype == "float16")) # type: ignore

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
    adam_params = []

    for name, p in model.named_parameters():
        if p.requires_grad:
            # FILTER: Embeddings and Output Head (tied) must go to Adam
            is_embedding = any(k in name for k in ["wte", "wpe", "embed"])

            # CONDITION: Must be 2D and NOT an embedding to use Muon
            if p.ndim >= 2 and not is_embedding:
                muon_params.append((name, p))
            else:
                adam_params.append((name, p))

    print(f"Muon params: {len(muon_params)} tensors")
    print(f"Adam params: {len(adam_params)} tensors")

    adam_kwargs = {
        "lr": args.learning_rate,
        "betas": (args.beta1, args.beta2),
        "eps": 1e-8,
    }

    # NOTE: This is muon by default
    optarg = args.optimizer

    print(f"Using main optimizer: {optarg}")
    if optarg in ["muon", "baseline_b", "baseline_c"]:
        lr_scale_rule = args.lr_scale_rule if args.lr_scale_rule != "None" else None
        ns_steps = args.ns_steps

        # Note: baselines B and C are implemented as Muon
        if optarg == "baseline_b":
            # Normalize grad, do not Orthoganalize
            ns_steps = 0
        if optarg == "baseline_c":
            # Orthogonalize, then re-scale
            lr_scale_rule = "original-norm"

        print("Using Muon optimizer for applicable parameters.")
        optimizer = Muon(
            muon_params,
            adam_params=adam_params,
            lr=args.learning_rate,
            momentum=args.muon_momentum,
            ns_steps=ns_steps,
            lr_scale_rule=lr_scale_rule,
            adam_kwargs=adam_kwargs,
            args=args,
        )
    elif optarg == "baseline_a":
        # SDG + momentum
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=args.learning_rate,
            momentum=args.muon_momentum,
        )
    elif optarg == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate)
    elif optarg == "adam":
        optimizer = torch.optim.Adam(model.parameters(), **adam_kwargs)
    else:
        raise ValueError(f"Unknown optimizer: {optarg}")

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

    plot_data = defaultdict(list)
    
    for iter_num in range(args.max_iters):
        lr = get_lr(iter_num)

        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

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
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip) # type: ignore

        # 4. Step
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        # 5. Logging
        if iter_num % args.log_interval == 0:
            dt = time.time() - t0
            t0 = time.time()
            print(
                f"iter {iter_num}: loss {accum_loss:.4f}, time {dt*1000:.2f}ms, lr {lr:.2e}, accuracy {correct_predictions/total_predictions*100:.2f}%"
            )

        # 6. Evaluation and Checkpointing
        if (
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

                # Use smaller batch for Hessian to avoid OOM
                args.batch_size = 2

                # Clear gradients to ensure pure Hessian calculation
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()  # Clear cache

                # Compute (Returns tuple: sharpness, trace)
                sharpness, trace = get_hessian_wrapper(
                    model, args, train_data, val_data, device, num_batches=10
                )
                model.zero_grad(set_to_none=True)
                args.batch_size = old_batch_size
                
                # get_batch_fn = lambda split: get_batch(args, split, train_data, val_data, device)
           
                payload = {
                    "iter": iter_num,
                    "loss": losses["val"],
                    "loss_train": losses["train"],
                    "lr": lr,
                    "sharpness": sharpness,
                    "trace": trace,
                }
           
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
                    payload["wc_sharpness"] = wc_sharpness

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
                    payload["prec_eig"] = prec_eig

                # Update Plot Data
                for key in payload:
                    plot_data[key].append(payload[key])

                fname = f"hessian_metrics__{optarg}__{RUN_ID}.pkl"
                print(f"Saving Hessian metrics to {fname}")
                with open(os.path.join(args.out_dir, fname), "wb") as f:
                    pickle.dump(plot_data, f)

                if WANDB_LOG:
                    wandb.log(payload, step=iter_num, commit=False) # commit=False merges this with the main log


            # Detailed Logging
            msg = (
                f"EVAL: step {iter_num}, train {losses['train']:.4f}, val {losses['val']:.4f} "
            )
            if args.compute_hessian:
                msg += f"\n| pyHess: {sharpness:.2f} (t={t_hessian:.1f}s) "
            if args.wc_sharpness:
                msg += f"\n| WC Sharp: {wc_sharpness:.4f} (t={t_wc:.1f}s) "
            if args.precon_sharpness:
                msg += f"\n| Prec Eig: {prec_eig:.4f} (t={t_prec:.1f}s) "
            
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
                }
                ckpt_path = os.path.join(args.out_dir, f"ckpt_{RUN_ID}_{iter_num}.pt")
                print(f"Saving checkpoint to {ckpt_path}")
                torch.save(checkpoint, ckpt_path)

    if WANDB_LOG:
        wandb.finish() # type: ignore


if __name__ == "__main__":
    main()
