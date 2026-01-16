import os
import time
import math
import argparse
import numpy as np
import torch
import torch.nn.attention as attention  # Needed for Hessian compatibility
from contextlib import nullcontext
import pickle

# Assumes model.py and the NEW muon.py are in the same folder
from model import GPTConfig, GPT
from monitor import estimate_worstcase_adaptive_sharpness, estimate_preconditioned_eigenvalues

# Note: Ensure this matches your file structure.
try:
    from muon_optim.muon_fused import Muon
except ImportError:
    from muon import Muon

# pyHessian
try:
    from pyhessian import hessian
except ImportError:
    print(
        "WARNING: pyhessian not installed. Hessian computation will fail if requested."
    )
    hessian = None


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

    def forward(self, x):
        # 1. Get logits from GPT: (Batch, Time, Vocab)
        logits, _ = self.model(x)

        # 2. Extract last token logits: (Batch, Vocab)
        #    This matches the target shape (Batch,) used in get_hessian_metrics
        return logits[:, -1, :]


def get_hessian_metrics(model, inputs, targets, device):
    """
    Calculates the top eigenvalue (sharpness) and Trace (average curvature).
    """
    if hessian is None:
        print("Error: pyhessian not installed.")
        return 0.0, 0.0

    # 1. Setup Adapter and Criterion
    model_adapter = GPTHessianAdapter(model)
    criterion = torch.nn.CrossEntropyLoss()

    # 2. Focus on last token prediction (Batch, )
    #    The Adapter returns (Batch, Vocab) so targets must be (Batch)
    if targets.ndim > 1:
        targets = targets[:, -1]

    hessian_dataloader = [(inputs, targets)]

    # 3. Compute with Flash Attention DISABLED
    #    We force the 'MATH' backend to ensure double-backward (2nd derivative) works.
    try:
        with attention.sdpa_kernel(attention.SDPBackend.MATH):
            hessian_comp = hessian(
                model_adapter,
                criterion,
                dataloader=hessian_dataloader,
                cuda=(device == "cuda"),
            )

            print("Computing Hessian metrics... (this is slow)")
            
            # A. Top Eigenvalue (Sharpness)
            # top_n=1 returns a list, we take the first element
            top_eigenvalues, _ = hessian_comp.eigenvalues(top_n=1)
            sharpness = top_eigenvalues[0]

            # B. Trace (Average Curvature)
            # Returns a list of estimates (Hutchinson method), we take the mean
            trace_estimates = hessian_comp.trace()
            trace = np.mean(trace_estimates)

            return sharpness, trace

    except Exception as e:
        print(f"Failed to compute Hessian: {e}")
        return 0.0, 0.0


# --------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(description="Train GPT with Muon Optimizer")

    # I/O
    parser.add_argument("--out_dir", type=str, default="out", help="Output directory")
    parser.add_argument(
        "--data_dir", type=str, default=None, help="Data directory override"
    )
    parser.add_argument(
        "--dataset", type=str, default="shakespeare_char", help="Dataset name"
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
        "--grad_accum_steps", type=int, default=40, help="Gradient accumulation steps"
    )
    parser.add_argument(
        "--learning_rate", type=float, default=1e-4, help="Initial/Max learning rate"
    )
    parser.add_argument("--max_iters", type=int, default=100, help="Total iterations")
    parser.add_argument("--weight_decay", type=float, default=0.1)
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
    parser.add_argument("--warmup_iters", type=int, default=2000)
    parser.add_argument("--min_lr", type=float, default=6e-5)

    # Hessian Flag
    parser.add_argument(
        "--compute_hessian",
        action="store_true",
        help="Compute Hessian sharpness during eval",
    )
    parser.add_argument(
        "--compute_hessian_precond",
        action="store_true",
        help="Compute Hessian precond sharpness during eval",
    )
    parser.add_argument(
        "--compute_hessian_adaptive",
        action="store_true",
        help="Compute Hessian adaptive sharpness during eval",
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
    parser.add_argument("--run_id", type=str, default=None, help="Run ID")
    parser.add_argument("--seed", type=int, default=None, help="Seed")
    parser.add_argument(
        "--use_wandb", action="store_true", help="Use Weights & Biases logging"
    )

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


def set_lr(optimizer, lr):
    try:
        optimizer.set_lr(lr)
    except AttributeError:
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.save_interval == 0:
        args.save_interval = args.max_iters - 1
    RUN_ID = args.run_id if args.run_id else time.strftime("%Y%m%d-%H%M%S")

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

    # NOTE: This is muon by default
    optarg = args.optimizer

    print(f"Using main optimizer: {optarg}")
    if optarg in ["muon", "baseline_b", "baseline_c"]:
        # Note: baselines B and C are implemented as Muon
        kwargs = {}
        if optarg == "baseline_b":
            # Normalize grad, do not Orthoganalize
            kwargs["ns_steps"] = 0
        if optarg == "baseline_c":
            # Orthogonalize, then re-scale
            kwargs["lr_scale_rule"] = "original-norm"

        print("Using Muon optimizer for applicable parameters.")
        optimizer = Muon(
            muon_params,
            adamw_params=adamw_params,
            lr=args.learning_rate,
            momentum=args.muon_momentum,
            ns_steps=args.ns_steps,
            lr_scale_rule=args.lr_scale_rule if args.lr_scale_rule != "None" else None,
            adamw_kwargs=adamw_kwargs,
            **kwargs,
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
        optimizer = torch.optim.AdamW(model.parameters(), **adamw_kwargs)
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

    plot_data = {
        "iter": [],
        "loss": [],
        "lr": [],
        "sharpness": [],
        "trace": [],
    }

    lr = args.learning_rate
    print(f"{lr=}")
    set_lr(optimizer, lr)
    for iter_num in range(args.max_iters):
        # 1. Update Learning Rate
        # lr = get_lr(iter_num)
        ### FIXME make a flag for this
        ## if iter_num > 0 and iter_num % 50 == 0:
        ##     lr *= 0.5
        ##     set_lr(optimizer, lr)
        # for param_group in optimizer.param_groups:
        #     param_group["lr"] = lr
        # lr *= 0.99  # Simple decay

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
                f"iter {iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms, lr {lr:.2e}, accuracy {correct_predictions/total_predictions*100:.2f}%"
            )

        # 6. Evaluation and Checkpointing
        if iter_num > 0 and (
            iter_num % args.eval_interval == 0 or iter_num % args.save_interval == 0
        ):
            losses = estimate_loss(model, args, train_data, val_data, ctx)

            # --- HESSIAN METRICS ---
            sharpness = -1.0
            trace = -1.0
            if args.compute_hessian and iter_num % args.eval_interval == 0:
                old_batch_size = args.batch_size
                # Use smaller batch for Hessian to avoid OOM
                args.batch_size = 4 
                
                # Use a fresh batch from validation set
                hx, hy = get_batch(args, "val", train_data, val_data, device)
                
                # Clear gradients to ensure pure Hessian calculation
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache() # Clear cache
                
                # Compute (Returns tuple: sharpness, trace)
                sharpness, trace = get_hessian_metrics(model, hx, hy, device)
                
                get_batch_fn = lambda split: get_batch(args, split, train_data, val_data, device)
           
                payload = {
                    "iter": iter_num,
                    "loss": losses["val"],
                    "lr": lr,
                    "sharpness": sharpness,
                    "trace": trace,
                }
                for key in payload:
                    plot_data[key].append(payload[key])
                
                if args.compute_hessian_adaptive:
                    # Measure Adaptive Worst Case Sharpness from https://proceedings.mlr.press/v202/andriushchenko23a/andriushchenko23a.pdf
                    sharpness_adaptive = estimate_worstcase_adaptive_sharpness(
                        model, 
                        get_batch_fn, 
                        device, 
                        n_batches=1, 
                        rho=0.05, 
                        adaptive=True
                    )
                    payload["sharpness_adaptive"] = sharpness_adaptive
                    print(f"Adaptive sharpness: {sharpness_adaptive:.4f}")
                
                if args.compute_hessian_precond:
                    # Estimate sharpness of preconditioned hessian corresponding to the muon implementation (see monitor.py for derivation)
                    sharpness_muon_precond = estimate_preconditioned_eigenvalues(
                        model,    
                        optimizer, 
                        get_batch_fn, 
                        device, 
                        n_iter=30,    
                        sigma=2e-3    # Perturbation size
                    )
                    payload["sharpness_muon_precond"] = sharpness_muon_precond
                    print(f"Muon prec. sharpness: {sharpness_muon_precond}")

                # Restore
                model.zero_grad(set_to_none=True)
                args.batch_size = old_batch_size
            
                if WANDB_LOG:
                    wandb.log(payload, step=iter_num, commit=False) # commit=False merges this with the main log

                with open(os.path.join(args.out_dir, f"hessian_metrics_{RUN_ID}.pkl"), "wb") as f:
                    pickle.dump(plot_data, f)


            print(
                f"EVAL: step {iter_num}, train loss {losses['train']:.4f}, val loss {losses['val']:.4f}, sharpness {sharpness:.4f}, trace {trace:.4f}"
            )

            # Save Checkpoint
            if iter_num % args.save_interval == 0:
                checkpoint = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "args": vars(args),
                    "iter_num": iter_num,
                    "sharpness": sharpness,
                    "trace": trace
                }
                ckpt_path = os.path.join(args.out_dir, f"ckpt_{iter_num}.pt")
                print(f"Saving checkpoint to {ckpt_path}")
                torch.save(checkpoint, ckpt_path)

    if WANDB_LOG:
        wandb.finish() # type: ignore


if __name__ == "__main__":
    main()
