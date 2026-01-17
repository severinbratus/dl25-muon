#!/usr/bin/env python3
"""
make_manifest.py

Generates manifest.tsv where each line is a full set of CLI args for one run,
following:

for lr in lr_range:
  for bsize in bsize_range:
    for optimizer in [baseline, adam, muon]:
      for optimizer-specific hyperparam combos:
        for n_sample_times:
          emit one run line

Output format:
Each line is TAB-separated tokens like: "--lr=3e-4\t--batch_size=12\t--optimizer=adam\t--beta1=0.9\t..."

This plays nicely with Slurm array runner:
  CONFIG_LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" manifest.tsv)
  python train.py ... $CONFIG_LINE
"""

from __future__ import annotations

import hashlib
from itertools import product
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


# -----------------------
# Define ranges here
# -----------------------

# Learning rates
LR_RANGE: List[float] = [
    0.02
    # 1e-2,
    # # 3e-3,
    # 1e-3,
    # # 3e-4,
    # 1e-4,
    # # 3e-5,
    # 1e-5,
    # # 3e-6,
    # 1e-6
]


# Batch sizes
BSIZE_RANGE: List[int] = [12]
# BSIZE_RANGE: List[int] = [6, 12]

# How many repeated samples (e.g., different seeds) per config
N_SAMPLE_TIMES: int = 1
SEEDS: List[int] = list(range(N_SAMPLE_TIMES))

# Optimizers
OPTIMIZERS: List[str] = [
    "muon",
    "adam",
    "baseline_a",
    "baseline_b",
    "baseline_c",
]

# Muon optimizer hyperparams
MU_RANGE: List[float] = [0.95]
# Baseline optimizer hyperparams same as Muon

# Adam "standard" hyperparams (fixed)
ADAM_BETA1: float = 0.9
ADAM_BETA2: float = 0.999
# ADAM_EPS: float = 1e-8
ADAM_WEIGHT_DECAY: float = 0.0  # change if you use AdamW semantics



# -----------------------
# Helpers
# -----------------------

def stable_run_id(kv_items: List[Tuple[str, str]], n: int = 10) -> str:
    """
    Create a stable short hash from sorted key-value pairs.
    Useful as --run_id, and for W&B naming/dedup.
    """
    payload = "|".join(f"{k}={v}" for k, v in sorted(kv_items))
    h = hashlib.sha1(payload.encode("utf-8")).hexdigest()
    return h[:n]


def fmt_value(v) -> str:
    """Format values deterministically for IDs and CLI flags."""
    if isinstance(v, float):
        # Use a compact, stable float formatting (avoid 0.3000000004)
        return f"{v:.10g}"
    return str(v)


def to_cli_tokens(args: Dict[str, object]) -> List[str]:
    """Convert dict to sorted CLI tokens like --key=value."""
    tokens = [f"--{k}={fmt_value(v)}" for k, v in args.items()]
    return tokens


# -----------------------
# Hyperparam combos per optimizer
# -----------------------

# def baseline_hparam_combos() -> Iterable[Dict[str, object]]:
#     for mu in MU_RANGE:
#         yield {"mu": mu}


def adam_hparam_combos() -> Iterable[Dict[str, object]]:
    # "Assume standard adam hyperparams" => single combo
    yield {
        "beta1": ADAM_BETA1,
        "beta2": ADAM_BETA2,
        # "eps": ADAM_EPS,
        # "weight_decay": ADAM_WEIGHT_DECAY,
    }


def muon_hparam_combos() -> Iterable[Dict[str, object]]:
    for mu in MU_RANGE:
        yield {"muon_momentum": mu}


def hparam_combos_for(optimizer: str) -> Iterable[Dict[str, object]]:
    if "baseline" in optimizer:
        return muon_hparam_combos()
    if optimizer == "adam":
        return adam_hparam_combos()
    if optimizer == "muon":
        return muon_hparam_combos()
    raise ValueError(f"Unknown optimizer: {optimizer}")


# -----------------------
# Manifest generation
# -----------------------

def generate_runs() -> Iterable[Dict[str, object]]:
    """
    Yield argument dictionaries for each run.
    Keys should match your train.py argparse names.
    """
    for optimizer, batch_size, lr in product(OPTIMIZERS, BSIZE_RANGE, LR_RANGE):
        for hps in hparam_combos_for(optimizer):
            for seed in SEEDS:
                args: Dict[str, object] = {
                    "optimizer": optimizer,
                    "batch_size": batch_size,
                    "learning_rate": lr,
                    **hps,
                    "seed": seed,
                }

                # Add a stable run_id derived from config (including seed)
                kv = [(k, fmt_value(v)) for k, v in args.items()]
                args["run_id"] = stable_run_id(kv)

                yield args


def write_manifest(path: Path) -> int:
    lines: List[str] = []
    for args in generate_runs():
        tokens = to_cli_tokens(args)
        # TSV: each token is its own column; also works fine as whitespace-separated in bash
        lines.append("\t".join(tokens))

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def main() -> None:
    from sys import argv
    FNAME = argv[1] if len(argv) > 1 else "manifest.tsv"
    out = Path(FNAME)
    n = write_manifest(out)
    print(f"Wrote {n} runs to {out.resolve()}")


if __name__ == "__main__":
    main()
