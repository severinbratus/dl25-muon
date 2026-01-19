from pathlib import Path
from typing import Any
import torch
import math
import pandas as pd
from torch.optim import Optimizer
import matplotlib.pyplot as plt
import pickle

# Global DataFrame to store metrics
metrics_df = pd.DataFrame(
    columns=[
        "cond_val",
        "frob_ns_m",
        "frob_ortho_m",
        "frob_ns_ortho",
        "num_ones",
        "step_idx",
        "true_rank",
        "params_size",
        "name",
    ]
)


class LivePlotter:
    """
    Manages the matplotlib figure for live updates of Newton-Schulz performance.
    """

    def __init__(self):
        plt.ion()  # Turn on interactive mode
        self.fig, self.axs = plt.subplots(5, 1, figsize=(8, 20))
        self.fig.tight_layout(pad=4.0)

    def update_plot(self):
        global metrics_df
        if metrics_df.empty:
            return

        # Filter out extreme outliers for visualization stability
        df = metrics_df[metrics_df["cond_val"] < 1000].copy()
        if df.empty:
            return

        # Clear axes
        for ax in self.axs:
            ax.clear()

        # Grouping by name allows multiple parameters to be visualized together
        for name, group in df.groupby("name"):
            # Plot 1: Condition Number
            self.axs[0].scatter(group.index, group["cond_val"], label=name, s=10)
            self.axs[0].set_title("Condition Number (Spectral Whiteness)")

            # Plot 2: Frobenius 1
            self.axs[1].scatter(group.index, group["frob_ns_m"], s=10)
            self.axs[1].set_title("Frobenius 1 (NS ortho vs Momentum)")

            # Plot 3: Numerical Rank
            self.axs[2].scatter(group.index, group["num_ones"], s=10)
            self.axs[2].set_title("Numerical Rank (Normalized > 0.5)")

            # Plot 4: Frobenius 2
            self.axs[3].scatter(group.index, group["frob_ortho_m"], s=10)
            self.axs[3].set_title("Frobenius 2 (True Ortho vs Momentum)")

            # Plot 5: Frobenius 3
            self.axs[4].scatter(group.index, group["frob_ns_ortho"], s=10)
            self.axs[4].set_title("Frobenius 3 (True Ortho vs NS Ortho)")

        self.axs[0].set_ylabel("Cond #")
        self.axs[1].set_ylabel("Norm Diff")
        self.axs[2].set_ylabel("Rank Count")
        self.axs[3].set_ylabel("Norm Diff")
        self.axs[4].set_ylabel("Norm Diff")
        self.axs[4].set_xlabel("Logged Entry")

        # Redraw
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.pause(0.001)


def newton_schulz(G, steps=10, eps=1e-7):
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float() if G.device.type == "cpu" else G.bfloat16()
    X /= X.norm() + eps
    if G.size(0) > G.size(1):
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X.to(G.dtype)


def get_true_orthogonal(A):
    U, S, Vh = torch.linalg.svd(A, full_matrices=False)
    return U @ Vh


class Muon(Optimizer):
    def __init__(
        self,
        muon_params,
        adam_params=None,
        lr=0.02,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        lr_scale_rule: Any = "keller-jordan",
        plot_every=0,
        adam_kwargs={},
        args={},
        **extra_kwargs,
    ):
        muon_params_list = list(muon_params)
        # Assuming muon_params is passed as list of (name, param)
        self.param_names_map = {id(p): name for name, p in muon_params_list}

        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            lr_scale_rule=lr_scale_rule,
        )
        super().__init__([p for name, p in muon_params_list], defaults)

        self.lr = lr
        self.plot_every = plot_every
        self.steps_taken = 0
        self.plotter = LivePlotter() if plot_every > 0 else None
        self.adam = (
            torch.optim.Adam([p for name, p in adam_params], fused=True, **adam_kwargs)
            if adam_params
            else None
        )
        self.args = args
        self.extra_kwargs = extra_kwargs

    def step(self, closure=None):
        loss = closure() if closure else None
        for group in self.param_groups:
            self._step_muon_group(group, self.steps_taken)
            self.save_metrics()
        if self.adam:
            self.adam.step()
        self.steps_taken += 1
        if self.plotter and self.steps_taken % self.plot_every == 0:
            self.plotter.update_plot()
        return loss
    
    def save_metrics(self):
        args = self.args
        path = Path(args.out_dir) / f"muon_metrics__{args.optimizer}__{args.run_id}.pkl"
        print(f"Saving Muon metrics to {path}")
        metrics_df.to_pickle(path)


    def _step_muon_group(self, group, step_idx):
        global metrics_df
        lr, momentum, nesterov, ns_steps, scale_rule = (
            self.lr,
            group["momentum"],
            group["nesterov"],
            group["ns_steps"],
            group["lr_scale_rule"],
        )

        for p in group["params"]:
            if p.grad is None:
                continue
            name = self.param_names_map.get(id(p), "unknown")
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(p.grad)

            buf = state["momentum_buffer"]
            buf.mul_(momentum).add_(p.grad)
            g = p.grad.add(buf, alpha=momentum) if nesterov else buf
            g_flat = g.view(g.size(0), -1) if g.ndim > 2 else g

            if ns_steps == -1:
                ns_steps = 20 if "attn.c_proj" in name else 5
                print(f"Using variable ns_steps for {name} : {ns_steps}")
            g_ortho = newton_schulz(g_flat, steps=ns_steps)

            with torch.no_grad():
                s_vals = torch.linalg.svdvals(g_ortho.float())
                num_ones = (s_vals > 0.5).sum().item() / min(
                    g_flat.size(0), g_flat.size(1)
                )
                true_ortho = get_true_orthogonal(g_flat.float())

                # Log to DataFrame
                new_row = pd.DataFrame(
                    [
                        {
                            "cond_val": (s_vals[0] / (s_vals[-1] + 1e-12)).item(),
                            "frob_ns_m": torch.norm(g_ortho - g_flat, p="fro").item(),
                            "frob_ortho_m": torch.norm(
                                true_ortho - g_flat.float(), p="fro"
                            ).item(),
                            "frob_ns_ortho": torch.norm(
                                true_ortho - g_ortho.float(), p="fro"
                            ).item(),
                            "num_ones": num_ones,
                            "step_idx": step_idx,
                            "true_rank": torch.linalg.matrix_rank(
                                g_flat.float()
                            ).item(),
                            "params_size": g_flat.size(0) * g_flat.size(1),
                            "name": name,
                        }
                    ]
                )
                metrics_df = pd.concat([metrics_df, new_row], ignore_index=True)

            scale_factor = 1.0
            if scale_rule == "keller-jordan":
                scale_factor = max(1.0, math.sqrt(g_flat.size(0) / g_flat.size(1)))
            elif scale_rule == "moonshot":
                scale_factor = math.sqrt(max(g_flat.size(0), g_flat.size(1)))
            elif scale_rule == "original-norm":
                onorm = g_flat.norm()
                ortho_norm = g_ortho.norm()
                if ortho_norm > 0:
                    scale_factor = (onorm / ortho_norm).item()

            p.data.add_(
                g_ortho.view_as(p) if g.ndim > 2 else g_ortho, alpha=-lr * scale_factor
            )

    def zero_grad(self, set_to_none=True):
        super().zero_grad(set_to_none=set_to_none)
        if self.adam:
            self.adam.zero_grad(set_to_none=set_to_none)
