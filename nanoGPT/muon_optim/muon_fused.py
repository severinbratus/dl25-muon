import torch
import math
from torch.optim import Optimizer
import matplotlib.pyplot as plt

# Global list to store metrics
points = []


class LivePlotter:
    """
    Manages the matplotlib figure for live updates.
    """

    def __init__(self):
        plt.ion()  # Turn on interactive mode
        self.fig, self.axs = plt.subplots(3, 1, figsize=(8, 12))
        self.fig.tight_layout(pad=3.0)

    def update_plot(self):
        if len(points) == 0:
            return

        # ffilter out points where cond > 2000
        filtered_points = [(c, f) for c, f in points if c < 500]
        if len(filtered_points) == 0:
            return
        conds, frobs = zip(*filtered_points)
        frames = list(range(len(conds)))

        # Clear axes
        for ax in self.axs:
            ax.clear()

        # Plot 1: Condition Number over Time
        self.axs[0].scatter(frames, conds, color="blue")
        self.axs[0].set_title("Condition Number over Time")
        self.axs[0].set_ylabel("Condition Number")
        self.axs[0].set_xlabel("Step")

        # Plot 2: Frobenius Norm Difference over Time
        self.axs[1].scatter(frames, frobs, color="orange")
        self.axs[1].set_title("Frobenius Norm Difference (Ortho - Original)")
        self.axs[1].set_ylabel("Norm Diff")
        self.axs[1].set_xlabel("Step")

        # Plot 3: Condition Number vs Frobenius Norm
        self.axs[2].scatter(frobs, conds, color="green", alpha=0.6)
        self.axs[2].set_title("Condition Number vs Frobenius Norm Diff")
        self.axs[2].set_ylabel("Condition Number")
        self.axs[2].set_xlabel("Norm Diff")

        # Redraw
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        # Small pause to allow GUI to update
        plt.pause(0.001)


def newton_schulz(G, steps=5, eps=1e-7):
    """
    Newton-Schulz iteration to compute the sign of a matrix.
    optimized with 'bfloat16' and specific coefficients.
    """
    a, b, c = (3.4445, -4.7750, 2.0315)

    # Check for bfloat16 support, fallback to float32 if needed
    if G.device.type == "cpu":
        X = G.float()
    else:
        X = G.bfloat16()

    # Normalize to ensure spectral radius < 1 to guarantee convergence
    X /= X.norm() + eps

    # Transpose if tall to ensure we compute the smaller Gram matrix
    if G.size(0) > G.size(1):
        X = X.T

    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X

    if G.size(0) > G.size(1):
        X = X.T

    return X.to(G.dtype)


class Muon(Optimizer):
    """
    Muon - MomentUm Orthogonalized over Newton-schulz
    """

    def __init__(
        self,
        muon_params,
        adamw_params=None,
        lr=0.02,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        lr_scale_rule="keller-jordan",  # Options: None, 'keller-jordan', 'moonshot', 'original-norm'
        plot_every=0,
        adamw_kwargs={},
        **extra_adamw_kwargs,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            lr_scale_rule=lr_scale_rule,
        )
        super().__init__(list(muon_params), defaults)
        self.lr = lr

        # Plotting setup
        self.plot_every = plot_every
        self.steps_taken = 0
        self.plotter = LivePlotter() if plot_every > 0 else None

        # Internal AdamW
        self.adamw = None
        if adamw_params is not None:
            self.adamw = torch.optim.AdamW(
                adamw_params,
                fused=True,
                **adamw_kwargs,
                **extra_adamw_kwargs,
            )

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            self._step_muon_group(group)

        if self.adamw is not None:
            self.adamw.step()

        # Update Plot logic
        self.steps_taken += 1
        if self.plotter and self.steps_taken % self.plot_every == 0:
            self.plotter.update_plot()

        return loss

    def _step_muon_group(self, group):
        lr = self.lr
        momentum = group["momentum"]
        nesterov = group["nesterov"]
        ns_steps = group["ns_steps"]
        scale_rule = group["lr_scale_rule"]

        for p in group["params"]:
            if p.grad is None:
                continue

            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(p.grad)

            buf = state["momentum_buffer"]
            buf.mul_(momentum).add_(p.grad)

            if nesterov:
                g = p.grad.add(buf, alpha=momentum)
            else:
                g = buf

            if g.ndim > 2:
                g_flat = g.view(g.size(0), -1)
            else:
                g_flat = g

            # Orthogonalization
            g_ortho = newton_schulz(g_flat, steps=ns_steps)

            if self.plotter:
                # --- METRICS LOGGING ---
                # Calculate metrics for plotting (Condition # and Frobenius Norm Diff)
                # Only do this calculation if we are going to plot soon to save perf,
                # or do it every step if you want high resolution history.
                # Here we do it every step:
                try:
                    # Cond can be slow, maybe wrap in torch.no_grad
                    with torch.no_grad():
                        # converting to float32 for stability in cond calc
                        cond_val = torch.linalg.cond(g_ortho.float()).item()
                        frob_val = torch.norm(g_ortho - g_flat, p="fro").item()
                        points.append((cond_val, frob_val))
                except Exception:
                    pass  # Singular matrix or other error
                # -----------------------

            # Scale Rule
            scale_factor = 1.0
            if scale_rule == "keller-jordan":
                scale_factor = max(1.0, math.sqrt(g_flat.size(0) / g_flat.size(1)))
            elif scale_rule == "moonshot":
                scale_factor = math.sqrt(max(g_flat.size(0), g_flat.size(1)))
            elif scale_rule == "original-norm":
                # Scale to match original norm
                orig_norm = g_flat.norm()
                ortho_norm = g_ortho.norm()
                if ortho_norm > 0:
                    scale_factor = orig_norm / ortho_norm

            # Restore shape and Apply
            if g.ndim > 2:
                g_ortho = g_ortho.view_as(g)

            p.data.add_(g_ortho, alpha=-lr * scale_factor)

    def zero_grad(self, set_to_none=True):
        super().zero_grad(set_to_none=set_to_none)
        if self.adamw is not None:
            self.adamw.zero_grad(set_to_none=set_to_none)

    def set_lr(self, lr):
        self.lr = lr
        for group in self.param_groups:
            group["lr"] = lr
        if self.adamw is not None:
            for param_group in self.adamw.param_groups:
                param_group["lr"] = lr
