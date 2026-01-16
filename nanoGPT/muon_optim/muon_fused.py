import torch
import math
from torch.optim import Optimizer
import matplotlib.pyplot as plt
import pickle

# Global list to store metrics: (Condition Number, Frobenius Norm Diff, Numerical Rank)
points = []


class LivePlotter:
    """
    Manages the matplotlib figure for live updates of Newton-Schulz performance.
    """

    def __init__(self):
        plt.ion()  # Turn on interactive mode
        self.fig, self.axs = plt.subplots(5, 1, figsize=(8, 20))
        self.fig.tight_layout(pad=4.0)

    def update_plot(self):
        if len(points) == 0:
            return

        # Filter out extreme outliers for visualization stability
        filtered_points = [p for p in points if p[0] < 1000]
        if len(filtered_points) == 0:
            return

        conds, frobs_1, frobs_2, frobs_3, ranks, step_idx, params_sizes, names = zip(
            *filtered_points
        )
        frames = list(range(len(conds)))

        # Clear axes
        for ax in self.axs:
            ax.clear()

        # Plot 1: Condition Number over Time (Ideally stays near 1.0)
        self.axs[0].scatter(frames, conds, color="blue", linewidth=1.5)
        self.axs[0].set_title("Condition Number (Spectral Whiteness)")
        self.axs[0].set_ylabel("Cond #")

        # Plot 2: Frobenius  (How much NS changes the original grad)
        self.axs[1].scatter(frames, frobs_1, color="orange", linewidth=1.5)
        self.axs[1].set_title("Frobenius 1 (NS ortho vs Momentum)")
        self.axs[1].set_ylabel("Norm Diff")

        # Plot 3: Numerical Rank (Number of singular values pushed to ~1.0)
        self.axs[2].scatter(frames, ranks, color="red", linewidth=1.5)
        self.axs[2].set_title("Numerical Rank (Count of Singular Values > 0.5)")
        self.axs[2].set_ylabel("Rank Count")
        self.axs[2].set_xlabel("Logged Step")

        # Plot 4: Frobenius 2 (True Ortho vs Momentum)
        self.axs[3].scatter(frames, frobs_2, color="green", linewidth=1.5)
        self.axs[3].set_title("Frobenius 2 (True Ortho vs Momentum)")
        self.axs[3].set_ylabel("Norm Diff")

        # Plot 5: Frobenius 3 (True Ortho vs NS Ortho)
        self.axs[4].scatter(frames, frobs_3, color="purple", linewidth=1.5)
        self.axs[4].set_title("Frobenius 3 (True Ortho vs NS Ortho)")
        self.axs[4].set_ylabel("Norm Diff")
        self.axs[4].set_xlabel("Logged Step")

        # Redraw
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.pause(0.001)


def newton_schulz(G, steps=10, eps=1e-7):
    """
    Newton-Schulz iteration to compute the approximate polar decomposition.
    Drives singular values toward 1.0.
    """
    # Optimized coefficients for fast convergence
    a, b, c = (3.4445, -4.7750, 2.0315)

    if G.device.type == "cpu":
        X = G.float()
    else:
        X = G.bfloat16()

    # Normalize to ensure spectral radius < 1
    X /= X.norm() + eps

    # Ensure we work with the smaller dimension for efficiency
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
    """
    Computes the closest orthogonal matrix to A in the Frobenius norm.
    Works for any shape (m, n).
    """
    # 1. Compute SVD
    # We set full_matrices=False to handle non-square (tall/wide) matrices
    U, S, Vh = torch.linalg.svd(A, full_matrices=False)

    # 2. Reconstruct without Sigma
    # In SVD, A = U @ diag(S) @ Vh.
    # The closest orthogonal is just U @ Vh.
    Q = U @ Vh

    return Q


class Muon(Optimizer):
    """
    Muon - MomentUm Orthogonalized over Newton-schulz
    Includes metrics tracking for Condition Number, Norm Diff, and Numerical Rank.
    """

    def __init__(
        self,
        muon_params,
        adam_params=None,
        lr=0.02,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        lr_scale_rule="keller-jordan",
        plot_every=1,
        adam_kwargs={},
        **extra_adam_kwargs,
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
        self.plot_every = plot_every
        self.steps_taken = 0
        self.plotter = LivePlotter() if plot_every > 0 else None

        self.adam = None
        if adam_params is not None:
            self.adam = torch.optim.Adam(
                [p for name, p in adam_params],
                fused=True,
                **adam_kwargs,
                **extra_adam_kwargs,
            )

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            self._step_muon_group(group, self.steps_taken)

        if self.adam is not None:
            self.adam.step()

        self.steps_taken += 1
        if self.plotter and self.steps_taken % self.plot_every == 0:
            self.plotter.update_plot()

        return loss

    def _step_muon_group(self, group, step_idx):
        lr = self.lr
        momentum = group["momentum"]
        nesterov = group["nesterov"]
        ns_steps = group["ns_steps"]
        scale_rule = group["lr_scale_rule"]

        for name, p in zip(group["param_names"], group["params"]):
            if p.grad is None:
                continue

            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(p.grad)

            buf = state["momentum_buffer"]
            buf.mul_(momentum).add_(p.grad)

            g = p.grad.add(buf, alpha=momentum) if nesterov else buf
            g_flat = g.view(g.size(0), -1) if g.ndim > 2 else g

            # Orthogonalization
            g_ortho = newton_schulz(g_flat, steps=ns_steps)

            # --- METRICS CALCULATION (Only when plotting to save performance) ---
            if self.plotter and self.steps_taken % self.plot_every == 0:
                with torch.no_grad():
                    # Compute singular values of the orthogonalized matrix
                    s_vals = torch.linalg.svdvals(g_ortho.float())
                    # print(s_vals)

                    # Estimate rank: Newton-Schulz pushes singular values to 1.
                    # We count values > 0.5 as "effectively 1".
                    num_ones = (s_vals > 0.5).sum().item()
                    num_ones /= min(
                        g_flat.size(0), g_flat.size(1)
                    )  # Normalize by max possible rank

                    true_ortho = get_true_orthogonal(g_flat.float())
                    frob_2 = torch.norm(true_ortho - g_flat.float(), p="fro").item()
                    frob3 = torch.norm(true_ortho - g_ortho.float(), p="fro").item()

                    # Condition number: ratio of max to min singular value
                    cond_val = (s_vals[0] / (s_vals[-1] + 1e-12)).item()
                    frob_val = torch.norm(g_ortho - g_flat, p="fro").item()

                    params_size = g_flat.size(0) * g_flat.size(1)

                    points.append(
                        (
                            cond_val,
                            frob_val,
                            frob_2,
                            frob3,
                            num_ones,
                            step_idx,
                            params_size,
                            name,
                        )
                    )

                    pickle.dump(points, open("muon_metrics.pkl", "wb"))

            # Scale Rule application
            scale_factor = 1.0
            if scale_rule == "keller-jordan":
                scale_factor = max(1.0, math.sqrt(g_flat.size(0) / g_flat.size(1)))
            elif scale_rule == "moonshot":
                scale_factor = math.sqrt(max(g_flat.size(0), g_flat.size(1)))
            elif scale_rule == "original-norm":
                orig_norm = g_flat.norm()
                ortho_norm = g_ortho.norm()
                if ortho_norm > 0:
                    scale_factor = (orig_norm / ortho_norm).item()

            if g.ndim > 2:
                g_ortho = g_ortho.view_as(g)

            p.data.add_(g_ortho, alpha=-lr * scale_factor)

    def zero_grad(self, set_to_none=True):
        super().zero_grad(set_to_none=set_to_none)
        if self.adam is not None:
            self.adam.zero_grad(set_to_none=set_to_none)

    def set_lr(self, lr):
        self.lr = lr
        for group in self.param_groups:
            group["lr"] = lr
        if self.adam is not None:
            for pg in self.adam.param_groups:
                pg["lr"] = lr
