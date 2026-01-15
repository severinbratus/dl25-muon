import torch
from torch.optim import Optimizer
from torch.optim import AdamW


import torch
import math


class Muon(torch.optim.Optimizer):
    """
    Muon - MomentUm Orthogonalized over Newton-schulz

    This class handles 'muon_params' using the Newton-Schulz orthogonalization
    and delegates 'adamw_params' to an internal torch.optim.AdamW (fused=True).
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
        adamw_kwargs={},
        **extra_adamw_kwargs,
    ):
        # 1. Initialize the internal Muon groups
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            lr_scale_rule=lr_scale_rule,
        )
        super().__init__(list(muon_params), defaults)
        self.lr = lr
        # 2. Initialize the internal high-performance AdamW
        self.adamw = None
        if adamw_params is not None:
            self.adamw = torch.optim.AdamW(
                adamw_params,
                fused=True,
                **adamw_kwargs,
                **extra_adamw_kwargs,
            )

    def step(self, closure=None):
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            self._step_muon_group(group)

        if self.adamw is not None:
            self.adamw.step()

        return loss

    def set_lr(self, lr):
        """Sets the learning rate for both Muon and internal AdamW."""
        self.lr = lr
        for group in self.param_groups:
            group["lr"] = lr
        if self.adamw is not None:
            for param_group in self.adamw.param_groups:
                param_group["lr"] = lr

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
                # Flatten [Co, Ci, H, W] -> [Co, Ci*H*W]
                g_flat = g.view(g.size(0), -1)
            else:
                g_flat = g

            # 3. Orthogonalization (Newton-Schulz)
            g_ortho = newton_schulz(g_flat, steps=ns_steps)

            # 4. Scale Rule (Calculated on the flattened matrix shape)
            scale_factor = 1.0
            if scale_rule == "keller-jordan":
                # Scale by aspect ratio
                scale_factor = max(1.0, math.sqrt(g_flat.size(0) / g_flat.size(1)))
            elif scale_rule == "moonshot":
                # Scale by sqrt of dimensions
                scale_factor = math.sqrt(max(g_flat.size(0), g_flat.size(1)))
            elif scale_rule == "original-norm":
                # Scale to match original norm
                orig_norm = g_flat.norm()
                ortho_norm = g_ortho.norm()
                if ortho_norm > 0:
                    scale_factor = orig_norm / ortho_norm

            # 5. Restore shape and Apply
            if g.ndim > 2:
                g_ortho = g_ortho.view_as(g)

            p.data.add_(g_ortho, alpha=-lr * scale_factor)

    def zero_grad(self, set_to_none=True):
        """Clears gradients for both Muon and the internal AdamW."""
        super().zero_grad(set_to_none=set_to_none)
        if self.adamw is not None:
            self.adamw.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        """Merges Muon state and internal AdamW state."""
        muon_state = super().state_dict()
        if self.adamw is not None:
            muon_state["internal_adamw_state"] = self.adamw.state_dict()
        return muon_state

    def load_state_dict(self, state_dict):
        """Loads state for both."""
        if "internal_adamw_state" in state_dict and self.adamw is not None:
            self.adamw.load_state_dict(state_dict.pop("internal_adamw_state"))
        super().load_state_dict(state_dict)


def newton_schulz(G, steps=5, eps=1e-7):
    """
    Newton-Schulz iteration to compute the sign of a matrix.
    optimized with 'bfloat16' and specific coefficients.
    """
    a, b, c = (3.4445, -4.7750, 2.0315)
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
