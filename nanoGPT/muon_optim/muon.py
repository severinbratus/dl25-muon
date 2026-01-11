import torch
import torch.distributed as dist
import math


class Muon(torch.optim.Optimizer):
    """
    Muon - MomentUm Orthogonalized over Newton-schulz
    """

    def __init__(
        self,
        params,
        lr=0.02,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        adamw_params=None,
        adamw_lr=None,
        adamw_betas=(0.9, 0.95),
        adamw_eps=1e-8,
        adamw_weight_decay=0.01,
        lr_scale_rule=None,
    ):

        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            adamw_lr=adamw_lr or lr,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
            adamw_weight_decay=adamw_weight_decay,
        )

        params = list(params)

        # Initialize with the Muon parameters
        super().__init__(params, defaults)

        assert lr_scale_rule in [
            None,
            "keller-jordan",
            "moonshot",
        ], "Unsupported lr_scale_rule"
        self.lr_scale_rule = lr_scale_rule

        # Tag the first group as Muon
        self.param_groups[0]["is_muon"] = True

        # Add AdamW parameters as a separate group
        if adamw_params:
            self.add_param_group(
                {
                    "params": list(adamw_params),
                    "is_muon": False,
                    "lr": adamw_lr or lr,
                    "betas": adamw_betas,
                    "eps": adamw_eps,
                    "weight_decay": adamw_weight_decay,
                }
            )

    def step(self):
        for group in self.param_groups:
            if group["is_muon"]:
                self.step_muon(group)
            else:
                self.step_adamw(group)

    def step_muon(self, group):
        lr = group["lr"]
        momentum = group["momentum"]
        nesterov = group["nesterov"]
        ns_steps = group["ns_steps"]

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
                # [Co, Ci, H, W] -> [Co, Ci*H*W]
                g_matrix = g.view(g.size(0), -1)
            else:
                g_matrix = g

            g_matrix = newton_schulz(g_matrix, steps=ns_steps)

            scale_factor = 1.0
            if self.lr_scale_rule == "keller-jordan":
                scale_factor = max(1.0, math.sqrt(g_matrix.size(0) / g_matrix.size(1)))
            elif self.lr_scale_rule == "moonshot":
                scale_factor = math.sqrt(max(g_matrix.size(0), g_matrix.size(1)))

            # View back to original shape if necessary
            if g.ndim > 2:
                g_update = g_matrix.view_as(g)
            else:
                g_update = g_matrix

            p.data.add_(g_update, alpha=-lr * scale_factor)

    def step_adamw(self, group):
        # Manual AdamW implementation to avoid external object hiding params
        lr = group["lr"]
        beta1, beta2 = group["betas"]
        eps = group["eps"]
        weight_decay = group["weight_decay"]

        for p in group["params"]:
            if p.grad is None:
                continue

            grad = p.grad
            state = self.state[p]

            if len(state) == 0:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)

            state["step"] += 1
            exp_avg = state["exp_avg"]
            exp_avg_sq = state["exp_avg_sq"]

            # Weight decay
            if weight_decay != 0:
                p.data.mul_(1 - lr * weight_decay)

            # Decay the first and second moment running average coefficient
            exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

            denom = exp_avg_sq.sqrt().add_(eps)

            # Bias correction
            bias_correction1 = 1 - beta1 ** state["step"]
            bias_correction2 = 1 - beta2 ** state["step"]
            step_size = lr * math.sqrt(bias_correction2) / bias_correction1

            p.data.addcdiv_(exp_avg, denom, value=-step_size)


def newton_schulz(G, steps=5, eps=1e-7):
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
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
