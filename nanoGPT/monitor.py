import torch
import copy
import math
from functools import partial

from muon_optim.muon import newton_schulz

# The worst case sharpness measure uses the AutoPGD algorithm and is an implementation
# adapted from https://github.com/tml-epfl/sharpness-vs-generalization/blob/main/sharpness.py 

class GPTSharpnessAdapter(torch.nn.Module):
    """
    Adapts nanoGPT to look like a standard classifier to the sharpness code.
    Input: (B, T) indices
    Output: (B*T, Vocab) logits
    """
    def __init__(self, gpt_model):
        super().__init__()
        self.model = gpt_model

    def forward(self, x):
        logits, _ = self.model(x, targets=x)
        
        # Flatten batch and time dimensions
        return logits.view(-1, logits.size(-1))

def gpt_loss_func(output, target):
    """
    Standard CrossEntropy for flattened GPT logits.
    """
    return torch.nn.functional.cross_entropy(output, target.view(-1))

def random_init_lw(delta_dict, rho, orig_param_dict, norm='linf', adaptive=True):
    for param in delta_dict:
        if norm == 'l2':
            delta_dict[param] = torch.randn_like(delta_dict[param])
        elif norm == 'linf':
            delta_dict[param] = (2 * torch.rand_like(delta_dict[param]) - 1)
            
    for param in delta_dict:
        param_norm_curr = orig_param_dict[param].abs() if adaptive else 1.0
        delta_dict[param] *= rho * param_norm_curr
    return delta_dict

def weight_ascent_step_momentum(model, x, y, loss_f, orig_param_dict, delta_dict, prev_delta_dict,
                                step_size, rho, momentum=0.75, adaptive=True):
    
    # Backup current perturbation
    delta_dict_backup = {p: delta_dict[p].clone() for p in delta_dict}

    # Gradient Calculation
    model.zero_grad(set_to_none=True)
    output = model(x)
    loss = loss_f(output, y)
    loss.backward()

    with torch.no_grad():
        # Gradient Ascent Step
        for name, param in model.named_parameters():
            if param.grad is None or name not in delta_dict: continue
            grad_sign = param.grad.sign()
            scale = orig_param_dict[name].abs() if adaptive else 1.0
            delta_dict[name] += step_size * grad_sign * scale


    # Projection Step
    with torch.no_grad():
        for name in delta_dict:
            param_scale = orig_param_dict[name].abs() if adaptive else 1.0
            threshold = param_scale * rho
            delta_dict[name] = torch.max(torch.min(delta_dict[name], threshold), -threshold)
        
        # Apply Momentum
        for name in delta_dict:
            delta_dict[name] = momentum*delta_dict[name] + (1-momentum)*prev_delta_dict[name]
            
        # Update Model Weights
        for name, param in model.named_parameters():
            if name in delta_dict:
                param.data = orig_param_dict[name] + delta_dict[name]
                prev_delta_dict[name] = delta_dict_backup[name]

    return delta_dict, prev_delta_dict

def estimate_worstcase_adaptive_sharpness(model, get_batch_fn, device, n_batches=2, rho=0.01, adaptive=True):
    """
    Main entry point for sharpness calculation in train.py
    """
    print(f"Measuring Sharpness (rho={rho}, adaptive={adaptive})...")
    
    # Wrap the model
    wrapped_model = GPTSharpnessAdapter(model)
    wrapped_model.eval() 
    
    orig_state_dict = copy.deepcopy(wrapped_model.model.state_dict())
    orig_params = {n: p.clone() for n, p in wrapped_model.named_parameters() if p.requires_grad}
    
    batches = []
    for _ in range(n_batches):
        x, y = get_batch_fn('train')
        batches.append((x, y))

    n_iters = 10 
    momentum = 0.75
    step_size = 2.0 * rho 
    
    total_sharpness = 0.0
    
    for x, y in batches:
        # Reset to origin
        wrapped_model.model.load_state_dict(orig_state_dict)
        
        # Initialize delta_dict using wrapped_model names to match orig_params
        delta_dict = {n: torch.zeros_like(p) for n, p in wrapped_model.named_parameters() if p.requires_grad}
        delta_dict = random_init_lw(delta_dict, rho, orig_params, adaptive=adaptive)
        prev_delta_dict = {n: d.clone() for n, d in delta_dict.items()}
        
        # Apply init
        with torch.no_grad():
            for n, p in wrapped_model.named_parameters():
                if n in delta_dict: p.data += delta_dict[n]

        # Calculate initial loss
        with torch.no_grad():
            init_logits = wrapped_model(x)
            init_loss = gpt_loss_func(init_logits, y).item()

        # Maximization loop
        current_loss = init_loss
        for _ in range(n_iters):
            # The adapter handles the flattening and dropping the loss tuple.
            delta_dict, prev_delta_dict = weight_ascent_step_momentum(
                wrapped_model, x, y, gpt_loss_func, orig_params, delta_dict, prev_delta_dict,
                step_size, rho, momentum, adaptive=adaptive
            )
            
            with torch.no_grad():
                logits = wrapped_model(x)
                loss = gpt_loss_func(logits, y).item()
                if loss > current_loss:
                    current_loss = loss
        
        sharpness = current_loss - init_loss
        total_sharpness += sharpness

    # Cleanup
    wrapped_model.model.load_state_dict(orig_state_dict)
    
    return total_sharpness / n_batches

# -----------------------------------------------------------------------------
# Muon Eedge of Stability Analyzer
# -----------------------------------------------------------------------------

# Our goal is to find the largest eigenvalue of the preconditioned Hessian matrix without ever explicitly
# constructing the full matrices.
#
# 1) We start with defining what preconditioning Muon means
# We can view the standard muon update rule (θ_{t+1} <- θ_t - η * O_t) as a preconditioned gradient step:
# θ_{t+1} <- θ_t - η * P^-1 G_t
# where G_t is the gradient and P^-1 is the implicit preconditioner matrix.
#
# We want to find the dominant eigenvalue lambda_max of the combined operator:
# A = P^-1 H
# where H = ∇^2 L(θ) is the Hessian.
#
# 2) Next we compute the Implicit Preconditioner (P^-1)
# Using Singular Value Decomposition (SVD), let the gradient/momentum be G_t = U Σ V^T.
# The Muon optimizer produces O_t = U V^T (it sets the singular values Σ all to 1), see e.g. https://www.emergentmind.com/topics/muon-optimizer
#
# We can define a helper matrix M representing the "magnitude" or curvature that Muon removes. 
# M = G_t O_t^T
# Substitute the SVD terms:
# M = (U Σ V^T) (V U^T) = U Σ U^T
#
# The inverse of this matrix is:
# M^-1 = U Σ^-1 U^T
# Notice that if we apply this to the gradient G_t:
# M^-1 G_t = (U Σ^-1 U^T) (U Σ V^T) = U I V^T = U V^T = O_t
# Thus: The matrix M^-1 acts exactly as our preconditioner P^-1. Wonderful.
#
# 3) To make the computation feasible now:
# We use Power Iteration to find the largest eigenvalue of A = M^-1 H.
# The iteration rule is:
# v_{k+1} <- (A v_k) / ||A v_k|| = (M^-1 H v_k) / ||M^-1 H v_k||
#
# This breaks down into two computational stages per step:
# 1. Apply H: Compute w = H v_k.
# 2. Apply M^-1: Compute z = M^-1 w.
#
# 4) The "Linear Solve" Trick
# Computing z = M^-1 w explicitly is expensive because it requires inverting M.
# Instead, we rearrange the equation:
# z = M^-1 w implies M z = w
#
# Since we constructed M = G_t O_t^T using the tensors already in memory, we simply solve this linear system for z.
# * M is a small square matrix (e.g., 1024 x 1024)
# * Solving Mz=w (via Cholesky or LU decomposition) is extremely fast on a GPU
# * We can also use a finite difference approximation of the second derivative to avoid doing a backprop every iteration


def estimate_preconditioned_eigenvalues(model, optimizer, get_batch_fn, device, n_iter=10, sigma=1e-3, epsilon=1e-6):
    """
    Efficiently estimates the top eigenvalue of M^{-1}H using Finite Difference HVP.
    Returns float or None.
    """
    # Setup Phase
    with torch.no_grad():
        param_name_lookup = {id(p): name for name, p in model.named_parameters()}
        M_factors = {}
        muon_params = []
        
        # Identify Muon parameters and pre-factorize M
        for group in optimizer.param_groups:
            is_muon_group = any(p.ndim >= 2 for p in group['params'])
            if not is_muon_group: continue

            for p in group['params']:
                if p.grad is None or p.ndim < 2:
                    print (f"WARN: skipping param.", "p.grad is None" if p.grad is None else f"p.ndim={p.ndim}<2")
                    continue
                
                state = optimizer.state[p]
                if 'momentum_buffer' not in state: continue
                
                G_t = state['momentum_buffer']
                
                # Newton-Schulz for O_t
                # O_t = G_t.bfloat16()
                # O_t /= (O_t.norm() + 1e-7)
                # if O_t.shape[0] > O_t.shape[1]: O_t = O_t.T
                # for _ in range(5):
                #     A = O_t @ O_t.T
                #     B = -4.7750 * A + 2.0315 * A @ A
                #     O_t = 3.4445 * O_t + B @ O_t
                # if G_t.shape[0] > G_t.shape[1]: O_t = O_t.T
                # O_t = O_t.type_as(G_t)
                O_t = newton_schulz(G_t)

                # Construct M
                R, C = G_t.shape
                if R > C: M = G_t.T @ O_t  # Tall
                else:     M = G_t @ O_t.T  # Wide
                
                # Factorize M
                I = torch.eye(M.size(0), device=device, dtype=M.dtype)
                M = 0.5 * (M + M.T)  # enforce symmetry
                M_reg = M + I * epsilon
                L, info = torch.linalg.cholesky_ex(M_reg.float())
                if info == 0:
                    M_factors[p] = L.to(p.dtype)
                    muon_params.append(p)
                else:
                    p_name = param_name_lookup.get(id(p), f"shape {p.shape}")
                    print(f"WARN: Cholesky failed for parameter {p_name}, skipping...")
                    # print(f"      {type(e).__name__}: {e}") 

        if not muon_params:
            print("WARN: No Muon parameters found for precond sharpness estimation.")
            return None

        # Initialize v
        v = {p: torch.randn_like(p) for p in muon_params}
        global_norm = torch.sqrt(sum((x.flatten()**2).sum() for x in v.values()))
        for p in v: v[p] /= global_norm

    # Iteration Loop 
    X, Y = get_batch_fn('train')
    eigenvalue = None
    
    was_training = model.training
    model.eval() 
    
    try:
        # Calculate Baseline Gradients
        model.zero_grad()
        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
            _, loss_base = model(X, Y)
        loss_base.backward()
        
        base_grads = {p: p.grad.clone() for p in muon_params}
        model.zero_grad()

        for i in range(n_iter):
            # Finite Difference HVP Step
            # Perturb weights
            with torch.no_grad():
                for p in muon_params:
                    p.data.add_(v[p], alpha=sigma)
            
            # Compute gradients at theta'
            with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
                _, loss_pert = model(X, Y)
            loss_pert.backward()
            
            # Restore weights
            with torch.no_grad():
                for p in muon_params:
                    p.data.add_(v[p], alpha=-sigma)
            
            # Calculate w = H*v approx
            w = {}
            with torch.no_grad():
                for p in muon_params:
                    w[p] = (p.grad - base_grads[p]) / sigma
            
            model.zero_grad()

            # Preconditioner Step & Update 
            with torch.no_grad():
                z = {}
                for p in muon_params:
                    L = M_factors[p]
                    w_k = w[p]
                    if p.shape[0] > p.shape[1]: # Tall
                        sol = torch.cholesky_solve(w_k.T.float(), L.float())
                        z[p] = sol.T.type_as(p)
                    else: # Wide
                        sol = torch.cholesky_solve(w_k.float(), L.float())
                        z[p] = sol.type_as(p)

                # Rayleigh Quotient
                num = sum((v[p] * z[p]).sum() for p in muon_params)
                eigenvalue = num.item()

                # Update v
                z_norm = torch.sqrt(sum((z_p.flatten()**2).sum() for z_p in z.values()))
                for p in muon_params:
                    v[p] = z[p] / (z_norm + 1e-8)

    finally:
        model.train(was_training)
        del base_grads, w, z, v, M_factors

    return eigenvalue
