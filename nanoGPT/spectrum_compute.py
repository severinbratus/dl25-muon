import os
# optimize memory allocation before torch loads
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import pickle
import argparse
import numpy as np
import torch

# --- MONKEY PATCH START ---
# Fix for "Computation Failed: This function was deprecated..."
# PyHessian uses the old torch.eig. We redirect it to torch.linalg.eigh
# (since the Hessian/Lanczos matrix is symmetric, eigenvalues are real).
def torch_eig_custom(A, eigenvectors=False):
    if eigenvectors:
        # Use eigh for symmetric matrices (returns real vals, real vecs)
        vals, vecs = torch.linalg.eigh(A)
        # Old torch.eig returned (N, 2) for (real, imag). 
        # We assume imaginary part is 0.
        vals_formatted = torch.stack([vals, torch.zeros_like(vals)], dim=1)
        return vals_formatted, vecs
    else:
        vals = torch.linalg.eigvalsh(A)
        vals_formatted = torch.stack([vals, torch.zeros_like(vals)], dim=1)
        return vals_formatted, torch.tensor([])

# Apply the patch
torch.eig = torch_eig_custom
# --- MONKEY PATCH END ---

import matplotlib.pyplot as plt
from pyhessian import hessian
import torch.nn.attention as attention

# Assumes model.py is in the current directory
from model import GPTConfig, GPT

def parse_args():
    parser = argparse.ArgumentParser(description="Compute and Plot Hessian Spectrum (No Embeddings)")
    
    parser.add_argument("--ckpt_path", type=str, required=True, help="Path to checkpoint (e.g., out/ckpt_100.pt)")
    parser.add_argument("--data_dir", type=str, default="data/shakespeare_char", help="Path to data directory")
    parser.add_argument("--out_file", type=str, default="hessian_density_no_embed.png", help="Output filename")
    
    # Hessian Config
    parser.add_argument("--batch_size", type=int, default=4, help="Micro-batch size for Hessian")
    parser.add_argument("--n_batches", type=int, default=10, help="Number of batches to aggregate")
    parser.add_argument("--iter_lim", type=int, default=50, help="Lanczos iterations for density estimation")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    
    return parser.parse_args()

class GPTHessianAdapter(torch.nn.Module):
    """
    Adapts GPT to return (Batch, Vocab) logits for the last token only.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        # GPT returns (logits, loss)
        logits, _ = self.model(x)
        # return logits for the last token only
        return logits[:, -1, :]

def get_batch(data, block_size, batch_size, device):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack(
        [torch.from_numpy((data[i : i + block_size]).astype(np.int64)) for i in ix]
    )
    y = torch.stack(
        [torch.from_numpy((data[i + 1 : i + 1 + block_size]).astype(np.int64)) for i in ix]
    )
    # Target is only the last token to match Adapter output
    y = y[:, -1]

    if device == 'cuda':
        x, y = x.pin_memory().to(device, non_blocking=True), y.to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y

def main():
    args = parse_args()
    torch.manual_seed(1337)
    
    # --- 1. Load Checkpoint ---
    print(f"Loading checkpoint: {args.ckpt_path}")
    checkpoint = torch.load(args.ckpt_path, map_location=args.device)
    
    if "model" in checkpoint:
        state_dict = checkpoint["model"]
        ckpt_args = checkpoint.get("args", {})
        gptconf = GPTConfig(
            n_layer=ckpt_args.get('n_layer', 12),
            n_head=ckpt_args.get('n_head', 12),
            n_embd=ckpt_args.get('n_embd', 768),
            block_size=ckpt_args.get('block_size', 512),
            dropout=ckpt_args.get('dropout', 0.0),
            bias=ckpt_args.get('bias', True),
            vocab_size=ckpt_args.get('vocab_size', 50304)
        )
    else:
        state_dict = checkpoint
        gptconf = GPTConfig() 

    # --- 2. Init Model ---
    model = GPT(gptconf)
    
    # Clean state_dict keys if needed
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
            
    model.load_state_dict(state_dict)
    model.to(args.device)
    model.eval()

    # --- 3. FREEZE EMBEDDINGS (Crucial Step) ---
    print("Freezing embedding layers to exclude them from Hessian computation...")
    frozen_count = 0
    total_params = 0
    
    for name, p in model.named_parameters():
        # Identify embedding layers (Token embeddings, Positional embeddings, etc.)
        if any(k in name for k in ["wte", "wpe", "embed", "lm_head"]):
            p.requires_grad = False
            frozen_count += 1
        else:
            p.requires_grad = True # Ensure others are True
        
        if p.requires_grad:
            total_params += p.numel()

    print(f"Frozen {frozen_count} tensors (embeddings).")
    print(f"Computing Hessian on {total_params / 1e6:.2f}M parameters.")

    # --- 4. Load Data ---
    val_path = os.path.join(args.data_dir, "val.bin")
    if not os.path.exists(val_path):
        print(f"Error: val.bin not found at {val_path}")
        return
    val_data = np.memmap(val_path, dtype=np.uint16, mode="r")
    
    hessian_inputs = []
    for _ in range(args.n_batches):
        bx, by = get_batch(val_data, 8, args.batch_size, args.device)
        hessian_inputs.append((bx, by))

    # --- 5. Compute Hessian ---
    adapter = GPTHessianAdapter(model)
    criterion = torch.nn.CrossEntropyLoss()
    
    hessian_comp = hessian(
        adapter,
        criterion,
        dataloader=hessian_inputs,
        cuda=(args.device == "cuda")
    )

    print(f"Computing Density (Lanczos iter={args.iter_lim})...")
    
    try:
        with attention.sdpa_kernel(attention.SDPBackend.MATH):
            density_eigen, density_weight = hessian_comp.density(iter=args.iter_lim)
            top_eigenvalues, _ = hessian_comp.eigenvalues(top_n=1)

            density_eigen = np.array(density_eigen).flatten()
            density_weight = np.array(density_weight).flatten()
            
            print(f"Top Eigenvalue: {top_eigenvalues[0]:.4f}")
            # --- DIAGNOSTIC PRINT START ---
            print("\n--- Diagnostic Check ---")
            print(f"Eigenvalues: min={np.nanmin(density_eigen):.4f}, max={np.nanmax(density_eigen):.4f}")
            
            nan_eigs = np.isnan(density_eigen).sum()
            nan_weights = np.isnan(density_weight).sum()
            
            if nan_eigs > 0 or nan_weights > 0:
                print(f"❌ CRITICAL FAILURE: NaNs detected!")
                print(f"   NaNs in Eigenvalues: {nan_eigs}/{len(density_eigen)}")
                print(f"   NaNs in Weights:     {nan_weights}/{len(density_weight)}")
                print("   -> This explains the empty plot. The float32 cast should fix this.")
            else:
                print("✅ Success: No NaNs detected. Plot should be visible.")
            print("------------------------\n")
            print("Eigen Density:", density_eigen)
            print("Density Weights:", density_weight)
            # --- DIAGNOSTIC PRINT END ---
            
    except Exception as e:
        print(f"Computation Failed: {e}")
        return

    # --- 6. Plot ---
    print(f"Saving plot to {args.out_file}...")
    plt.figure(figsize=(10, 6))
    plt.semilogy(density_eigen, density_weight)
    plt.title(f"Hessian Spectrum (No Embeddings)\nIter: {checkpoint.get('iter_num', '?')}, Top Eig: {top_eigenvalues[0]:.2f}")
    plt.xlabel("Eigenvalue")
    plt.ylabel("Density (Log Scale)")
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.tight_layout()
    plt.savefig(args.out_file)
    print("Done.")

    # --- 7. Save Data ---
    data_out_path = args.out_file.replace('.png', '_data.pkl')
    print(f"Saving density data to {data_out_path}...")
    with open(data_out_path, 'wb') as f:
        pickle.dump({
            'eigenvalues': density_eigen,
            'weights': density_weight,
        }, f)
    

def main_plot_only():
    args = parse_args()
    data_out_path = args.out_file.replace('.png', '_data.pkl')
    
    if not os.path.exists(data_out_path):
        print(f"Data file {data_out_path} not found. Please run main() first.")
        return
    
    with open(data_out_path, 'rb') as f:
        data = pickle.load(f)
    
    density_eigen = data['eigenvalues']
    density_weight = data['weights']
    
    print(f"Plotting from data file: {data_out_path}")
    plt.figure(figsize=(10, 6))
    plt.semilogy(density_eigen, density_weight)
    plt.title("Hessian Spectrum (No Embeddings) - From Data")
    plt.xlabel("Eigenvalue")
    plt.ylabel("Density (Log Scale)")
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.tight_layout()
    plt.savefig(args.out_file)
    print("Done.")

if __name__ == "__main__":
    main()