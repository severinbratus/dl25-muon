import argparse
import pickle
import numpy as np
import matplotlib.pyplot as plt

def parse_args():
    parser = argparse.ArgumentParser(description="Load Hessian Density data and plot with Gaussian Smoothing")
    parser.add_argument("--input", type=str, required=True, help="Path to .pkl file containing {'eigen': [], 'weights': []}")
    parser.add_argument("--output", type=str, default="hessian_gaussian.png", help="Output plot filename")
    parser.add_argument("--sigma", type=float, default=None, help="Sigma for Gaussian kernel (default: auto-computed)")
    return parser.parse_args()

def gaussian_broadening(eigenvalues, weights, x_grid, sigma):
    """
    Computes the density at points x_grid by placing a Gaussian 
    of width sigma at each eigenvalue, scaled by its weight.
    """
    density = np.zeros_like(x_grid)
    
    # Pre-compute normalization factor
    norm_factor = 1.0 / (np.sqrt(2 * np.pi) * sigma)
    
    for eig, w in zip(eigenvalues, weights):
        # Add Gaussian contribution
        density += w * norm_factor * np.exp(-0.5 * ((x_grid - eig) / sigma) ** 2)
        
    return density

def main():
    args = parse_args()
    
    # 1. Load Data
    print(f"Loading data from {args.input}...")
    with open(args.input, "rb") as f:
        data = pickle.load(f)
        
    eigen = np.array(data["eigenvalues"])
    weights = np.array(data["weights"])
    
    # Basic Validation
    if len(eigen) != len(weights):
        raise ValueError(f"Mismatch: {len(eigen)} eigenvalues but {len(weights)} weights.")
        
    print(f"Loaded {len(eigen)} spectral points.")
    print(f"Range: [{eigen.min():.4f}, {eigen.max():.4f}]")

    # 2. Setup Grid for Plotting
    # Add 10% padding to the range
    eig_range = eigen.max() - eigen.min()
    x_min = eigen.min() - 0.1 * eig_range
    x_max = eigen.max() + 0.1 * eig_range
    
    # High resolution grid for smooth curve
    x_grid = np.linspace(x_min, x_max, 2000)

    # 3. Determine Sigma (Bandwidth)
    # If not provided, estimate using a heuristic (Scott's Rule-ish)
    if args.sigma is None:
        # A simple heuristic: 2% of the total range often looks good for ESD
        args.sigma = eig_range * 0.02
        print(f"Auto-selected sigma: {args.sigma:.4f}")

    # 4. Compute Gaussian Density
    y_vals = gaussian_broadening(eigen, weights, x_grid, args.sigma)

    # 5. Plot
    plt.figure(figsize=(10, 6))
    
    # Plot the smooth line
    plt.plot(x_grid, y_vals, label=f'Gaussian Density ($\sigma$={args.sigma:.2f})', color='blue', linewidth=2)
    
    # Optional: Fill under curve
    plt.fill_between(x_grid, y_vals, color='blue', alpha=0.1)
    
    # Optional: Plot original "sticks" (discrete eigenvalues) as a rug plot
    # Normalize weights for rug height visualization
    rug_height = y_vals.max() * 0.05
    plt.vlines(eigen, 0, rug_height, colors='k', alpha=0.3, linewidth=0.5, label='Discrete Eigs')

    plt.yscale('log') # ESD is almost always viewed in log scale
    plt.title("Hessian Eigenvalue Spectrum Density")
    plt.xlabel("Eigenvalue $\lambda$")
    plt.ylabel("Density (Log Scale)")
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(args.output)
    print(f"Plot saved to {args.output}")

if __name__ == "__main__":
    main()