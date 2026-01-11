import numpy as np
import matplotlib.pyplot as plt
import pickle
import argparse

parser = argparse.ArgumentParser(description="Plot Hessian Metrics")
parser.add_argument(
    "--data_file", type=str, default="out/muon_test/hessian_metrics.pkl", help="Path to the Hessian metrics data file"
)
args = parser.parse_args()


with open(args.data_file, "rb") as f:
    plot_data = pickle.load(f)


plt.figure(figsize=(12, 6))

# 2 rows, 1 column
# first plot: Loss vs Iterations
plt.subplot(2, 1, 1)
plt.plot(plot_data["iter"], plot_data["loss"], label="Validation Loss", color="blue")
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.title("Muon Validation Loss vs Iterations")
plt.grid(True)
plt.legend()

# second plot: Sharpness vs Iterations
plt.subplot(2, 1, 2)
plt.plot(plot_data["iter"], plot_data["sharpness"], label="Sharpness", color="red")
plt.xlabel("Iterations")
plt.ylabel("Sharpness")
plt.title("Muon Sharpness vs Iterations")
plt.grid(True)
# add a line 2 / learning rate
lr = 1e-4
plt.axhline(y=2 / lr, color='green', linestyle='--', label='2 / Learning Rate')
plt.legend()
plt.tight_layout()

plt.show()