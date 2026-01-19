# Hessian Dynamics of Muon: Why does it train so fast?

Muon is a new matrix-aware optimizer that has recently been outperforming the industry-standard Adam in terms of convergence speed. But why exactly does it work so well? 

As part of the 2025 Deep Learning course at **ETH Zurich**, our team dove into the second-order properties of Muon’s training trajectory to find out. We used Hessian analysis to look under the hood of a Transformer model and discovered some unique dynamics that set Muon apart from traditional optimizers.

## What we found

Our research uncovered a few key behaviors that explain Muon's efficiency:

* **Progressive Flattening:** While most optimizers see the loss landscape get "sharper" over time, Muon actually causes a dramatic decrease in sharpness. We call this "progressive flattening," and it's a fundamental departure from the dynamics seen in Adam.
* **The "Slingshot" Effect:** Muon can achieve near-perfect memorization, but it often experiences a "slingshot" in validation loss late in training.This seems to happen right as the update matrices recover their rank and fully activate the model's capacity.
* **The Newton-Schulz Bottleneck:** The effectiveness of Muon's orthogonalization isn't uniform. It struggles early in training—especially in attention layers—where high condition numbers make the Newton-Schulz approximation less accurate.



## Experiment Setup

We conducted an empirical comparison using an encoder-only Transformer trained on the **Tiny Shakespeare** dataset. To understand what makes Muon tick, we broke it down into its core components:

1.  **Standard Muon:** The full optimizer using Newton-Schulz orthogonalization.
2.  **Muon w/ Rescaling:** A version that equalizes singular values but keeps the original matrix norm, helping us isolate the effect of orthogonalization.
3.  **Adam & SGD Baselines:** Our control group for comparing traditional vector-based optimization.

## Getting the Code Running

If you're working on the ETH student cluster, follow these steps to set up the environment and reproduce our experiments.

### 1. Environment & Setup
We recommend using Miniconda to manage the specific dependencies required for Hessian calculations.

```bash
# Clone the project
git clone [https://github.com/severinbratus/dl25-muon](https://github.com/severinbratus/dl25-muon)
cd dl25-muon

# Build the environment
conda env create -f environment.yml
conda activate muongpt

# Install the latest PyTorch nightly for cluster compatibility
pip install --pre torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/nightly/cu128](https://download.pytorch.org/whl/nightly/cu128)
```

### 2. Prepare the data
We use a GPT-2 tokenized version of Shakespeare's plays.

```bash
cd nanoGPT
python data/shakespeare/prepare.py
```


### 3. Run experiments

Control the settings by adjusting the `run.sh` file.

```bash
bash run.sh
```

### Repository structure

- `nanoGPT/`: Our training backbone, modified to track second-order metrics like the Hessian trace and spectral density.
- `muon_optim/`: Contains our implementation of the Muon optimizer and the custom rescaling baselines.
- `results/`: Saved metrics and model checkpoints.


### The Team

- Severin Bratus
- Andrei Lupasco
- Tiberiu Musat
- Tamer van Teeffelen

This project was developed for the Deep Learning course (8 ECTS) at ETH Zurich, Spring 2025.
