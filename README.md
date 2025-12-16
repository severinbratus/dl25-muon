## Install notes

Severin: my conda setup to run the `curvlinops` notebook from here: https://curvlinops.readthedocs.io/en/latest/basic_usage/example_matrix_vector_products.html

```sh
# older version of mkl
conda create -n torch-gpu   python=3.11   "mkl<2024.1" "intel-openmp<2024.1"   -c defaults -y
conda activate torch-gpu

# pytorch-cuda=12.4
conda install pytorch torchvision torchaudio pytorch-cuda=12.4   -c pytorch -c nvidia -y

uv pip install matplotlib
uv pip install curvlinops-for-pytorch
```

My specs:
```
NVIDIA-SMI 580.95.05              Driver Version: 580.95.05      CUDA Version: 13.0
```

# Getting Started

## 1. Connect to the Cluster
Connect to the login node via SSH using your university credentials on a local terminal from your computer:
```bash
ssh <your_username>@student-cluster.inf.ethz.ch
```
Do NOT try to use the JupyterHub link provided, as it will launch an interactive session and use up those precious 90 GPU hours.
## 2. One-Time Setup
### Step A: Install Miniconda
```bash
wget [https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh](https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh)
bash Miniconda3-latest-Linux-x86_64.sh
```
After installation, run exit to disconnect, then SSH back in to activate Conda.
### Step B: Clone the Repository
```bash
git clone [https://github.com/severinbratus/dl25-muon](https://github.com/severinbratus/dl25-muon)
cd dl25-muon
```
### Step C: Create the Environment
Use the provided `.yml` file to create the base environment.
```bash
conda env create -f environment.yml
conda activate muongpt
```
### Step D: Install PyTorch
```bash
pip install --pre torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/nightly/cu128](https://download.pytorch.org/whl/nightly/cu128)
```
### Step E: Prepare the Dataset
Compile the Shakespeare dataset into binary files for training.
```bash
cd nanoGPT
python data/shakespeare_char/prepare.py
```
## 3. Running Experiments
Run the following simple script and check the logs directory for the latest output:
```bash
sbatch run.sh
```
If the output log shows no big errors and you see a few iterations of training, you're all good to begin! Note the format of the `run.sh` file for job submissions to this cluster.


## 4. Modifications to nanoGPT

The directory `muon_optim` was added and contains a basic implementation of Muon (and manual implementation of AdamW) adapted from: https://huggingface.co/datasets/bird-of-paradise/muon-tutorial/blob/main/Muon.ipynb

The `train.py` was modified accordingly to accomodate the muon optimizer.


