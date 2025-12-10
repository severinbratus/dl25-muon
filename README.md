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
