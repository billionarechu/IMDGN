# IMDGN

Official code for [Intra- and inter-Mamba for multi-domain hyperspectral image generalization](https://doi.org/10.1007/s44267-026-00134-0), published in *Visual Intelligence*, volume 4, article 31 (2026).

This release is a name/path-only cleanup of the original research code. Data preprocessing and output formats, dataset sampling, network forward propagation, `mamba_ssm` `selective_scan_fn`, losses, optimizer, train/eval states, PDA, checkpoints, evaluation aggregation, and parameter settings are unchanged.

## Structure

```text
IMDGN_release/
├── networks/                         # IMDGN and Mamba modules
├── utils/                            # Original utilities
├── data/                             # Raw and preprocessed data (not included)
├── checkpoints/                      # Model weights (not included)
├── logs/                             # Runtime outputs
├── preprocess_houston_to_pavia.py
├── preprocess_pavia_to_houston.py
├── train_houston_to_pavia.py
├── train_pavia_to_houston.py
├── evaluate_houston_to_pavia.py
├── evaluate_pavia_to_houston.py
└── visualize_results.py
```

## Environment

Python 3.10, CUDA 11.8, and a CUDA-capable Linux environment are recommended because `mamba-ssm` provides the CUDA selective-scan implementation used by the original code.

```bash
conda env create -f environment.yml
conda activate imdgn
```

Alternatively:

```bash
pip install -r requirements.txt
```

## Data

The baseline uses the publicly available Houston and Pavia hyperspectral datasets, including Houston 2013, Houston 2018, Pavia University, and Pavia Centre. Dataset files are not redistributed in this repository; obtain them from their official public sources.

Place the original `.mat` files as follows:

```text
data/raw/PaviaU/paviaU.mat
data/raw/PaviaU/paviaU_gt.mat
data/raw/PaviaC/pavia.mat
data/raw/PaviaC/pavia_gt.mat
data/raw/Houston2013/Houston.mat
data/raw/Houston2013/Houston_gt.mat
data/raw/Houston2018/HoustonU.mat
data/raw/Houston2018/HoustonU_gt.mat
```

Generated files retain the original names `img_norm_all.npy` and `gt_norm_all.npy`. See `data/README.md` for the complete layout.

## Run

Run commands from the repository root.

Houston 2013 + Houston 2018 to Pavia:

```bash
python preprocess_houston_to_pavia.py
python train_houston_to_pavia.py
python evaluate_houston_to_pavia.py
```

Pavia University + Pavia Centre to Houston:

```bash
python preprocess_pavia_to_houston.py
python train_pavia_to_houston.py
python evaluate_pavia_to_houston.py
```

Training writes `model{epoch}.pth` files under `checkpoints/`. Evaluation preserves the original `models_to_test` checkpoint scan and result aggregation; edit that range in the corresponding evaluation script when testing multiple epochs.

## Scope

- Renamed the original model and paper-facing modules to IMDGN terminology.
- Renamed experiment scripts and data/checkpoint directories by transfer direction.
- Removed only bytecode caches and source files proven unreachable from all retained entry points.
- No algorithm rewrite, optimization, file fusion, Dropout addition, or multiscale-branch addition was performed.
