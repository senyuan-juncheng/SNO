# Separable Neural Operator

Source code for **Function-On-Function Regression Through Separable Neural Operators** by Tailen Hsing, Su-Yun Huang, and Toshinari Morimoto.

This repository contains the implementation of the Separable Neural Operator (SNO) together with the simulation code used to compare SNO with FFDNN and FFBNN for function-on-function regression with irregularly observed functional data.

## Repository structure

- `nn/sno.py`: Separable Neural Operator (SNO).
- `nn/ffdnn.py`: independent PyTorch implementation of FFDNN used for comparison.
- `nn/ffbnn.py`: independent PyTorch implementation of FFBNN used for comparison.
- `data/`: B-spline encoding, Gaussian-process simulation, dataset classes, and I/O utilities.
- `operators/`: data-generating regression operators used in the simulation study.
- `trainer/`: training and evaluation utilities.
- `visualization/`: plotting utilities.
- `generate_dataset.py`: generate one synthetic train/validation/test dataset.
- `run_sno.py`: train and evaluate SNO.
- `run_ffdnn.py`: train and evaluate FFDNN.
- `run_ffbnn.py`: train and evaluate FFBNN.
- `example_*.ipynb`: minimal examples for data generation and model fitting.
- `inspect_result.ipynb`: inspect a saved simulation result.
- `summary.ipynb`: aggregate simulation results and create summary tables/figures.
- `Makefile`: run the full simulation over operators and replications.

## Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Jupyter or JupyterLab is additionally required to run the example notebooks.

## Quick start

Generate one synthetic dataset:

```bash
python generate_dataset.py --operator linear --seed 10
```

Train and evaluate SNO on that dataset:

```bash
python run_sno.py --operator linear --seed 10
```

The comparison methods can be run in the same way:

```bash
python run_ffdnn.py --operator linear --seed 10
python run_ffbnn.py --operator linear --seed 10
```

Generated datasets are stored under `mydataset/`, and simulation outputs are written under `results/`. These generated files are excluded from version control by `.gitignore`.

## Full simulation

By default, the Makefile uses eight data-generating operators and 50 replications with seeds 10, 20, ..., 500.

Generate the datasets first:

```bash
make dataset
```

Then run the three methods:

```bash
make sno
make ffdnn
make ffbnn
```

or run all three fitting procedures with:

```bash
make all
```

The replication range can be changed, for example:

```bash
make dataset TRIAL_START=1 TRIAL_END=5
make all TRIAL_START=1 TRIAL_END=5
```

## Simulation setting

The default simulation uses train/validation/test sample sizes 500/200/500. Each input curve is observed at a subject-specific number of locations sampled uniformly from 80 to 120, and each response curve at 60 to 90 locations. Observation locations are sampled independently on the unit interval and sorted. The latent input process is a Matérn Gaussian process.

The first dataset-generation run creates `mydataset/matern_cholesky.npy`, a cached Cholesky factor shared across replications. If the Matérn covariance parameters or dense simulation grid are changed, delete this cache before regenerating data.

## FFDNN and FFBNN comparison implementations

The FFDNN and FFBNN code in this repository is an **independent PyTorch implementation based on the published methodological description** of the comparison methods; it is not a redistribution of the original R source code.

The methods are described in:

> A. R. Rao and M. Reimherr (2023). *Modern non-linear function-on-function regression*. Statistics and Computing, 33, 130. DOI: 10.1007/s11222-023-10299-z.

Users of FFDNN or FFBNN should cite the original Rao and Reimherr paper in addition to any citation of this repository or the SNO paper.

## Reproducibility notes

- NumPy and PyTorch random seeds are set from the command-line `--seed` argument.
- The simulation scripts use CUDA automatically when it is available and otherwise use CPU.
- Test prediction is based only on the observed input curves. The latent dense-grid input curves stored in generated datasets are retained for diagnostics and visualization and are not used as model inputs.

## License

This source code is released under the MIT License. See `LICENSE`.
