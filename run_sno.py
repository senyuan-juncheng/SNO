import argparse
import os
import pickle
import numpy as np
import torch
from torch.utils.data import DataLoader

from data.io import load_dataset
from data.bspline import encode_x_list_to_bspline_coeffs
from data.spline_dataset import FoFSplineDataset, collate_spline

from nn.sno import SNO
from trainer.trainer_spline import train_spline
from trainer.loss import weighted_integral_mse
from trainer.eval_spline import compute_error_spline

from operators.linear import model_linear
from operators.cam import model_cam
from operators.single_index import model_single_index
from operators.multiple_index import model_multiple_index
from operators.quadratic import model_quadratic
from operators.complex_quadratic import model_complex_quadratic
from operators.dynamical import model_dynamical1, model_dynamical2


OPERATOR_MAP = {
    "linear": model_linear,
    "cam": model_cam,
    "single_index": model_single_index,
    "multiple_index": model_multiple_index,
    "quadratic": model_quadratic,
    "complex_quadratic": model_complex_quadratic,
    "dynamical1": model_dynamical1,
    "dynamical2": model_dynamical2,
}


def save_pickle(obj, path):
    """Save a Python object as a pickle file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def standardize_coef_trainvaltest(Xtr, Xva, Xte, eps=1e-8):
    """Standardize spline coefficients using train-set statistics only."""
    mu = Xtr.mean(axis=0, keepdims=True)
    sd = Xtr.std(axis=0, keepdims=True)
    sd = np.where(sd < eps, 1.0, sd)

    Xtr_s = (Xtr - mu) / sd
    Xva_s = (Xva - mu) / sd
    Xte_s = (Xte - mu) / sd

    return Xtr_s.astype(np.float32), Xva_s.astype(np.float32), Xte_s.astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operator", type=str, required=True, choices=sorted(OPERATOR_MAP.keys()))
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    operator_name = args.operator
    seed = args.seed

    # Build dataset and result paths.
    filename = f"{operator_name}_seed{seed}.pkl"

    dataset_path = os.path.join("mydataset", filename)
    result_path = os.path.join("results", "sno", filename)

    # Set random seeds.
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Parameters for SNO
    n_Bsplines = 30
    hidden_dim_coef1 = 128
    hidden_dim_coef2 = 64
    hidden_dim_coef3 = 32
    hidden_dim_basis1 = 64
    hidden_dim_basis2 = 32
    latent_dim = 32
    n_freqs = 1

    # Training hyperparameters
    batch_size = 32
    lr = 5e-4
    epochs = 500
    patience = 50
    weight_decay = 1e-6
    max_grad_norm = 5.0

    # B-spline settings
    bs_degree = 3
    bs_ridge = 1e-6

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    print("dataset_path:", dataset_path)

    # Load the pre-generated dataset.
    data = load_dataset(dataset_path)

    # Train split.
    x_obs_tr = data["train"]["x_obs"]
    x_val_tr = data["train"]["x_val"]
    y_obs_tr = data["train"]["y_obs"]
    y_val_tr = data["train"]["y_val"]

    # Validation split.
    x_obs_va = data["val"]["x_obs"]
    x_val_va = data["val"]["x_val"]
    y_obs_va = data["val"]["y_obs"]
    y_val_va = data["val"]["y_val"]

    # Test split. Predictions must be based on the incompletely and irregularly
    # observed X, not on the latent dense-grid x_true stored in the dataset.
    x_obs_te = data["test"]["x_obs"]
    x_val_te = data["test"]["x_val"]
    y_true_te = data["test"]["y_true"]

    # Encode only the observed irregular X values into spline coefficients.
    # The latent dense-grid x_true is intentionally not used here.
    Xcoef_tr = encode_x_list_to_bspline_coeffs(
        x_obs_tr,
        x_val_tr,
        n_basis=n_Bsplines,
        degree=bs_degree,
        ridge=bs_ridge,
    )
    Xcoef_va = encode_x_list_to_bspline_coeffs(
        x_obs_va,
        x_val_va,
        n_basis=n_Bsplines,
        degree=bs_degree,
        ridge=bs_ridge,
    )
    Xcoef_te = encode_x_list_to_bspline_coeffs(
        x_obs_te,
        x_val_te,
        n_basis=n_Bsplines,
        degree=bs_degree,
        ridge=bs_ridge,
    )

    # Standardize coefficients using train statistics only.
    Xcoef_tr, Xcoef_va, Xcoef_te = standardize_coef_trainvaltest(
        Xcoef_tr,
        Xcoef_va,
        Xcoef_te,
    )

    # Build datasets and dataloaders.
    train_ds_sp = FoFSplineDataset(Xcoef_tr, y_obs_tr, y_val_tr)
    val_ds_sp = FoFSplineDataset(Xcoef_va, y_obs_va, y_val_va)

    train_loader_sp = DataLoader(
        train_ds_sp,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_spline,
    )
    val_loader_sp = DataLoader(
        val_ds_sp,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_spline,
    )

    # Define the SNO model.
    model_sp = SNO(
        n_Bsplines=n_Bsplines,
        hidden_dim_coef1=hidden_dim_coef1,
        hidden_dim_coef2=hidden_dim_coef2,
        hidden_dim_coef3=hidden_dim_coef3,
        hidden_dim_basis1=hidden_dim_basis1,
        hidden_dim_basis2=hidden_dim_basis2,
        latent_dim=latent_dim,
        n_freqs=n_freqs,
    ).to(device)

    # Train the model.
    model_sp, _, history_sp = train_spline(
        model_sp,
        train_loader_sp,
        val_loader_sp,
        loss_fn=weighted_integral_mse,
        device=device,
        epochs=epochs,
        patience=patience,
        lr=lr,
        weight_decay=weight_decay,
        max_grad_norm=max_grad_norm,
        verbose_every=10,
    )

    # Evaluate predictions from the irregularly observed input against the
    # noise-free true response curve y_true.
    error_test = compute_error_spline(
        model_sp=model_sp,
        Xcoef=Xcoef_te,
        y_true=np.asarray(y_true_te, dtype=np.float32),
        device=device,
    )

    print(f"Test iRMSE = {error_test['irmse']:.6f}")

    # Save test error results.
    results = {
        "irmse": error_test["irmse"],
        "irse": error_test["irse"],
        "ise": error_test["ise"],
        "t_eval": error_test["t_eval"],
        "train_time": history_sp["train_time"],
    }

    save_pickle(results, result_path)
    print("saved:", result_path)


if __name__ == "__main__":
    main()
