import argparse
import os
import pickle
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch import nn

from data.io import load_dataset
from data.grid_dataset import FoFGridDataset
from nn.ffbnn import ffbnn
from trainer.trainer_grid import train_grid
from trainer.eval_grid import compute_error_grid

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operator", type=str, required=True, choices=sorted(OPERATOR_MAP.keys()))
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    operator_name = args.operator
    seed = args.seed

    # Build dataset/result paths.
    filename = f"{operator_name}_seed{seed}.pkl"

    dataset_path = os.path.join("mydataset", filename)
    result_path = os.path.join("results", "ffbnn", filename)

    # Set random seeds.
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Device.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    print("dataset_path:", dataset_path)

    # Training hyperparameters
    batch_size = 32
    epochs = 500
    lr = 5e-4
    patience = 50
    weight_decay = 1e-6
    max_grad_norm = 5.0

    # FFBNN hidden layer dimension
    hidden_width = 30

    # Common equally spaced grids used by FFBNN.
    n_grid_x = 100
    n_grid_y = 75

    # Load dataset.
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

    # FFBNN uses the same common-grid preprocessing as FFDNN, so interpolate
    # each observed curve onto equally spaced input/output grids.
    grid_x = np.linspace(0.0, 1.0, n_grid_x)
    grid_y = np.linspace(0.0, 1.0, n_grid_y)

    x_tr = torch.from_numpy(np.array(
        [np.interp(grid_x, obs, val) for obs, val in zip(x_obs_tr, x_val_tr)],
        dtype=np.float32,
    ))
    y_tr = torch.from_numpy(np.array(
        [np.interp(grid_y, obs, val) for obs, val in zip(y_obs_tr, y_val_tr)],
        dtype=np.float32,
    ))

    x_va = torch.from_numpy(np.array(
        [np.interp(grid_x, obs, val) for obs, val in zip(x_obs_va, x_val_va)],
        dtype=np.float32,
    ))
    y_va = torch.from_numpy(np.array(
        [np.interp(grid_y, obs, val) for obs, val in zip(y_obs_va, y_val_va)],
        dtype=np.float32,
    ))

    # FFBNN uses the same common-grid test input as FFDNN, constructed by
    # interpolating the observed irregular X onto the common grid.
    # This is still an incomplete-observation evaluation; x_true is not used.
    x_te = torch.from_numpy(np.array(
        [np.interp(grid_x, obs, val) for obs, val in zip(x_obs_te, x_val_te)],
        dtype=np.float32,
    ))

    # Build datasets and dataloaders.
    train_ds_gr = FoFGridDataset(x_grid_mat=x_tr, y_grid_mat=y_tr)
    val_ds_gr = FoFGridDataset(x_grid_mat=x_va, y_grid_mat=y_va)

    train_loader_gr = DataLoader(
        train_ds_gr,
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader_gr = DataLoader(
        val_ds_gr,
        batch_size=batch_size,
        shuffle=False,
    )

    # Define FFBNN with the same depth, channel counts, hidden-grid width,
    # and activations as FFDNN; the functional weights are B-spline parameterized.
    model_gr = ffbnn(
        M=x_tr.shape[1],
        S=hidden_width,
        MY=y_tr.shape[1],
        basis_sizes=((5, 6), (7, 8), (9, 10)),
        degree=3,
    ).to(device)

    loss_fn = nn.MSELoss()

    # Train the model.
    model_gr, _, history_gr = train_grid(
        model_gr,
        train_loader_gr,
        val_loader_gr,
        loss_fn=loss_fn,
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
    error_test = compute_error_grid(
        model_gr=model_gr,
        x=x_te,
        y_true=np.asarray(y_true_te, dtype=np.float32),
        device=device,
    )

    print(f"Test iRMSE = {error_test['irmse']:.6f}")

    result = {
        "irmse": error_test["irmse"],
        "irse": error_test["irse"],
        "ise": error_test["ise"],
        "t_eval": error_test["t_eval"],
        "train_time": history_gr["train_time"],
    }

    save_pickle(result, result_path)
    print("saved:", result_path)


if __name__ == "__main__":
    main()
