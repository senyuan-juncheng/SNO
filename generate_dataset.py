import argparse
import numpy as np
import torch

from operators.linear import model_linear
from operators.cam import model_cam
from operators.single_index import model_single_index
from operators.multiple_index import model_multiple_index
from operators.quadratic import model_quadratic
from operators.complex_quadratic import model_complex_quadratic
from operators.dynamical import model_dynamical1, model_dynamical2

from data.xy_generator import generate_xy
from data.gp import load_or_create_matern_cholesky
from data.io import save_dataset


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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate function-to-function regression dataset."
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--operator",
        type=str,
        required=True,
        choices=sorted(OPERATOR_MAP.keys()),
        help="One of: " + ", ".join(sorted(OPERATOR_MAP.keys())),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    operator_name = args.operator
    operator = OPERATOR_MAP[operator_name]
    seed = args.seed

    # Fixed settings
    nu = 2.5
    lengthscale = 0.5
    sigma_f = 1.0
    sigma_eps = 1.0
    n_dense = 2001

    min_obs_x = 80
    max_obs_x = 120
    min_obs_y = 60
    max_obs_y = 90

    n_train = 500
    n_val = 200
    n_test = 500

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    print(f"operator: {operator_name}")
    print(f"seed: {seed}")

    torch.manual_seed(seed)
    np.random.seed(seed)
    seed_tr, seed_va, seed_te = seed, seed + 1, seed + 2

    # The Matérn covariance and dense grid are fixed across all seeds/operators.
    # Cache their Cholesky factor once in mydataset/ and reuse it everywhere.
    # If these GP/grid settings are ever changed, delete the cached .npy first;
    # see mydataset/README.md.
    dense_grid_for_gp = np.linspace(0.0, 1.0, n_dense, dtype=float)
    cholesky_path = "mydataset/matern_cholesky.npy"
    gp_cholesky = load_or_create_matern_cholesky(
        cache_path=cholesky_path,
        grid=dense_grid_for_gp,
        nu=nu,
        lengthscale=lengthscale,
        sigma_f=sigma_f,
    )

    dense_grid, x_obs_tr, x_val_tr, y_obs_tr, y_val_tr, x_true_tr, y_true_tr, _ = generate_xy(
        n_samples=n_train,
        model_fn=operator,
        min_obs_x=min_obs_x,
        max_obs_x=max_obs_x,
        min_obs_y=min_obs_y,
        max_obs_y=max_obs_y,
        nu=nu,
        lengthscale=lengthscale,
        sigma_f=sigma_f,
        sigma_eps=sigma_eps,
        seed=seed_tr,
        n_dense=n_dense,
        gp_cholesky=gp_cholesky,
    )

    _, x_obs_va, x_val_va, y_obs_va, y_val_va, x_true_va, y_true_va, _ = generate_xy(
        n_samples=n_val,
        model_fn=operator,
        min_obs_x=min_obs_x,
        max_obs_x=max_obs_x,
        min_obs_y=min_obs_y,
        max_obs_y=max_obs_y,
        nu=nu,
        lengthscale=lengthscale,
        sigma_f=sigma_f,
        sigma_eps=sigma_eps,
        seed=seed_va,
        n_dense=n_dense,
        gp_cholesky=gp_cholesky,
    )

    _, x_obs_te, x_val_te, y_obs_te, y_val_te, x_true_te, y_true_te, _ = generate_xy(
        n_samples=n_test,
        model_fn=operator,
        min_obs_x=min_obs_x,
        max_obs_x=max_obs_x,
        min_obs_y=min_obs_y,
        max_obs_y=max_obs_y,
        nu=nu,
        lengthscale=lengthscale,
        sigma_f=sigma_f,
        sigma_eps=sigma_eps,
        seed=seed_te,
        n_dense=n_dense,
        gp_cholesky=gp_cholesky,
    )

    save_path = f"mydataset/{operator_name}_seed{seed}.pkl"
    print("Data sizes:", len(x_obs_tr), len(x_obs_va), len(x_obs_te))

    save_dataset(
        save_path=save_path,
        dense_grid=dense_grid,
        x_obs_tr=x_obs_tr,
        x_val_tr=x_val_tr,
        y_obs_tr=y_obs_tr,
        y_val_tr=y_val_tr,
        x_true_tr=x_true_tr,
        y_true_tr=y_true_tr,
        x_obs_va=x_obs_va,
        x_val_va=x_val_va,
        y_obs_va=y_obs_va,
        y_val_va=y_val_va,
        x_true_va=x_true_va,
        y_true_va=y_true_va,
        x_obs_te=x_obs_te,
        x_val_te=x_val_te,
        y_obs_te=y_obs_te,
        y_val_te=y_val_te,
        x_true_te=x_true_te,
        y_true_te=y_true_te,
        operator=operator,
        seed=seed,
        nu=nu,
        lengthscale=lengthscale,
        sigma_f=sigma_f,
        sigma_eps=sigma_eps,
    )

    print(f"saved to {save_path}")


if __name__ == "__main__":
    main()
