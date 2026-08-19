import pickle

def save_dataset(
    save_path,
    dense_grid,
    x_obs_tr, x_val_tr, y_obs_tr, y_val_tr, x_true_tr, y_true_tr,
    x_obs_va, x_val_va, y_obs_va, y_val_va, x_true_va, y_true_va,
    x_obs_te, x_val_te, y_obs_te, y_val_te, x_true_te, y_true_te,
    operator=None,
    seed=None,
    nu=None,
    lengthscale=None,
    sigma_f=None,
    sigma_eps=None,
):
    # x_true is intentionally stored even though it is not used as a model input.
    # It provides the latent dense-grid input curve for diagnostics and plotting.
    # Test prediction must remain based on the subject-specific observed X only.
    data = {
        "dense_grid": dense_grid,
        "train": {
            "x_obs": x_obs_tr,
            "x_val": x_val_tr,
            "y_obs": y_obs_tr,
            "y_val": y_val_tr,
            "x_true": x_true_tr,
            "y_true": y_true_tr,
        },
        "val": {
            "x_obs": x_obs_va,
            "x_val": x_val_va,
            "y_obs": y_obs_va,
            "y_val": y_val_va,
            "x_true": x_true_va,
            "y_true": y_true_va,
        },
        "test": {
            "x_obs": x_obs_te,
            "x_val": x_val_te,
            "y_obs": y_obs_te,
            "y_val": y_val_te,
            "x_true": x_true_te,
            "y_true": y_true_te,
        },
        "meta": {
            "operator_name": getattr(operator, "__name__", str(operator)) if operator is not None else None,
            "seed": seed,
            "nu": nu,
            "lengthscale": lengthscale,
            "sigma_f": sigma_f,
            "sigma_eps": sigma_eps,
        },
    }

    with open(save_path, "wb") as f:
        pickle.dump(data, f)


def load_dataset(save_path):
    with open(save_path, "rb") as f:
        return pickle.load(f)
