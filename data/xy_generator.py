import numpy as np
from .gp import sample_gp_batch


def random_irregular_grid(rng, m):
    """Draw and sort m independent observation locations from Unif(0, 1)."""
    return np.sort(rng.uniform(0.0, 1.0, size=int(m)))


def generate_xy(
    n_samples,
    model_fn,
    min_obs_x=80,
    max_obs_x=120,
    min_obs_y=60,
    max_obs_y=90,
    nu=2.5,
    lengthscale=0.5,
    sigma_f=1.0,
    sigma_eps=1.0,
    seed=None,
    n_dense=2001,
    a=None,
    x_dtype=np.float32,
    y_dtype=np.float32,
    grid_dtype=float,
    gp_cholesky=None,
):
    """
    Generate function-on-function regression data with subject-specific
    observation grids.

    For each sample:
      1) generate a latent input function X on a common dense grid,
      2) evaluate the noiseless output function Y = model_fn(X) once on the same dense grid,
      3) draw subject-specific X and Y observation locations independently from Unif(0, 1),
      4) evaluate the dense latent curves at those locations by numerical interpolation,
      5) add Gaussian noise only to the observed Y values.

    Notes
    -----
    - The model function is called only once per sample.
    - The X- and Y-observation locations are continuous random draws on [0, 1].
      The latent curves are represented numerically on the 2001-point dense grid,
      so their values at observation locations are obtained by linear interpolation.
    - x_true is the latent noise-free input curve on the dense grid. It is
      retained for diagnostics and visualization, but is not used as model input
      during training or test evaluation.
    - y_true is the latent noise-free response curve on the dense grid and is
      used as the target for test error evaluation.
    """
    if min_obs_x < 2 or max_obs_x < 2:
        raise ValueError("min_obs_x and max_obs_x must be at least 2.")
    if min_obs_y < 2 or max_obs_y < 2:
        raise ValueError("min_obs_y and max_obs_y must be at least 2.")
    if min_obs_x > max_obs_x:
        raise ValueError("min_obs_x must be <= max_obs_x.")
    if min_obs_y > max_obs_y:
        raise ValueError("min_obs_y must be <= max_obs_y.")
    if int(n_dense) < 2:
        raise ValueError("n_dense must be at least 2.")
    if not callable(model_fn):
        raise ValueError("model_fn must be callable.")

    rng = np.random.default_rng(seed)

    # Dense grid for the true curves: x_true and y_true
    dense_grid = np.linspace(0.0, 1.0, int(n_dense), dtype=float)

    if gp_cholesky is None:
        raise ValueError("gp_cholesky must be provided.")

    # Generate all latent GP input curves at once. This is mathematically
    # equivalent to sampling one curve at a time, but avoids a Python loop
    # around the large matrix multiplication.
    x_true_all = sample_gp_batch(gp_cholesky, n_samples=n_samples, rng=rng)

    # Subject-specific observations
    x_obs_list, x_val_list = [], []
    y_obs_list, y_val_list = [], []

    # Dense noiseless truth. x_true is kept only as latent reference information
    # for diagnostics/visualization; model fitting and test prediction use only
    # the subject-specific observed X values. y_true is used for test evaluation.
    x_true_list, y_true_list = [], []

    for _ in range(int(n_samples)):
        mx = int(rng.integers(min_obs_x, max_obs_x + 1))
        my = int(rng.integers(min_obs_y, max_obs_y + 1))

        s_obs = random_irregular_grid(rng, mx)
        t_obs = random_irregular_grid(rng, my)

        x_true = x_true_all[_]

        if a is None:
            y_true, _ = model_fn(dense_grid, x_true, dense_grid)
        else:
            y_true, _ = model_fn(dense_grid, x_true, dense_grid, a=a)

        x_obs_vals = np.interp(s_obs, dense_grid, x_true)
        y_obs_vals_true = np.interp(t_obs, dense_grid, y_true)
        y_obs_vals = y_obs_vals_true + sigma_eps * rng.normal(size=my)

        x_obs_list.append(np.asarray(s_obs, dtype=grid_dtype))
        x_val_list.append(np.asarray(x_obs_vals, dtype=x_dtype))
        y_obs_list.append(np.asarray(t_obs, dtype=grid_dtype))
        y_val_list.append(np.asarray(y_obs_vals, dtype=y_dtype))

        x_true_list.append(np.asarray(x_true, dtype=x_dtype))
        y_true_list.append(np.asarray(y_true, dtype=y_dtype))

    meta = {
        "model_name": getattr(model_fn, "__name__", "unknown_model"),
        "a": a,
        "n_samples": int(n_samples),
        "n_dense": int(n_dense),
        "min_obs_x": int(min_obs_x),
        "max_obs_x": int(max_obs_x),
        "min_obs_y": int(min_obs_y),
        "max_obs_y": int(max_obs_y),
        "nu": float(nu),
        "lengthscale": float(lengthscale),
        "sigma_f": float(sigma_f),
        "sigma_eps": float(sigma_eps),
        "observation_grid": "iid_uniform_0_1",
        "seed": seed,
    }

    return (
        np.asarray(dense_grid, dtype=grid_dtype),
        x_obs_list,
        x_val_list,
        y_obs_list,
        y_val_list,
        x_true_list,
        y_true_list,
        meta,
    )
