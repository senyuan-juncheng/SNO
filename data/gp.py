"""Gaussian-process utilities for generating random input curves."""

from pathlib import Path

import numpy as np

def matern_kernel_1d(x, nu=2.5, lengthscale=0.5, sigma_f=1.0):
    x = np.asarray(x, dtype=float).reshape(-1)
    ell = float(lengthscale)
    if ell <= 0:
        raise ValueError("lengthscale must be positive.")
    if sigma_f <= 0:
        raise ValueError("sigma_f must be positive.")

    d = np.abs(x[:, None] - x[None, :]) / (ell + 1e-12)

    if np.isclose(nu, 0.5):
        K = np.exp(-d)
    elif np.isclose(nu, 1.5):
        sqrt3 = np.sqrt(3.0)
        K = (1.0 + sqrt3 * d) * np.exp(-sqrt3 * d)
    elif np.isclose(nu, 2.5):
        sqrt5 = np.sqrt(5.0)
        K = (1.0 + sqrt5 * d + (5.0 / 3.0) * d**2) * np.exp(-sqrt5 * d)
    else:
        raise ValueError("Unsupported nu without SciPy. Use nu in {0.5, 1.5, 2.5}.")

    return (sigma_f**2) * K


def load_or_create_matern_cholesky(
    cache_path,
    grid,
    nu=2.5,
    lengthscale=0.5,
    sigma_f=1.0,
    jitter=1e-8,
):
    """
    Load the shared Matérn Cholesky factor from disk, or create it once.

    The simulation uses the same GP covariance settings and dense grid for all
    seeds and operators, so this factor is common to the entire simulation.
    See mydataset/README.md before changing the GP/grid settings.
    """
    cache_path = Path(cache_path)
    grid = np.asarray(grid, dtype=float).reshape(-1)

    if cache_path.exists():
        L = np.load(cache_path)
        expected_shape = (len(grid), len(grid))
        if L.shape != expected_shape:
            raise ValueError(
                f"Cached Cholesky factor has shape {L.shape}, expected {expected_shape}. "
                f"Delete {cache_path} and regenerate it."
            )
        return L

    K = matern_kernel_1d(grid, nu=nu, lengthscale=lengthscale, sigma_f=sigma_f)
    K = K + float(jitter) * np.eye(len(grid))
    L = np.linalg.cholesky(K)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, L)
    return L


def sample_gp_batch(cholesky, n_samples, rng=None):
    """Generate independent GP realizations in one vectorized matrix multiply."""
    if rng is None:
        rng = np.random.default_rng()

    L = np.asarray(cholesky, dtype=float)
    if L.ndim != 2 or L.shape[0] != L.shape[1]:
        raise ValueError("cholesky must be a square 2D array.")

    z = rng.normal(size=(int(n_samples), L.shape[0]))
    return z @ L.T
