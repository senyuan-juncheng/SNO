import numpy as np
from .weights import trapz_weights_unit_interval


def integrate(grid, values):
    """
    Approximate ∫_0^1 f(s) ds on an irregular grid by the trapezoidal rule.

    Parameters
    ----------
    grid : array-like of shape (n,)
        Strictly increasing grid in [0, 1].
    values : array-like of shape (n,)
        Function values evaluated on `grid`.

    Returns
    -------
    float
        Trapezoidal approximation of the integral.
    """
    grid = np.asarray(grid, dtype=float).reshape(-1)
    values = np.asarray(values, dtype=float).reshape(-1)

    if grid.shape != values.shape:
        raise ValueError("grid and values must have the same shape.")

    w = trapz_weights_unit_interval(grid)
    return float(np.sum(values * w))


# ∫ X(s) * c*sin(kπs) ds
def integrate_sin_x(grid, x_vals, c, k):
    grid = np.asarray(grid, dtype=float).reshape(-1)
    x_vals = np.asarray(x_vals, dtype=float).reshape(-1)

    if grid.shape != x_vals.shape:
        raise ValueError("grid and x_vals must have the same shape.")

    return integrate(grid, float(c) * np.sin(float(k) * np.pi * grid) * x_vals)
