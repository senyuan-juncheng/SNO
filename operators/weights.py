import numpy as np

def trapz_weights_unit_interval(x):
    """
    Quadrature weights on [0,1] using trapezoidal rule on the observed grid
    and zeroth-order extension beyond the boundary observations.

    Works for any strictly increasing grid x in [0,1], including x[0]=0 and/or x[-1]=1.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    L = len(x)

    if L < 2:
        raise ValueError("Need at least 2 points.")
    if np.any(np.diff(x) <= 0):
        raise ValueError("Grid must be strictly increasing (no duplicates).")
    if x[0] < 0 or x[-1] > 1:
        raise ValueError("Grid must lie in [0,1].")

    w = np.zeros(L, dtype=float)
    w[0] = 0.5 * (x[0] + x[1])
    w[-1] = 1.0 - 0.5 * (x[-2] + x[-1])
    if L > 2:
        w[1:-1] = 0.5 * (x[2:] - x[:-2])

    return w
