import numpy as np
from scipy.interpolate import BSpline

def make_open_uniform_knots(n_basis, degree=3):
    """Construct an open uniform knot sequence on [0, 1] for a B-spline basis."""
    if n_basis <= degree:
        raise ValueError("Need n_basis > degree.")
    n_internal = n_basis - degree - 1
    if n_internal > 0:
        internal = np.linspace(0.0, 1.0, n_internal + 2)[1:-1]
        knots = np.r_[np.zeros(degree + 1), internal, np.ones(degree + 1)]
    else:
        knots = np.r_[np.zeros(degree + 1), np.ones(degree + 1)]
    return knots

def bspline_design_matrix(x, n_basis, degree=3, intercept=True):
    """Evaluate B-spline basis functions at the supplied locations."""
    x = np.asarray(x, dtype=float).reshape(-1)

    # With intercept=False, construct one additional basis function and drop
    # the first column so that the returned matrix has n_basis columns.
    n_full = n_basis if intercept else n_basis + 1
    knots = make_open_uniform_knots(n_full, degree)
    Phi_full = np.zeros((len(x), n_full), dtype=float)

    for r in range(n_full):
        coef = np.zeros(n_full, dtype=float)
        coef[r] = 1.0
        b = BSpline(knots, coef, degree, extrapolate=False)
        vals = b(x)
        vals = np.where(np.isfinite(vals), vals, 0.0)
        Phi_full[:, r] = vals

    if intercept:
        return Phi_full
    return Phi_full[:, 1:]

def fit_bspline_coeffs(s_obs, x_vals, n_basis, degree=3, ridge=1e-6):
    """Fit B-spline coefficients to one irregularly observed curve by ridge least squares."""
    s_obs = np.asarray(s_obs, dtype=float).reshape(-1)
    x_vals = np.asarray(x_vals, dtype=float).reshape(-1)

    Phi = bspline_design_matrix(s_obs, n_basis=n_basis, degree=degree)
    K = Phi.shape[1]
    A = Phi.T @ Phi + ridge * np.eye(K)
    b = Phi.T @ x_vals
    c = np.linalg.solve(A, b)
    return c

def encode_x_list_to_bspline_coeffs(x_obs_list, x_val_list, n_basis, degree=3, ridge=1e-6):
    """Encode a collection of irregular X curves as B-spline coefficients, mainly for SNO inputs."""
    n = len(x_obs_list)
    Xcoef = np.zeros((n, n_basis), dtype=np.float32)
    for i in range(n):
        Xcoef[i] = fit_bspline_coeffs(
            x_obs_list[i], x_val_list[i],
            n_basis=n_basis, degree=degree, ridge=ridge
        ).astype(np.float32)
    return Xcoef
