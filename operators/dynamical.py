"""Dynamical-system operators used in the simulation study."""

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp


# Model with an analytic integral representation.
def model_dynamical1(s_dense, x_dense, t_obs, a=np.sqrt(2 / 0.152)):
    lambda_dyn = 0.1

    integrand = np.exp(lambda_dyn * s_dense) * x_dense
    cumint = cumulative_trapezoid(integrand, s_dense, initial=0.0)
    z_dense = np.exp(-lambda_dyn * s_dense) * cumint
    y_dense = a * np.tanh(z_dense)
    y_true = np.interp(t_obs, s_dense, y_dense)

    meta = {"a": a}
    return y_true, meta


# Model evaluated numerically with an ODE solver.
def dynsys2_rhs(t, y, x_of_t):
    y0 = float(np.atleast_1d(y)[0])
    g = -y0 - 0.5 * y0**3 + float(x_of_t(t)) + 0.3 * np.sin(2.0 * np.pi * t)
    return g

def model_dynamical2(s_dense, x_dense, t_obs, a=4.0):
    def x_of_t(t):
        return np.interp(t, s_dense, x_dense)

    sol = solve_ivp(
        fun=lambda t, y: dynsys2_rhs(t, y, x_of_t),
        t_span=(float(s_dense[0]), float(s_dense[-1])),
        y0=[0.0],
        t_eval=s_dense,
        method="RK45",
        rtol=1e-6,
        atol=1e-8,
    )
    if not sol.success:
        raise RuntimeError(f"ODE solver failed: {sol.message}")

    y_dense = a * sol.y[0]
    y_true = np.interp(t_obs, s_dense, y_dense)

    meta = {"a": a}
    return y_true, meta
