# single index model:
# X ~ GP(0, Matérn)
# I0 = ∫ 5 sin(2π s) X(s) ds.
# Y(t) = a* (3sin(3πt) * I0)^2.

import numpy as np
from .integral import integrate_sin_x


def model_single_index(s_dense, x_dense, t_obs, a=np.sqrt(2/246.76)):
    I0 = integrate_sin_x(s_dense, x_dense, c=5.0, k=2.0)
    y_true = a*(3.0 * np.sin(3.0 * np.pi * t_obs) * I0) ** 2
    meta = {"I0": I0}
    return y_true, meta
