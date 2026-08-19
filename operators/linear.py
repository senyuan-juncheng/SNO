# Linear model:
# X ~ GP(0, Matérn)
# I0 = ∫ 5 sin(2πs) X(s) ds
# Y(t) = a * I0 * 3 sin(3πt)

import numpy as np
from .integral import integrate_sin_x

def model_linear(s_dense, x_dense, t_obs, a=np.sqrt(2.0 / 9.07)):
    I0 = integrate_sin_x(s_dense, x_dense, c=5.0, k=2.0)
    y_true = a * I0 * (3.0 * np.sin(3.0 * np.pi * t_obs))
    meta = {"a": a, "I0": I0}
    return y_true, meta
