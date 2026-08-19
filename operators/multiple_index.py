# multiple index model:
# X ~ GP(0, Matérn)
# I0 = ∫ 5sin(2πs) X(s) ds
# I1 = ∫ 4sin(5πs) X(s) ds
# Y(t) = a* (3sin(3πt) * I0)^2 (2sin(3πt) * I1)^2

import numpy as np
from .integral import integrate_sin_x

def model_multiple_index(s_dense, x_dense, t_obs, a=np.sqrt(2/291.12)):
    I0 = integrate_sin_x(s_dense, x_dense, c=5.0, k=2.0)
    I1 = integrate_sin_x(s_dense, x_dense, c=4.0, k=5.0)
    g = np.sin(3.0 * np.pi * t_obs)
    y_true = a*(3.0 * g * I0) ** 2 * (2.0 * g * I1) ** 2
    meta = {"I0": I0, "I1": I1}
    return y_true, meta
