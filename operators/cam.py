# Convolution additive model:
# X ~ GP(0, Matérn)
# I0 = ∫ X(s)^2 s ds  (trapz on irregular grid)
# Y(t) = a * I0 * t

import numpy as np
from .integral import integrate

def model_cam(s_dense, x_dense, t_obs, a=np.sqrt(2/0.1104)):
    I0 = integrate(s_dense, s_dense * x_dense**2)
    y_true = a*I0 * t_obs
    meta = {"I0": I0}
    return y_true, meta
