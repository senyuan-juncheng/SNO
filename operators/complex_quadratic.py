# Complex quadratic model:
# X ~ GP(0, Matérn)
# Ia = ∫ 5sin(3πs) X(s) ds
# Ib = ∫ 5sin(πs) X(s) ds
# Ix2s = ∫ s X(s)^2 ds
# Y(t) = a { t * Ix2s + (5sin(πt) * Ia * Ib)^2 }

import numpy as np
from .integral import integrate, integrate_sin_x

def model_complex_quadratic(s_dense, x_dense, t_obs, a=np.sqrt(2 / (5.43 * 10**5))):

    Ia = integrate_sin_x(s_dense, x_dense, c=5.0, k=3.0)
    Ib = integrate_sin_x(s_dense, x_dense, c=5.0, k=1.0)
    Ix2s = integrate(s_dense, s_dense * x_dense**2)
    IaIb = Ia * Ib

    y_true = a * (t_obs * Ix2s + (5.0 * np.sin(np.pi * t_obs) * IaIb) ** 2)
    meta = {"Ix2s": Ix2s, "Ia": Ia, "Ib": Ib, "IaIb": IaIb}
    return y_true, meta
