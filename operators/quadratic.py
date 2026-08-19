# Quadratic model:
# X ~ GP(0, Matérn)
# I0 = ∫ 5sin(2πs)*X(s)ds
# Ia = ∫ 5sin(3πs)*X(s)ds
# Ib = ∫ 5sin(πs)*X(s)ds
# Y(t) = a*{3 sin(3π t) * I0 + 5 sin(π t) * (Ia * Ib)}

import numpy as np
from .integral import integrate_sin_x

def model_quadratic(s_dense, x_dense, t_obs, a=np.sqrt(2/133.506)):
    I0 = integrate_sin_x(s_dense, x_dense, c=5.0, k=2.0)
    Ia = integrate_sin_x(s_dense, x_dense, c=5.0, k=3.0)
    Ib = integrate_sin_x(s_dense, x_dense, c=5.0, k=1.0)
    y_true = a*(
        3.0 * np.sin(3.0 * np.pi * t_obs) * I0
        + 5.0 * np.sin(np.pi * t_obs) * (Ia * Ib)
    )
    meta = {"I0": I0, "Ia": Ia, "Ib": Ib}
    return y_true, meta
