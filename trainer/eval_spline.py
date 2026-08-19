import numpy as np
import torch


@torch.no_grad()
def compute_error_spline(
    model_sp,
    Xcoef,
    y_true,
    device,
):
    Xcoef = np.asarray(Xcoef, dtype=np.float32)
    y_true = np.asarray(y_true, dtype=np.float64)

    n, G = y_true.shape

    xcoef_t = torch.tensor(Xcoef, dtype=torch.float32, device=device)
    t_eval = np.linspace(0.0, 1.0, G, dtype=np.float32)
    t_eval_t = torch.tensor(
        np.broadcast_to(t_eval, (n, G)),
        dtype=torch.float32,
        device=device,
    )

    model_sp.eval()
    y_pred = model_sp(xcoef_t, t_eval_t).detach().cpu().numpy().astype(np.float64)

    squared_error = (y_pred - y_true) ** 2

    # sample-wise integrated squared error
    ise = np.trapz(squared_error, t_eval, axis=1)

    # sample-wise integrated root squared error
    irse = np.sqrt(ise)

    # integrated root mean squared error
    irmse = np.sqrt(np.mean(ise))

    return {
        "irmse": float(irmse),
        "irse": irse,
        "ise": ise,
        "t_eval": t_eval,
    }
