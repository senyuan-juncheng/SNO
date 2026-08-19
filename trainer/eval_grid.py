import numpy as np
import torch


@torch.no_grad()
def compute_error_grid(
    model_gr,
    x,
    y_true,
    device,
    domain=(0.0, 1.0),
):
    x = np.asarray(x, dtype=np.float32)
    y_true = np.asarray(y_true, dtype=np.float64)

    n, G = y_true.shape
    t_eval = np.linspace(domain[0], domain[1], G, dtype=np.float64)

    x_t = torch.as_tensor(x, dtype=torch.float32, device=device)

    model_gr.eval()
    y_pred_grid = model_gr(x_t).detach().cpu().numpy().astype(np.float64)

    out_dim = y_pred_grid.shape[1]
    t_out = np.linspace(domain[0], domain[1], out_dim, dtype=np.float64)

    if out_dim == G:
        y_pred = y_pred_grid
    else:
        y_pred = np.vstack([
            np.interp(t_eval, t_out, y_pred_grid[i])
            for i in range(n)
        ])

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
