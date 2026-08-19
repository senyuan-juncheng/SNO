import numpy as np
import matplotlib.pyplot as plt
import torch


@torch.no_grad()
def plot_prediction_gr(
    model_gr,
    x,
    y_true,
    n_examples=16,
    nrows=4,
    ncols=4,
    t_plot=None,
    pred_label="FFDNN pred",
    truth_label="True regression (noiseless)",
    panel_title_prefix="Example",
    suptitle=None,
    figsize=(14, 12),
    savepath=None,
    device=None,
    domain=(0.0, 1.0),
):
    x = np.asarray(x, dtype=np.float32)
    y_true = np.asarray(y_true, dtype=np.float64)

    n, G = y_true.shape

    if t_plot is None:
        t_plot = np.linspace(domain[0], domain[1], G, dtype=np.float64)
    t_plot = np.asarray(t_plot, dtype=np.float64)

    if len(t_plot) != G:
        raise ValueError("len(t_plot) must match y_true.shape[1].")

    total_needed = nrows * ncols
    n_examples = min(n_examples, total_needed, n)

    if device is None:
        device = next(model_gr.parameters()).device

    x_t = torch.as_tensor(x, dtype=torch.float32, device=device)

    model_gr.eval()
    y_pred_grid = model_gr(x_t).detach().cpu().numpy().astype(np.float64)

    out_dim = y_pred_grid.shape[1]
    t_out = np.linspace(domain[0], domain[1], out_dim, dtype=np.float64)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True)
    axes = np.asarray(axes).ravel()

    for k in range(n_examples):
        ax = axes[k]
        ax.plot(t_out, y_pred_grid[k], linewidth=2, label=pred_label)
        ax.plot(t_plot, y_true[k], linewidth=2, linestyle="--", label=truth_label)
        ax.set_title(f"{panel_title_prefix} #{k}")

    for k in range(n_examples, len(axes)):
        axes[k].axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 0.98))

    if suptitle is not None:
        fig.suptitle(suptitle, y=1.02)

    fig.tight_layout()

    if savepath is not None:
        plt.savefig(savepath, dpi=300, bbox_inches="tight")

    plt.show()
