import time

import numpy as np
import torch
import torch.nn as nn

@torch.no_grad()
def evaluate_spline(model, loader, loss_fn, device):
    model.eval()
    loss_sum = 0.0
    n_total = 0

    for x_coef, t_pad, y_pad, mask_y, w_y in loader:
        x_coef = x_coef.to(device)
        t_pad = t_pad.to(device)
        y_pad = y_pad.to(device)
        mask_y = mask_y.to(device)
        w_y = w_y.to(device)

        yhat = model(x_coef, t_pad)
        loss = loss_fn(yhat, y_pad, mask_y, w_y)
        batch_size = int(x_coef.shape[0])
        loss_sum += float(loss.item()) * batch_size
        n_total += batch_size

    return loss_sum / n_total


def train_spline(
    model,
    train_loader,
    val_loader,
    loss_fn,
    device,
    epochs=500,
    lr=5e-4,
    weight_decay=1e-6,
    max_grad_norm=5.0,
    patience=10,
    verbose_every=10,
):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = float("inf")
    best_state = None
    epochs_no_improve = 0
    history = {"train_time": [], "train_loss": [], "val_loss": []}

    for ep in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_n = 0

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_start = time.perf_counter()

        for x_coef, t_pad, y_pad, mask_y, w_y in train_loader:
            x_coef = x_coef.to(device)
            t_pad = t_pad.to(device)
            y_pad = y_pad.to(device)
            mask_y = mask_y.to(device)
            w_y = w_y.to(device)

            yhat = model(x_coef, t_pad)
            loss = loss_fn(yhat, y_pad, mask_y, w_y)

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            opt.step()

            batch_size = int(x_coef.shape[0])
            train_loss_sum += float(loss.item()) * batch_size
            train_n += batch_size

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        history["train_time"].append(float(time.perf_counter() - train_start))
        train_loss = train_loss_sum / train_n
        history["train_loss"].append(float(train_loss))

        val_loss = evaluate_spline(model, val_loader, loss_fn=loss_fn, device=device)

        history["val_loss"].append(float(val_loss))

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if ep % verbose_every == 0 or ep == 1:
            print(
                f"Epoch {ep:4d} | "
                f"train {train_loss:.6f} | "
                f"val {val_loss:.6f} | "
                f"best {best_val:.6f}"
            )

        if epochs_no_improve >= patience:
            print(f"Early stopping at epoch {ep} (patience={patience}).")
            break

    history["num_epochs"] = len(history["train_time"])
    history["best_val"] = float(best_val)
    if history["val_loss"]:
        history["best_epoch"] = int(np.argmin(history["val_loss"]) + 1)

    model.load_state_dict(best_state)
    return model, best_val, history
