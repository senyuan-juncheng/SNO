import numpy as np
import torch
from torch.utils.data import Dataset
from operators.weights import trapz_weights_unit_interval


class FoFSplineDataset(Dataset):
    def __init__(self, x_coef_mat, y_obs_list, y_val_list):
        self.x_coef_mat = np.asarray(x_coef_mat, dtype=np.float32)
        self.y_obs_list = y_obs_list
        self.y_val_list = y_val_list

    def __len__(self):
        return self.x_coef_mat.shape[0]

    def __getitem__(self, idx):
        return self.x_coef_mat[idx], self.y_obs_list[idx], self.y_val_list[idx]


def collate_spline(batch):
    """
    Returns:
      x_coef : (B, K)
      t_pad  : (B, Ly)
      y_pad  : (B, Ly)
      mask_y : (B, Ly)
      w_y    : (B, Ly)
    """
    B = len(batch)
    K = len(batch[0][0])
    y_lens = [len(b[1]) for b in batch]
    Ly = max(y_lens)

    x_coef = torch.zeros(B, K, dtype=torch.float32)
    t_pad  = torch.zeros(B, Ly, dtype=torch.float32)
    y_pad  = torch.zeros(B, Ly, dtype=torch.float32)
    mask_y = torch.zeros(B, Ly, dtype=torch.float32)
    w_y    = torch.zeros(B, Ly, dtype=torch.float32)

    for i, (coef_i, t_obs, y_vals) in enumerate(batch):
        ly = len(t_obs)

        x_coef[i] = torch.from_numpy(np.asarray(coef_i, dtype=np.float32))
        t_pad[i, :ly] = torch.from_numpy(np.asarray(t_obs, dtype=np.float32))
        y_pad[i, :ly] = torch.from_numpy(np.asarray(y_vals, dtype=np.float32))
        mask_y[i, :ly] = 1.0

        w = trapz_weights_unit_interval(np.asarray(t_obs, dtype=float)).astype(np.float32)
        w_y[i, :ly] = torch.from_numpy(w)

    return x_coef, t_pad, y_pad, mask_y, w_y
