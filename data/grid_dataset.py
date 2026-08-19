import torch
from torch.utils.data import Dataset


class FoFGridDataset(Dataset):
    def __init__(self, x_grid_mat, y_grid_mat):
        self.x_grid_mat = torch.as_tensor(x_grid_mat, dtype=torch.float32)
        self.y_grid_mat = torch.as_tensor(y_grid_mat, dtype=torch.float32)

        if self.x_grid_mat.shape[0] != self.y_grid_mat.shape[0]:
            raise ValueError("x_grid_mat and y_grid_mat must have the same number of samples.")

    def __len__(self):
        return self.x_grid_mat.shape[0]

    def __getitem__(self, idx):
        return {
            "x_grid": self.x_grid_mat[idx],
            "y_grid": self.y_grid_mat[idx],
        }
