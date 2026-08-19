import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.bspline import bspline_design_matrix


class ffbnn(nn.Module):
    """B-spline-parameterized counterpart of the 4-4 FFDNN architecture."""

    def __init__(
        self,
        M: int,
        S: int,
        MY: int,
        basis_sizes=((5, 6), (7, 8), (9, 10)),
        degree: int = 3,
    ):
        super().__init__()
        self.M = M
        self.S = S
        self.MY = MY
        self.basis_sizes = basis_sizes
        self.degree = degree

        (k1_in, k1_out), (k2_in, k2_out), (k3_in, k3_out) = basis_sizes

        grid_x = np.linspace(0.0, 1.0, M)
        grid_h = np.linspace(0.0, 1.0, S)
        grid_y = np.linspace(0.0, 1.0, MY)

        # Fixed cubic B-spline basis matrices used in the FFBNN parameterization.
        # The intercept-free convention gives the requested number of basis functions.
        self.register_buffer(
            "B1_in",
            torch.tensor(
                bspline_design_matrix(grid_x, n_basis=k1_in, degree=degree, intercept=False),
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "B1_out",
            torch.tensor(
                bspline_design_matrix(grid_h, n_basis=k1_out, degree=degree, intercept=False),
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "B2_in",
            torch.tensor(
                bspline_design_matrix(grid_h, n_basis=k2_in, degree=degree, intercept=False),
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "B2_out",
            torch.tensor(
                bspline_design_matrix(grid_h, n_basis=k2_out, degree=degree, intercept=False),
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "B3_in",
            torch.tensor(
                bspline_design_matrix(grid_h, n_basis=k3_in, degree=degree, intercept=False),
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "B3_out",
            torch.tensor(
                bspline_design_matrix(grid_y, n_basis=k3_out, degree=degree, intercept=False),
                dtype=torch.float32,
            ),
        )

        # Layer 1: one input function -> four hidden functional channels.
        self.C1 = nn.ParameterList([
            nn.Parameter(0.01 * torch.randn(k1_in, k1_out))
            for _ in range(4)
        ])
        self.b1 = nn.ParameterList([
            nn.Parameter(torch.zeros(S))
            for _ in range(4)
        ])

        # Layer 2: four hidden channels -> four hidden channels.
        self.C2 = nn.ParameterList([
            nn.Parameter(0.01 * torch.randn(k2_in, k2_out))
            for _ in range(16)
        ])
        self.b2 = nn.ParameterList([
            nn.Parameter(torch.zeros(S))
            for _ in range(4)
        ])

        # Output layer: four hidden channels -> one output function.
        self.C3 = nn.ParameterList([
            nn.Parameter(0.01 * torch.randn(k3_in, k3_out))
            for _ in range(4)
        ])
        self.b3 = nn.Parameter(torch.zeros(MY))

    def _C2(self, in_ch: int, out_ch: int) -> nn.Parameter:
        return self.C2[in_ch * 4 + out_ch]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map a batch of common-grid input curves to common-grid output curves."""
        # Layer 1. The /M factor approximates the integral on the common input grid.
        x_basis = (x @ self.B1_in) / self.M
        h1 = []
        for out_ch in range(4):
            z = (x_basis @ self.C1[out_ch]) @ self.B1_out.T + self.b1[out_ch]
            h1.append(F.relu(z))

        # Layer 2.
        h2_basis = [(h @ self.B2_in) / self.S for h in h1]
        h2 = []
        for out_ch in range(4):
            z = self.b2[out_ch]
            for in_ch in range(4):
                z = z + (h2_basis[in_ch] @ self._C2(in_ch, out_ch)) @ self.B2_out.T
            h2.append(F.relu(z))

        # Output layer: linear, as in FFDNN.
        yhat = self.b3
        for in_ch in range(4):
            h_basis = (h2[in_ch] @ self.B3_in) / self.S
            yhat = yhat + (h_basis @ self.C3[in_ch]) @ self.B3_out.T

        return yhat
