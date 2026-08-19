import torch
import torch.nn as nn

class BasisNet(nn.Module):
    def __init__(self, eval_dim, hidden_dim1, hidden_dim2, output_dim, n_freqs=0):
        super().__init__()
        self.eval_dim = eval_dim
        self.n_freqs = n_freqs
        in_dim = eval_dim if n_freqs <= 0 else eval_dim + 2 * n_freqs

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim1), nn.Tanh(),
            nn.Linear(hidden_dim1, hidden_dim2), nn.Tanh(),
            nn.Linear(hidden_dim2, output_dim)
        )

    def fourier_features(self, t):
        # t: (B, Ly, eval_dim)
        if self.n_freqs <= 0:
            return t

        freqs = torch.arange(
            1, self.n_freqs + 1,
            device=t.device,
            dtype=t.dtype
        )  # (n_freqs,)

        arg = 2.0 * torch.pi * t * freqs  # (B, Ly, n_freqs) when eval_dim=1
        return torch.cat([t, torch.sin(arg), torch.cos(arg)], dim=-1)

    def forward(self, t):
        t_feat = self.fourier_features(t)
        return self.net(t_feat)


class CoefficientNet(nn.Module):
    def __init__(self, input_dim, hidden_dim1, hidden_dim2, hidden_dim3, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim1), nn.ReLU(),
            nn.Linear(hidden_dim1, hidden_dim2), nn.ReLU(),
            nn.Linear(hidden_dim2, hidden_dim3), nn.ReLU(),
            nn.Linear(hidden_dim3, output_dim)
        )

    def forward(self, x_coef):
        return self.net(x_coef)  # (B, latent_dim)


class SNO(nn.Module):
    def __init__(
        self,
        n_Bsplines,
        hidden_dim_coef1, hidden_dim_coef2, hidden_dim_coef3,
        hidden_dim_basis1, hidden_dim_basis2,
        latent_dim,
        n_freqs=0
    ):
        super().__init__()

        self.coefficient_net = CoefficientNet(
            input_dim=n_Bsplines,
            hidden_dim1=hidden_dim_coef1,
            hidden_dim2=hidden_dim_coef2,
            hidden_dim3=hidden_dim_coef3,
            output_dim=latent_dim
        )

        self.basis_net = BasisNet(
            eval_dim=1,
            hidden_dim1=hidden_dim_basis1,
            hidden_dim2=hidden_dim_basis2,
            output_dim=latent_dim,
            n_freqs=n_freqs
        )


    def forward(self, x_coef, t_pad):
        # x_coef: (B, K),  t_pad: (B, Ly)
        coef = self.coefficient_net(x_coef)              # (B, p)
        basis = self.basis_net(t_pad.unsqueeze(-1))      # (B, Ly, p)

        yhat = (basis * coef.unsqueeze(1)).sum(dim=-1)   # (B, Ly)
        return yhat
