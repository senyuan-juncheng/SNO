import torch
import torch.nn as nn
import torch.nn.functional as F


class ffdnn(nn.Module):
    """
    PyTorch implementation of the 4-4 FFDNN architecture used as a comparison method.

    Architecture:
      input x:            (batch, M)
      1st hidden layer:   4 parallel channels, each -> (batch, S)
      2nd hidden layer:   4 parallel channels, each mixes all 4 previous channels
      output layer:       sum of 4 channel-specific outputs -> (batch, MY)

    This is a grid-based network, not a DeepONet-style model.
    """

    def __init__(self, M: int, S: int, MY: int):
        super().__init__()
        self.M = M
        self.S = S
        self.MY = MY

        # ----- layer 1 -----
        self.W1 = nn.ParameterList([
            nn.Parameter(0.01 * torch.randn(M, S))
            for _ in range(4)
        ])
        self.b1 = nn.ParameterList([
            nn.Parameter(torch.zeros(S))
            for _ in range(4)
        ])

        # ----- layer 2 -----
        # W2[k][l] means: from layer1 channel k to layer2 channel l
        self.W2 = nn.ParameterList([
            nn.Parameter(0.01 * torch.randn(S, S))
            for _ in range(16)
        ])
        self.b2 = nn.ParameterList([
            nn.Parameter(torch.zeros(S))
            for _ in range(4)
        ])

        # ----- output layer -----
        self.W3 = nn.ParameterList([
            nn.Parameter(0.01 * torch.randn(S, MY))
            for _ in range(4)
        ])
        self.b3 = nn.Parameter(torch.zeros(MY))

    def _W2(self, in_ch: int, out_ch: int) -> nn.Parameter:
        # in_ch, out_ch are 0-based
        return self.W2[in_ch * 4 + out_ch]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, M)
        returns: (batch, MY)
        """
        # ----- layer 1 -----
        h1 = []
        for k in range(4):
            z = x @ self.W1[k] / self.M + self.b1[k]
            h1.append(F.relu(z))  # each: (batch, S)

        # ----- layer 2 -----
        h2 = []
        for out_ch in range(4):
            z = self.b2[out_ch]
            for in_ch in range(4):
                z = z + (h1[in_ch] @ self._W2(in_ch, out_ch)) / self.S
            h2.append(F.relu(z))  # each: (batch, S)

        # ----- output -----
        yhat = self.b3
        for k in range(4):
            yhat = yhat + (h2[k] @ self.W3[k]) / self.S

        return yhat
