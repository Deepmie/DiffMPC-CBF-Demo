import torch
from torch import Tensor
import torch.nn as nn

class ContextNetwork(nn.Module):
    def __init__(self, context_dim, output_dim: int):
        super().__init__()
        self._net = nn.Sequential(
            nn.Linear(context_dim, 16),
            nn.Tanh(),
            nn.Linear(16, output_dim),
        )
    
    def forward(self, x: Tensor) -> Tensor: # ()
        return 1e-3 + 4.0 * torch.sigmoid(self._net(x))


class ResidualNetwork(nn.Module):
    def __init__(self, nx: int):
        super().__init__()
        self._net = nn.Sequential(
            nn.Linear(nx, 8),
            nn.Tanh(),
            nn.Linear(8, nx),
        )
        # Start with the bicycle model before any residual has been learned.
        nn.init.zeros_(self._net[-1].weight)
        nn.init.zeros_(self._net[-1].bias)

    def forward(self, x: Tensor) -> Tensor: # (nx, )
        return self._net(x) # (nx, )


class DeltaNetwork(nn.Module):
    def __init__(self, ipt_dim: int):
        super().__init__()
        self._net = nn.Sequential(
            nn.Linear(ipt_dim, 8),
            nn.Tanh(),
            nn.Linear(8, 1),
        )

    def forward(self, x: Tensor) -> Tensor: # (1, )
        return 0.02*torch.sigmoid(self._net(x))


class GammaNetwork(nn.Module):
    def __init__(self, in_dim: int, m: int):
        super().__init__()
        self._net = nn.Sequential(
            nn.Linear(in_dim, 16),
            nn.Tanh(),
            nn.Linear(16, m),
        )
        self._init_weight()

    def _init_weight(self):
        nn.init.zeros_(self._net[-1].weight)
        nn.init.constant_(self._net[-1].bias, -1.67)

    def forward(self, x: Tensor) -> Tensor:
        return 0.05 + 0.95 * torch.sigmoid(self._net(x))