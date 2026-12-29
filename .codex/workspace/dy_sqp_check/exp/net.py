import torch
from torch import Tensor
import torch.nn as nn

class ContextNetwork(nn.Module):
    def __init__(self, context_dim: int, output_dim: int=6, eta: float=0.5):
        super().__init__()
        self._eta = eta
        self._net = nn.Sequential(
            nn.Linear(context_dim, 16),
            nn.Tanh(),
            nn.Linear(16, output_dim),
        )
        self._buffer_matrix()
        self._init_weight()
    
    def forward(self, x: Tensor) -> Tensor:
        res = torch.tanh(self._net(x))
        return self._base * torch.exp(self._eta * res)

    def _buffer_matrix(self):
        self._base: Tensor
        self.register_buffer('_base', torch.tensor([1.0, 1.0, 1.0, 1.0, 0.5, 0.5]))

    def _init_weight(self):
        nn.init.zeros_(self._net[-1].weight)
        nn.init.zeros_(self._net[-1].bias)


class DymNet(nn.Module):
    def __init__(self, ipt_dim: int, out_dim: int=7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ipt_dim, 48),
            nn.SiLU(),
            nn.Linear(48, 48),
            nn.SiLU(),
            nn.Linear(48, out_dim),
        )
        self._init_weight()

    def forward(self, x: Tensor) -> Tensor: # (ipt_dim, )
        return self.net(x) # (out_dim, )

    def _init_weight(self):
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)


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