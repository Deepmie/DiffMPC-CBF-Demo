import matplotlib.pyplot as plt
import numpy as np
from numpy import ndarray
import torch
from torch import Tensor
from typing import List, Dict, Optional, Tuple, Any
from .base import SQPStatus

def np2ts(*n: ndarray, device: Optional[torch.device]=None, dtype: Optional[torch.dtype]=None) -> List[Tensor]:
    return [torch.tensor(ni, device=device, dtype=dtype) for ni in n]
    
def bmv(m: Tensor, v: Tensor) -> Tensor:
    '''
    Argument:
        - m[b, a1, a2]
        - v[b, a2]
    '''
    return (m @ v.unsqueeze(-1)).squeeze(-1)

def outer(a: Tensor, b: Tensor) -> Tensor:
    '''
    Argument:
        - a[a1, a2]
        - b[a1, a2]
    '''
    return a.unsqueeze(-1) * b.unsqueeze(-2)

def get_lateral_error(xs: Tensor, prefs: Tensor, psirefs: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    '''
    Argument:
        - xs (N, T+1, nx)
        - pref (N, T+1, 2)
        - psiref (N, T+1, 1)
    Returns:
        - es (N, T+1, 1)
        - en (N, T+1, 1)
        - epsi (N, T+1, 1)
    '''
    psi = xs[..., 2: 3] # (N, T+1, 1)
    c, s = torch.cos(psirefs), torch.sin(psirefs)
    p_delta = xs[..., 0: 2] - prefs # (N, T+1, 2)
    es = c * p_delta[..., 0: 1] + s * p_delta[..., 1: 2] # (N, T+1, 1)
    en = -s * p_delta[..., 0: 1] + c * p_delta[..., 1: 2] # (N, T+1, 1)
    epsi = torch.atan2(torch.sin(psi - psirefs), torch.cos(psi - psirefs)) # (N, T+1, 1)
    return es, en, epsi


def bdiag(d):
    """Create a batch of diagonal matrices from a (batch, n) tensor."""
    return torch.diag_embed(d)

def get_sizes(G, A=None):
    if G.dim() == 2:
        nineq, nz = G.shape
        nBatch = 1
    elif G.dim() == 3:
        nBatch, nineq, nz = G.shape
    else:
        raise RuntimeError(f"G must be 2-D or 3-D, got shape {tuple(G.shape)}")

    if A is not None:
        neq = A.size(1) if A.numel() > 0 and A.dim() == 3 else (
            A.size(0) if A.numel() > 0 and A.dim() == 2 else 0
        )
    else:
        neq = None
    return nineq, nz, neq, nBatch