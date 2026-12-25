from abc import ABC, abstractmethod
from typing import Dict, Tuple, Union, Optional, Callable, Any
import torch
from torch import Tensor
import torch.nn as nn
from .base import DerivativesFunctionWrapper

class Cost(ABC, nn.Module):
    def __init__(
            self,
            nx: int,
            nu: int,
            nb: int,
            T: int,
            device: torch.device,
            dtype: torch.dtype,
        ):
        super().__init__()
        self._nx = nx
        self._nu = nu
        self._nb = nb
        self._T = T
        self._ntau = self._nx + self._nu
        self._device = device
        self._dtype = dtype
        self._cost_func = DerivativesFunctionWrapper(self._define_cost_function)

    def get_cost(self, tau: Tensor, params: Tuple[Dict, Dict], order: int=0):
        return self._cost_func(tau, params, order=order)

    def to(self, device: Optional[torch.device], dtype: Optional[torch.dtype]):
        if device is not None: self._device = device
        if dtype is not None: self._dtype = dtype
        return super().to(device, dtype)

    @abstractmethod
    def _get_hidden(self, x: Tensor, *args, **kwargs):
        ...

    @abstractmethod
    def _define_cost_function(self, tau: Tensor, params: Dict[str, Any]):
        '''
        In here, define the cost function:
            Input: [T+1, ntau]
            Output: [T+1, ]
        '''


class Dynamic(ABC, nn.Module):
    def __init__(
            self,
            nx: int,
            nu: int,
            T: int,
            device: torch.device,
            dtype: torch.dtype,
        ):
        super().__init__()
        self._nx = nx
        self._nu = nu
        self._T = T
        self._ntau = self._nx + self._nu
        self._device = device
        self._dtype = dtype
        self._dym_equ = DerivativesFunctionWrapper(self._define_dynamic_equation)
    
    def forward(self, tau: Tensor, params: Tuple[Dict, Dict], order: int=0) -> Tensor:
        return self._dym_equ(tau, params, order=order)
    
    def to(self, device: Optional[torch.device], dtype: Optional[torch.dtype]):
        if device is not None: self._device = device
        if dtype is not None: self._dtype = dtype
        return super().to(device, dtype)

    @abstractmethod
    def _get_hidden(self, tau: Tensor, *args, **kwargs):
        ...

    def heading_curv(self, tau: Tensor, dveq: Tensor) -> Tensor:
        ...
    
    @abstractmethod
    def _define_dynamic_equation(self, tau: Tensor, params: Dict[str, Any]) -> Tensor:
        '''
        In here, define the dynamic equation:
            Input: [T+1, ntau]
            Output: [T+1, nx]
        '''


class Barrier(ABC, nn.Module):
    def __init__(
            self,
            nx: int,
            nu: int,
            nb: int,
            T: int,
            m: int, # m-order CBF
            device: torch.device,
            dtype: torch.dtype,
        ):
        super().__init__()
        self._nx = nx
        self._nu = nu
        self._nb = nb
        self._T = T
        self._m = m
        self._ntau = self._nx + self._nu
        self._device = device
        self._dtype = dtype
        self._bar_func = DerivativesFunctionWrapper(self._define_barrier_function)

    def forward(self, x: Tensor, params: Tuple[Dict, Dict], order: int=0) -> Tensor:
        return self._bar_func(x, params, order=order)

    def to(self, device: Optional[torch.device], dtype: Optional[torch.dtype]):
        if device is not None: self._device = device
        if dtype is not None: self._dtype = dtype
        return super().to(device, dtype)
    
    @abstractmethod
    def _get_hidden(self, x: Tensor, *args, **kwargs):
        ...

    @abstractmethod
    def _get_gamma(self, x: Tensor, *args, **kwargs) -> Tensor:
        ...
    
    @abstractmethod
    def _define_barrier_function(self, ipt: Tensor, params: Optional[Dict[str, Any]]) ->Tensor:
        '''
        In here, define the barrier equation:
            Input: [T+1, ntau]
            Output: [T+1, nx]
        '''

    def get_highorder_weight(self, pals: Tensor) -> Tensor: # penalty values
        '''
        Arguments:
            - pals[b, T, nb, m]: penalty values
        Returns:
            - brwt[b, nb, T+1-m, T+1]
        '''
        bsz = pals.shape[0]
        brwt = self._eye(self._T+1, self._T+1).view(1, 1, self._T+1, self._T+1)

        if self._m == 0:
            return brwt.expand(bsz, self._nb, -1, -1)

        for i in range(self._m):
            pal = (-(1 - pals[:, :self._T-i, :, i])).permute(0, 2, 1).unsqueeze(-1) # (b, nb, T-i, 1)
            brwt = pal * brwt[..., :-1, :] + brwt[..., 1:, :] # (b, nb, T-i, T+1)
        return brwt

    def _zeros(self, *size): return torch.zeros(*size, dtype=self._dtype, device=self._device)
    def _eye(self, n: int, m: int): return torch.eye(n, m, dtype=self._dtype, device=self._device)