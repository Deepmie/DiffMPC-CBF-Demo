from typing import List, Dict, Optional, Tuple, Callable, Any
import torch
from torch import Tensor
from torch.func import jacrev, hessian, vmap

class DerivativesFunctionWrapper:
    def __init__(self, func: Callable[[Tensor], Tensor]):
        '''
        Arguments:
            - func: must be a function satisfy:
              Input of this func: [N, nx]
              Output of this func: [N, nf] (nf maybe is 1)
        '''
        self._func = func
        self._is_detect: bool = False

    def __call__(self, ipts: Tensor, params: Tuple[Dict, Dict], order: int=1) -> Tensor:
        '''
        Arguments:
            - ipt[b, N, nx]
        Returns:
            - Value
            zero[b, N, nf]
            one[b, N, nf, nx]
            two[b, N, nf, nx, nx]
        '''
        ps, psdims = params

        if order == 0:
            @torch.enable_grad()
            def _one(ipt: Tensor, param: Dict[str, Any]) -> Tensor:
                '''
                Arguments:
                    - ipt[N, nx]
                '''
                value = self._func(ipt, param)
                return value

        elif order == 1:
            @torch.enable_grad()
            def _one(ipt: Tensor, param: Dict[str, Any]) -> Tensor:
                '''
                Arguments:
                    - ipt[N, nx]
                '''
                grad: Tensor = jacrev(self._func_sum)(ipt, param) # (nf, N, nx)
                return grad.permute(1, 0, 2)

        elif order == 2:
            @torch.enable_grad()
            def _one(ipt: Tensor, param: Dict[str, Any]) -> Tensor:
                '''
                Arguments:
                    - ipt[N, nx]
                '''
                def _sum_jac(x: Tensor) -> Tensor: #  (N, nx)
                    jac = jacrev(self._func_sum)(x, param) # (nf, N, nx)
                    return jac.sum(dim=1) # (nf, nx)
                
                hessian = jacrev(_sum_jac)(ipt) # (nf, nx, N, nx)
                return hessian.permute(2, 0, 1, 3) # (N, nf, nx, nx)
        return vmap(_one, in_dims=(0, psdims))(ipts, ps)

    def _func_sum(self, x: Tensor, param: Dict[str, Any]) -> Tensor: # (N, nx) -> (nf)
        return self._func(x, param).sum(dim=0)
    
    def _detect_function(self, ipt: Tensor, value: Tensor):
        nx = ipt.ndimension()
        if nx != 2:
            raise ValueError(f'ipt must be two-dim value, you give a {nx}-dim, so error.')
        nf = value.ndimension()
        if nf != 2:
            raise ValueError(f'output of func must be two-dim value, you give a {nf}-dim, so error.')
        self._is_detect = True