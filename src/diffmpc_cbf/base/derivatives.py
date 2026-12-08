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

    def __call__(self, ipts: Tensor, params: Dict[str, Any], order: int=1) -> Tensor:
        '''
        Arguments:
            - ipt[b, N, nx]
        Returns:
            - Value
            zero[b, N, nf]
            one[b, N, nf, nx]
            two[b, N, nf, nx, nx]
        '''
        _params, _params_dims = self._split_params(params)

        def _one(ipt: Tensor, param: Dict[str, Any]):
            with torch.enable_grad():
                # ipt = ipt.detach().requires_grad_()
                # if not self._is_detect: self._detect_function(ipt, value)

                # directly return
                if order == 0:
                    value = self._func(ipt, param)
                    return value

                elif order == 1:
                    grad: Tensor = jacrev(self._func)(ipt, param)
                    return grad.diagonal(dim1=0, dim2=2).permute(2, 0, 1)

                elif order == 2:
                    hess: Tensor = hessian(self._func)(ipt, param)
                    return hess.diagonal(dim1=0, dim2=2).diagonal(dim1=2, dim2=4).permute(3, 0, 1, 2)
        
        return vmap(_one, in_dims=(0, _params_dims))(ipts, _params)
    
    def _detect_function(self, ipt: Tensor, value: Tensor):
        nx = ipt.ndimension()
        if nx != 2:
            raise ValueError(f'ipt must be two-dim value, you give a {nx}-dim, so error.')
        nf = value.ndimension()
        if nf != 2:
            raise ValueError(f'output of func must be two-dim value, you give a {nf}-dim, so error.')
        self._is_detect = True

    def _split_params(self, params: Dict[str, Tuple[Any, Optional[int]]]) -> Tuple[Dict[str, Any], Dict[str, Optional[int]]]:
        _ps, _psdims = dict(), dict()
        for key, value in params.items():
            _ps[key] = value[0]
            _psdims[key] = value[1]
        return _ps, _psdims