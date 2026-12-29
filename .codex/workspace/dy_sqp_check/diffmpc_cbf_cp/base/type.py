from enum import Enum, unique
from typing import Dict, List, Tuple, Any, Optional, cast
import torch
from torch import Tensor
from copy import deepcopy
from numpy import ndarray

@unique
class SQPStatus(Enum):
    INIT: int               = 0
    CONVERGED: int          = 1
    LINE_SEARCH_FAILED: int = 2
    MAX_ITERATIONS: int     = 3
    NEED_RESTORE: int       = 4
    NON_DESCENT: int        = 5
    RETRY_REG: int          = 6
    NEXT_SQP: int           = 7
    FAILED: int             = 8


class SystemParams:
    def __init__(self, params: Optional[Dict]=None):
        params = self._preprocess_params(params)
        self._params = self._split_params(params)

    def __getitem__(self, key: str):
        return self._params[key]

    def get(self, key: str) -> Tuple[Dict, Dict]:
        return self._params.get(key)

    def getps(self, key: str) -> Dict:
        return self.get(key)[0]

    def insert(self, type: str, attr: str, value: Any, in_dim: Optional[int]=None):
        ps, psdims = self.get(type)
        ps[attr] = value
        psdims[attr] = in_dim

    def slice(self, idx: ndarray) -> 'SystemParams':
        _pms = dict()
        for key, pm in self._params.items():
            _ps, _psdims = pm
            _ps_temp = dict()
            for k, v in _ps.items():
                if _psdims[k] is not None:
                    _ps_temp[k] = (v[idx], _psdims[k])
                else:
                    _ps_temp[k] = (v, _psdims[k])
            _pms[key] = _ps_temp
        return SystemParams(_pms)

    def _preprocess_params(self, params: Optional[Dict]=None) -> Dict:
        if params is None: params = dict()
        for key in ['cost', 'dynamic', 'barrier']:
            if key not in params: params[key] = dict()
        return params

    def _split_params(self, params: Dict[str, Dict[str, Tuple[Any, Optional[int]]]]) -> Dict[str, Tuple[Dict, Dict]]:
        _params = dict()
        for key, pitem in params.items():
            _ps, _psdims = dict(), dict()
            for k, v in pitem.items():
                _ps[k] = v[0]
                _psdims[k] = v[1]
            _params[key] = (_ps, _psdims)
        return _params

EMPTYPARAM = SystemParams(None)