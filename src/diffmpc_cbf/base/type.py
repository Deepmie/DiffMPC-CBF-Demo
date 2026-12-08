from enum import Enum, unique
from typing import Dict, List, Tuple, Any, cast
import torch
from torch import Tensor
from copy import deepcopy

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

class SystemParamsIterator:
    def __init__(self, datas: List[Dict]):
        self._datas = datas
        self._idx: int = 0
    
    def __iter__(self):
        return self
    
    def __next__(self):
        if self._idx >= len(self._datas):
            raise StopIteration
        
        value = self._data[self._idx]
        self._idx += 1
        return value

class SystemParams:
    def __init__(self, batch_size: int, **kwargs):
        '''
        kwargs:
            - key: kewards: str
            - value: (data: Any, is_batch: bool)
        '''
        kwargs = cast(Dict[str, Tuple[Any, bool]], kwargs)
        self._datas: List[Dict] = list()
        
        for i in range(batch_size):
            d = dict()
            for key, (value, is_batch) in kwargs:
                if is_batch: d[key] = value[i]
                else: d[key] = deepcopy(value)
            self._datas.append(d)
    
    def __iter__(self):
        return SystemParamsIterator(self._datas)
            