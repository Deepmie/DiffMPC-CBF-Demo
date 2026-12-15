import torch
import numpy as np
from typing import List

class EnvSeedSampler:
    def __init__(self, start: int, end: int):
        self._start = start
        self._end = end

    def sample(self, N: int) -> List[int]:
        return np.random.randint(self._start, self._end, size=N).tolist()

def test():
    envseed_sampler = EnvSeedSampler(0, 100)
    s = envseed_sampler.sample(100)

    print(s)


if __name__ == '__main__':
    test()