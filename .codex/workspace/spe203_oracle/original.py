"""Unmodified SPE barrier and traffic prediction for the control arm."""
from functools import partial
import sys
import replay

model = partial(replay.model, baseline=True)

if __name__ == '__main__':
    replay.run(int(sys.argv[1]), sys.argv[2], baseline=True)
