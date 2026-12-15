"""Instrument the parallel example without changing its optimizer or batch size."""
import os
from time import perf_counter
from unittest.mock import patch

import torch
from metadrive_parallel import main


class TimedMPC(main.ParallelDiffMPCBF):
    def _solve_qp_subproblem(self, *args, **kwargs):
        if not kwargs.get('grad', True):
            self.calls += 1
        return super()._solve_qp_subproblem(*args, **kwargs)

    def forward(self, *args, **kwargs):
        self.calls = 0
        self.debug_qp = bool(os.environ.get("DEBUG_QP"))
        torch.cuda.synchronize()
        start = perf_counter()
        z, status = super().forward(*args, **kwargs)
        torch.cuda.synchronize()
        print('solve', round(perf_counter() - start, 5), self.calls, status.tolist(), flush=True)
        return z, status


class TimedTrainer(main.Trainer):
    def train(self):
        self._N = int(os.getenv('STEPS', '200'))
        self._num_epoch = int(os.getenv('EPOCHS', '1'))
        if self._N < self._update_freq or self._N % self._update_freq:
            raise ValueError('Use a positive multiple of the update frequency (10).')
        modules = (self._mpc._cost, self._mpc._dynamic, self._mpc._barrier)
        before = [[p.detach().clone() for p in model.parameters()] for model in modules]
        torch.cuda.synchronize()
        start = perf_counter()
        result = super().train()
        print("returned", result)
        torch.cuda.synchronize()
        print('wall', perf_counter() - start)
        for model, initial in zip(modules, before):
            delta = torch.cat([(p.detach() - old).flatten() for p, old in zip(model.parameters(), initial)])
            if not delta.isfinite().all():
                raise FloatingPointError(type(model).__name__)
            print('parameter_delta', type(model).__name__, delta.norm().item())
        return result


if __name__ == '__main__':
    with patch.object(main, 'ParallelDiffMPCBF', TimedMPC), patch.object(main, 'Trainer', TimedTrainer):
        main.main(seed=int(os.getenv("SEED", "42")))
