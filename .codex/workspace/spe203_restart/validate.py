import json
from pathlib import Path

import numpy as np
import torch
from check import read
from summarize import analyze

workspace = Path('log/ct-br-spe')
training = sorted(workspace.glob('2*/ckpt'))[-1]
evaluation = sorted(workspace.glob('eval/2*/metrics.json'))[-1]
metrics = json.loads(evaluation.read_text())
warm = read('warm')
for tag in ['default', 'render']:
    assert [x['z'] for x in read(tag)] == [x['z'] for x in warm]
assert len(warm) == len(metrics['steps'])
np.testing.assert_allclose([x['act'] for x in warm], [x['action'] for x in metrics['steps']],
                           rtol=0,
                           atol=1e-7)
summary = analyze('warm')
assert abs(metrics['result']['loss'] - summary['loss']) < 1e-9
assert metrics['result']['out'] and not metrics['result']['safe_arrive']
print('Evaluation aligned with training loss', metrics['result'])


def ck(path):
    return torch.load(path, weights_only=True, map_location='cpu')


new = ck(training / 'latest.pt')
ref = ck('cold.pt')
err = max(float((v - new['state_dict'][k]).abs().max()) for k, v in ref['state_dict'].items())
print('Adam update max difference', err)
assert err < 1e-10
assert new['metrics'] is None
print('Training outcome', ck(training / 'best_training.pt')['metrics'])
