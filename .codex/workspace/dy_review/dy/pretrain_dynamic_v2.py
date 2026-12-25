"""Run collection once, then train any number of offline models in fresh folders."""
import argparse
from pathlib import Path
import torch
from .predy.collect import collect
from .predy.offline import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['collect', 'train', 'both'])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--modes', nargs='+', choices=['idm','noisy','random','mpc'],
                        default=['idm','noisy','random'])
    parser.add_argument('--seeds', type=int, nargs='+', choices=range(201,211), default=list(range(201,211)))
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--steps', type=int, default=320)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    a = parser.parse_args()
    if min(a.repeats, a.steps, a.epochs) < 1:
        parser.error('Steps, repeats and epochs must be positive')
    if len(set(a.seeds)) != len(a.seeds) or len(set(a.modes)) != len(a.modes):
        parser.error('Duplicate seed or mode')
    if a.stage != 'collect' and (a.out is None or a.out.exists() or a.out == a.data):
        parser.error('Choose a fresh --out directory separate from --data')
    if a.stage != 'train':
        collect(a.data,a.seeds,a.modes,a.repeats,a.steps,a.seed,a.device)
    if a.stage != 'collect':
        train(a.data,a.out,a.epochs,a.seed,a.device)


if __name__ == '__main__':
    main()
