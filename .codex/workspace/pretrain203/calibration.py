from pathlib import Path
from eval_models import data, runone, save, torch


# This score measures one-step optimism at a fixed section, excluding geometry and contact lag.
def calibrate():
    rows = []
    dev = '../road203/margin202'
    test = ['../road203/margin204', 'base_205', 'base_206']
    for kind in ['base', 'action', 'history', 'multi']:
        calibration = runone(dev, kind, 1)[:, 4]
        threshold = max(0., float(calibration.quantile(.95)))
        for name in test + ['pooled']:
            paths = test if name == 'pooled' else [name]
            score = torch.cat([runone(tag, kind, 1)[:, 4] for tag in paths])
            steer = torch.cat([data(tag)[1][:, 1] for tag in paths])
            for label, mask in [('all', steer.isfinite()), ('turn', steer.abs() > .4)]:
                s = score[mask]
                if not len(s): continue
                rows.append(
                    dict(model=kind,
                         test=Path(name).name,
                         subset=label,
                         n=len(s),
                         dev95=threshold,
                         test95=float(s.quantile(.95)),
                         exceed_pct=float((s > threshold).double().mean()) * 100))
    save('calibration.csv', rows)


if __name__ == '__main__': calibrate()
