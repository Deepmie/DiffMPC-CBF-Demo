"""Empirical CDF of verified convergence and errors relative to local differences."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from summary import load, rel, success, RESULTS


def plot():
    rows = load('paired')
    assert len(rows) == 720
    scaled = load('scaled')
    assert len(scaled) == 360
    sens = [a for a in load('sensitivity') if 'jac' in a]
    colors = {'gn': '#ba571e', 'reduced': '#19629d', 'exact': '#007e67', 'implicit': '#6a5393'}
    fig, axes = plt.subplots(1, 3, figsize=(13.3, 4.2), gridspec_kw={'width_ratios': [1.1, 1.1, 1]})
    fig.subplots_adjust(left=.052, right=.985, top=.79, bottom=.21, wspace=.28)
    for ax in axes:
        ax.spines[['left', 'right', 'top']].set_visible(False)
        ax.spines['bottom'].set_color('#acb5bf')
        ax.tick_params(length=0, pad=6, labelsize=9, colors='#33485e')
        ax.grid(axis='y', color='#eceef0', linewidth=.9)
        ax.set_axisbelow(True)
    for ax, data, title in zip(axes, [rows, scaled], ['QP scale 1', 'QP scale 10']):
        for m, label in [('reduced', 'Reduced'), ('gn', 'GN')]:
            for mode, suffix, style in [('dynamics', '', '--'), ('active', ' + active', '-')]:
                group = [r for r in data if (r['method'], r['ls']) == (m, mode)]
                if not group:
                    continue
                assert len(group) == 180
                counts = sorted(r['calls'] for r in group if success(r))
                xx = np.arange(101)
                ax.step(xx, np.searchsorted(counts, xx, side='right') / len(group), where='post',
                        lw=2, color=colors[m], ls=style, label=label+suffix)
        ax.set(xlim=(0, 100), ylim=(0, 1.02), xlabel='SQP calls including retries')
        ax.set_title(title, loc='left', fontsize=12, fontweight='bold', pad=10)
        ax.yaxis.set_major_formatter(PercentFormatter(1.))
        ax.legend(loc='lower right', fontsize=9, frameon=False)
    ax = axes[2]
    for j, name in enumerate(['exact', 'reduced', 'implicit', 'gn']):
        vals = [max(rel(r, name), 1e-12) for r in sens]
        for i, r in enumerate(sens):
            ax.scatter(j + (i % 9 - 4)*.042, vals[i], c=colors[name], alpha=.77, s=18,
                       marker='x' if r['gap'] > 1e-7 else 'o', linewidths=1)
        ax.plot([j-.28,j+.28], [np.median(vals)]*2, color='#182735', lw=2)
    ax.set_yscale('log')
    ax.set_xticks(range(4), ['Exact', 'Reduced', 'Implicit', 'GN'])
    ax.set_title('Relative gradient error', loc='left', fontsize=12, fontweight='bold', pad=10)
    ax.set_xlabel('x   Curvature changed by clipping', fontsize=9)
    fig.text(.052,.925, 'Verified convergence  /  180 matched frames', fontweight='bold', fontsize=14, color='#182735')
    fig.text(.718,.925, f'Local derivatives  /  {len(sens)} frames', fontweight='bold', fontsize=14, color='#182735')
    fig.savefig(RESULTS / 'comparison.png', dpi=160)


if __name__ == '__main__':
    plot()
