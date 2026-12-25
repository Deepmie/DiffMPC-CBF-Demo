import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Polygon
from inspect_runs import load
import numpy as np
import json


def footprint(ax, p, yaw, length, width, color):
    c, s = np.cos(yaw), np.sin(yaw)
    corners = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * [length / 2, width / 2]
    ax.add_patch(
        Polygon(p + corners @ np.array([[c, s], [-s, c]]),
                facecolor=color + '25',
                edgecolor=color,
                lw=1.6))


base = load('base')
joint = load('timed15')
d = base[102]
with open('refs.json') as f:
    r = json.load(f)['102']
j = r['planner']['slot']
red, green, blue = '#c44332', '#008576', '#344867'
fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), layout='constrained', height_ratios=(1.13, 1))
ax, bx = axes
for a in axes:
    a.spines[['top', 'right', 'left', 'bottom']].set_visible(False)
    a.set_axisbelow(True)
    a.grid(color='#dfe5e8', linewidth=.65)
    a.tick_params(length=0, pad=6, colors=blue)
ax.set_title('A    Same state at k = 102   /   Reference footprints 1.5 s ahead',
             loc='left',
             fontweight='bold',
             color=blue,
             pad=9)
for spec, name, color in [(d, 'Original reference', red), (r, 'Retimed reference', green)]:
    p = np.array(spec['pref'])
    ax.plot(*p.T, 'o-', color=color, lw=2, ms=3.8, label=name)
    footprint(ax, p[-1], spec['psi'][-1], 4.515, 1.852, color)
p = np.array(d['p'])[:, j]
ax.plot(*p.T, ':', color=blue, lw=2, label='Predicted truck')
footprint(ax, p[-1], d['yaw'][-1][j], d['length'][j], d['width'][j], blue)
ax.set_xlim(75, 100)
ax.set_ylim(-19, -10.5)
ax.legend(loc='upper left', ncol=3, frameon=False, fontsize=9.5)
ax.set_aspect('equal', adjustable='box')
ax.set_ylabel('y (m)')
ax.set_xlabel('x (m)')
bx.set_title('B    Closed-loop ego speed   /   Seed 203, epoch 199',
             loc='left',
             fontweight='bold',
             color=blue,
             pad=9)
for rows, label, col in [(base, 'Original', red), (joint, 'Retimed, 1.5 s headway', green)]:
    bx.plot([q['k'] for q in rows], [q['x'][3] for q in rows], lw=2.2, color=col, label=label)
bx.axvline(79, color=blue, ls=':', lw=1)
bx.text(80, 1., 'First target change', color=blue, fontsize=9)
bx.scatter(118, base[-1]['x'][3], color=red, s=40, zorder=4)
bx.text(121, 8.75, 'Collision on step 119', color=red, fontsize=9)
bx.scatter(302, joint[-1]['x'][3], color=green, s=40, zorder=4)
bx.text(301, 9.55, 'Arrived on step 303', ha='right', color=green, fontsize=9)
bx.set_ylim(0, 11)
bx.set_xlim(60, 307)
bx.set_ylabel('Speed (m/s)')
bx.set_xlabel('Control index k')
bx.legend(loc='lower right', frameon=False, ncol=2, fontsize=9)
fig.savefig('comparison.png', dpi=135, facecolor='white')
