"""Evaluate the road barrier at the next reference cross section."""
import csv
import numpy as np


def lateral(r, x):
    t = r['psi'][1]
    return (np.array(x[:2]) - r['pref'][1]) @ np.array([-np.sin(t), np.cos(t)])


def road(r, x, margin):
    angle = x[2] - r['psi'][1]
    edge = 2.2575 * np.sqrt(np.sin(angle)**2 + .001) + .926 * np.sqrt(np.cos(angle)**2 + .001) + margin
    en = lateral(r, x)
    return np.array([r['left'][1][0] - edge - en, r['right'][1][0] - edge + en])


def save(file, rows):
    with open(file + '.csv', 'w') as dst:
        w = csv.DictWriter(dst, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


