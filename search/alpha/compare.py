"""Score Model Alpha and its five parents on writing that Alpha was not fitted to.

Run from the repository root:  python search/alpha/compare.py
Needs photo/requirements.txt.
"""
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ('search/alpha', 'search', 'photo', 'tests')]
from data import extract, mnist, uci
from handwriting import prepare
from pen import scans
from merge import archived, weights

if __name__ == '__main__':
    items = scans(fitting=False)
    with Pool() as pool:
        pad, clean = (np.array(v) for v in zip(*pool.map(prepare, [p for p, _, _ in items], 64)))
    digits = np.array([d for _, d, _ in items])
    small, small_y = uci('windep')
    x, y = mnist('t10k')
    # Alpha was fitted on the first 900 of these 1,797 UCI digits, so only the other 897 are a fair test of it.
    sets = {'MNIST': (x, y), 'UCI, last 897': (small[900:], small_y[900:]), 'pen, centered': (pad, digits), 'pen, cleaned': (clean, digits)}
    sets = {k: (extract(x), y) for k, (x, y) in sets.items()}
    print(' ' * 14 + ''.join(f'{k:>15s}' for k in sets))
    for name, s in archived():
        if not name.startswith('pool'):
            print(f'{name:14s}' + ''.join(f'{((f @ weights(s)).argmin(1) == y).mean():15.2%}' for f, y in sets.values()))
