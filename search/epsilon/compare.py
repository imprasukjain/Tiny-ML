"""Models Gamma, Delta and Epsilon on 1s with a foot, tilted 3s and digits drawn on a tablet. None of these pictures was used for fitting.

Run from the repository root, after search/epsilon/collect.py:  python search/epsilon/compare.py
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SHORT = [24 * h + 6 * v + k for h in range(4) for v in range(3) for k in range(6)][:57]    # Gamma's among Epsilon's
data = np.load(ROOT / 'data/epsilon.npz')
print(' ' * 48 + ''.join(f'{m:>10s}' for m in ('Gamma', 'Delta', 'Epsilon')))
for name in [k[:-2] for k in data.files if k.startswith('check') and k.endswith('_y')]:
    y = data[name + '_y']
    line = f'{name[6:]:40s}{len(y):8d}'
    for model, columns in (('gamma', SHORT), ('delta', slice(96)), ('epsilon', slice(120))):
        key = np.frombuffer((ROOT / f'models/{model}.py').read_bytes().split(b'"')[1], np.uint8).astype(np.int64)
        x = data[name + ('_epsilon' if model == 'epsilon' else '_delta')]
        line += f'{((x[:, columns] @ (key[:, None] ** np.arange(11, 21)).astype(float)).argmin(1) == y).mean():10.2%}'
    print(line)
