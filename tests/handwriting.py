"""Every model on pen-and-paper digits from 19 people, the test set of this repository. No search used them.

Run from the repository root:  python tests/handwriting.py
Needs photo/requirements.txt. Downloads about 17,000 scans on the first run. Writes results/handwriting.csv.
"""
from multiprocessing import Pool
import csv
import sys

import cv2
import numpy as np

sys.path[:0] = ['search', 'search/alpha', 'search/gamma', 'photo']
from cleaner import find_digits
from data import center, mnist
from digits import measure
from normalize import normalize
from pen import scans
from read_photo import MODELS, Reader
from straighten import straighten

def prepare(path):
    a = cv2.imread(str(path), 0)
    ink = 255 - a
    pad = center(ink) if (ink > 25).any() else np.zeros((28, 28))    # as the demo's drawing pad does
    found = find_digits(a, single=True)
    return pad, found[0].pixels if found else np.zeros((28, 28))

if __name__ == '__main__':
    items = scans(fitting=False)
    paths, y, who = zip(*items)
    y, who = np.array(y), np.array([w[:7].replace('_', ' ') for w in who])
    with Pool() as pool:
        pad, clean = (np.array(v) for v in zip(*pool.map(prepare, paths, 64)))
    rows = []
    upright = np.array([straighten(x) for x in clean])
    images, labels = mnist('t10k')
    sets = [('scaled and centered', pad, y), ('cleaned up', clean, y), ('cleaned up and straightened', upright, y),
            ('cleaned up and normalized', normalize(clean), y),
            ('MNIST test', images, labels), ('MNIST test, straightened', np.array([straighten(x) for x in images]), labels),
            ('MNIST test, normalized', normalize(images), labels)]
    for how, x, y in sets:
        f = measure(x)
        for name in MODELS:
            reader = Reader(name)
            p = (f[name if name in ('delta', 'epsilon') else 'gamma'] @ reader.weights.T).argmin(1)
            for i in range(0, len(x), 97):                           # the real program agrees with the batch
                assert reader.digit(x[i]) == p[i]
            groups = [('all', '', y >= 0)]
            groups += [('digit', d, y == d) for d in range(10)]
            if len(y) == len(who):
                groups += [('writer', w, who == w) for w in sorted(set(who))]
            for group, value, m in groups:
                rows.append(dict(preparation=how, model=name, group=group, value=value,
                                 correct=int((p[m] == y[m]).sum()), total=int(m.sum()),
                                 accuracy=round(100 * (p[m] == y[m]).mean(), 2)))
            print(f'{how:28s} {name:9s} {(p == y).mean():.2%} of {len(y)}', flush=True)
    with open('results/handwriting.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
