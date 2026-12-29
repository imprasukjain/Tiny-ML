"""Pen-and-paper digits from 19 people whose writing no search in this repository used.

Run from the repository root:  python tests/handwriting.py
Needs photo/requirements.txt. Downloads about 17,000 scans on the first run. Writes results/handwriting.csv.
"""
from multiprocessing import Pool
import csv
import sys

import cv2
import numpy as np

sys.path[:0] = ['search', 'search/alpha', 'photo']
from cleaner import find_digits
from data import center, extract
from pen import scans
from read_photo import MODELS, Reader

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
    for how, x in (('scaled and centered', pad), ('cleaned up', clean)):
        f = extract(x)
        for name in MODELS:
            reader = Reader(name)
            p = (f @ reader.weights.T).argmin(1)
            for i in range(0, len(x), 97):                           # the real program agrees with the batch
                assert reader(x[i])[0] == p[i]
            groups = [('all', '', y >= 0)]
            groups += [('digit', d, y == d) for d in range(10)]
            groups += [('writer', w, who == w) for w in sorted(set(who))]
            for group, value, m in groups:
                rows.append(dict(preparation=how, model=name, group=group, value=value,
                                 correct=int((p[m] == y[m]).sum()), total=int(m.sum()),
                                 accuracy=round(100 * (p[m] == y[m]).mean(), 2)))
            print(f'{how:20s} {name:9s} {(p == y).mean():.2%} of {len(y)}', flush=True)
    with open('results/handwriting.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
