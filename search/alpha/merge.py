"""The search behind Model Alpha. Run from the repository root.

    python search/alpha/features.py                        # once
    python search/alpha/merge.py check                    # re-score the archived strings
    python search/alpha/merge.py run --minutes 45         # search again
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import csv
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from data import root

STRINGS = HERE / 'strings.csv'
DIGITS = np.arange(10)
RAMP, SCALE = 300, 4000                  # as in anneal.c

def weights(s):
    return (np.frombuffer(s.encode(), np.uint8).astype(np.int64)[:, None] ** np.arange(11, 21)) / 2.**63

class Task:
    """Every fitting digit, each scaled to a comparable size (a positive scale never changes the answer)."""
    def __init__(self):
        z = np.load(root / 'alpha.npz')
        names = [k[:-2] for k in z.files if k.endswith('_x')]
        x = np.vstack([z[n + '_x'] for n in names])
        self.y = np.concatenate([z[n + '_y'] for n in names])
        self.w = np.concatenate([np.full(len(z[n + '_y']), z[n + '_share'] / len(z[n + '_y'])) for n in names])
        x = x / (np.linalg.norm(x / z['spread'], axis=1, keepdims=True) + 1e-9)
        self.x = x / np.sqrt((x ** 2).sum() / len(x))
        self.w /= self.w.sum()

    def margins(self, s):
        q = self.x @ weights(s) * SCALE / 2
        rows = np.arange(len(q))
        true = q[rows, self.y].copy()
        q[rows, self.y] = np.inf
        return q.min(1) - true

    def loss(self, s):
        m = self.margins(s)
        return float(self.w @ np.clip(.5 - m / (2 * RAMP), 0, 1)), float(self.w @ (m <= 0))

    def write(self, path, good, rng, size=12000):
        """A smaller set: the hard digits, plus one easy digit in eight counted eight times."""
        hard = np.mean([self.margins(s) for s in good], 0) < 1.2 * RAMP
        keep = hard | (rng.random(len(hard)) < 1 / 8)
        w = self.w * np.where(hard, 1, 8)
        keep &= rng.random(len(hard)) < size / keep.sum()
        rows = [np.flatnonzero(keep & (self.y == d)) for d in DIGITS]
        first = np.cumsum([0] + [len(r) for r in rows])
        rows = np.concatenate(rows)
        with open(path, 'wb') as f:
            np.array([len(rows), *first], '<i4').tofile(f)
            self.x[rows].astype('<f4').T.copy().tofile(f)
            w[rows].astype('<f4').tofile(f)

def archived():
    with open(STRINGS) as f:
        return [(r['name'], bytes.fromhex(r['string_hex']).decode()) for r in csv.DictReader(f)]

def alike(a, b):
    return sum(x == y for x, y in zip(a, b))

def distinct(pool, size=24):
    """Best first, dropping near copies so that merges have something to combine."""
    out = []
    for s in sorted(pool, key=lambda s: pool[s][0]):
        if all(alike(s, t) < 50 for t in out):
            out.append(s)
    return out[:size]

def check():
    task = Task()
    scores = {name: (s, *task.loss(s)) for name, s in archived()}
    for name, (s, loss, wrong) in sorted(scores.items(), key=lambda t: t[1][1]):
        print(f'{loss:.4f} loss  {wrong:.2%} wrong  {name:16s} {s}')
    best = min(scores.values(), key=lambda t: t[1])[0]
    alpha = (HERE.parents[1] / 'models/alpha.py').read_text().split('"')[1]
    assert best == alpha, 'Model Alpha is not the best archived string'
    print('Model Alpha has the lowest loss.')

def run(minutes, seed):
    task, rng, work = Task(), np.random.default_rng(seed), Path(tempfile.mkdtemp())
    exe, data, cores = work / 'anneal', work / 'data.bin', os.cpu_count() or 1
    subprocess.run(['gcc', '-O3', '-march=native', str(HERE / 'anneal.c'), '-o', str(exe), '-lm'], check=True)
    parents = [s for name, s in archived() if name != 'alpha' and not name.startswith('pool')]    # not the answer
    pool = {s: task.loss(s) for s in parents}
    start, turn = time.time(), 0

    def job(k, seconds, hot, begin, merge):
        cmd = [exe, data, seconds, seed * 100000 + turn * cores + k, hot, .0002, begin]
        if merge:
            path = work / f'pool{k}.txt'
            path.write_text('\n'.join(merge) + '\n')
            cmd.append(path)
        return subprocess.run(list(map(str, cmd)), capture_output=True, text=True, check=True).stdout[:57]

    while time.time() - start < 60 * minutes:
        good = distinct(pool)
        if turn % 4 == 0:
            task.write(data, good[:4], rng)
        jobs = []
        for k in range(cores):
            if turn * cores + k < 2 * len(parents):      # first, a descent from every parent, twice
                jobs.append((k, 60, rng.choice([.001, .002]), parents[(turn * cores + k) % len(parents)], None))
            elif rng.random() < .25:                     # then some fresh descents from good strings
                jobs.append((k, 60, rng.choice([.0012, .002]), good[rng.integers(min(8, len(good)))], None))
            else:                                        # and mostly merges
                some = [good[i] for i in rng.permutation(len(good))[:rng.integers(3, 9)]]
                if rng.random() < .6:                    # usually starting from the leader
                    some.insert(0, good[0])
                jobs.append((k, 30, rng.choice([.001, .002, .004]), some[0], some))
        with ThreadPoolExecutor(cores) as workers:
            for s in workers.map(lambda j: job(*j), jobs):
                pool[s] = task.loss(s)
        turn += 1
        good = distinct(pool)
        print(f'{time.time() - start:6.0f} s  {pool[good[0]][0]:.4f} loss  {pool[good[0]][1]:.2%} wrong  {good[0]}  '
              f'then ' + ' '.join(f'{pool[s][0]:.4f}' for s in good[1:5]), flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['check', 'run'])
    p.add_argument('--minutes', type=float, default=45)
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    check() if a.command == 'check' else run(a.minutes, a.seed)
