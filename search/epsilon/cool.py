"""The search behind Model Epsilon. Run from the repository root, after search/epsilon/collect.py.

    python search/epsilon/cool.py check               # re-score the archived strings
    python search/epsilon/cool.py run --minutes 52    # search from nothing

It cools a small population of random strings together. walk.c changes a few characters at a time, picked with a
quadratic model of the loss, and scores every new string on 40,000 real digits, some 5,000 times a second. After each
step down in heat, weak strings are replaced by copies of strong ones.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import csv
import ctypes
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'search/gamma'))
from find import CENTERED, CHARS, RAMP, Task, bend, choices, softmax, text

SHARE = {'documents': .36, 'pen': .325, 'mnist': .055, 'raw': .065, 'tilted': .015, 'footed': .03, 'threes': .025,
         'tablet': .065, 'varied': .015, 'tails': .015, 'pointed': .03}
HOT, COLD, STEPS, SHARP = .002, .00004, 44, 9.

class Digits(Task):
    """All fitting digits, scaled as for Gamma and Delta."""
    def __init__(self):
        z = np.load(ROOT / 'data/epsilon.npz')
        x = np.concatenate([z[f'{n}_epsilon'] for n in SHARE])
        self.y = np.concatenate([z[f'{n}_y'] for n in SHARE]).astype(int)
        self.w = np.concatenate([np.full(len(z[f'{n}_y']), s / len(z[f'{n}_y'])) for n, s in SHARE.items()])
        self.w /= self.w.sum()
        x = x / (np.linalg.norm(x / x.std(0), axis=1, keepdims=True) + 1e-9)
        self.x = (x / np.sqrt((x ** 2).sum() / len(x))).astype(np.float32)
        self.len = x.shape[1]

class Sample:
    """Digits drawn by weight and sorted by class, laid out for walk.c."""
    def __init__(self, task, rng, n):
        rows = task.draw(rng, n)
        rows = rows[np.argsort(task.y[rows], kind='stable')]
        self.x, self.y = task.x[rows], task.y[rows]
        self.columns = np.ascontiguousarray(self.x.T)
        self.first = np.searchsorted(self.y, np.arange(11)).astype(np.int32)

class Walker:
    def __init__(self, library):
        floats, ints, doubles = (np.ctypeslib.ndpointer(t, flags='C_CONTIGUOUS') for t in (np.float32, np.int32, np.float64))
        whole, real = ctypes.c_int, ctypes.c_double
        self.walk = ctypes.CDLL(str(library)).walk
        self.walk.restype = real
        self.walk.argtypes = [whole, whole, whole, floats, ints, floats, floats, floats, floats, ints, ints,
                              real, whole, whole, real, real, ctypes.c_uint64, doubles]

    def __call__(self, sample, choice, heat, seconds, rng):
        """Change `choice` in place for a while at one heat. Returns its loss on the sample."""
        begin, turn, n, rows = time.time(), 0, len(sample.y), np.arange(len(sample.y))
        while time.time() - begin < seconds:
            p = softmax(-SHARP * (sample.x @ CENTERED[choice]))      # the model pictures 1 - p(true digit)
            true = p[rows, sample.y].copy()
            if turn % 8 == 0:                                        # the curvature changes slowly
                some = rng.permutation(n)[:10000]
                curve = bend(sample.x[some], p[some], true[some] / len(some)) * np.float32(SHARP ** 2)
            p[rows, sample.y] -= 1
            slope = np.ascontiguousarray(-SHARP * (sample.x.T @ (p * true[:, None])) / n, np.float32)
            loss = self.walk(len(choice), len(CHARS), n, sample.columns, sample.first, CENTERED, curve, slope,
                             CENTERED[choice].copy(), choice, choice.copy(), RAMP, 2000, 8, heat, heat,
                             int(rng.integers(1, 2**31)), np.array([0, 0, 9.]))
            turn += 1
        return loss

def worker(minutes, size, seed, library):
    task, walk, rng = Digits(), Walker(library), np.random.default_rng(seed)
    heats = HOT * (COLD / HOT) ** (np.arange(STEPS) / (STEPS - 1))
    share = np.where(heats > .0008, .5, np.where(heats > .00012, 1.4, 1.))       # most time where strings settle
    share *= 60 * minutes / size / share.sum()
    herd = [rng.integers(0, len(CHARS), task.len).astype(np.int32) for _ in range(size)]
    for i, heat in enumerate(heats):
        sample = Sample(task, rng, 40000 if i < STEPS - 6 else 100000)
        losses = np.array([walk(sample, c, heat, share[i], rng) for c in herd])
        print(f'{seed}: heat {heat:.6f}, losses {losses.min():.4f} to {losses.max():.4f}', flush=True)
        if i < STEPS - 1:
            w = np.exp(-(1 / heats[i + 1] - 1 / heat) * (losses - losses.min()))
            edges = np.floor(np.cumsum(w / w.sum()) * size + rng.random()).astype(int)
            pick = np.repeat(np.arange(size), np.diff(np.r_[0, edges]))[:size]
            herd = [herd[k].copy() for k in np.r_[pick, np.full(size - len(pick), w.argmax())]]
    return [(task.loss(c)[0], text(c)) for c in herd]

def check():
    task = Digits()
    with open(HERE / 'strings.csv') as f:
        rows = [(r['name'], bytes.fromhex(r['string_hex']).decode()) for r in csv.DictReader(f)]
    scores = sorted((*task.loss(choices(s)), name, s) for name, s in rows)
    for loss, right, name, s in scores[:6]:
        print(f'{loss:.4f} loss  {right:.2%} right  {name:10s} {s}')
    model = (ROOT / 'models/epsilon.py').read_text().split('"')[1]
    place = [s for *_, s in scores].index(model)
    print(f'Model Epsilon is number {place + 1} of {len(scores)}, {scores[place][0] - scores[0][0]:.4f} behind the first.')

def run(minutes, size, seed):
    library, cores = Path(tempfile.mkdtemp()) / 'walk.so', os.cpu_count() or 1
    subprocess.run(['gcc', '-O3', '-march=native', '-ffast-math', '-shared', '-fPIC', str(HERE / 'walk.c'), '-o', str(library), '-lm'], check=True)
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    with ProcessPoolExecutor(cores) as pool:
        jobs = [pool.submit(worker, minutes, size, 1000 * seed + k, library) for k in range(cores)]
        print('best:', *min(s for j in jobs for s in j.result()))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['check', 'run'])
    p.add_argument('--minutes', type=float, default=52)
    p.add_argument('--strings', type=int, default=6, help='how many strings each core cools together')
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    check() if a.command == 'check' else run(a.minutes, a.strings, a.seed)
