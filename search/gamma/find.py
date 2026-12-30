"""The search behind Models Gamma, Delta and Epsilon. Run from the repository root.

    python search/gamma/digits.py                             # once
    python search/gamma/find.py check                           # re-score the archived strings
    python search/gamma/find.py run --model gamma --minutes 20  # search from nothing

Model Epsilon uses the same search on other data. Build that first with search/epsilon/collect.py.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import csv
import ctypes
import os
import subprocess
import tempfile
import time

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SHARE = {'documents': .55, 'pen': .30, 'mnist': .15}
SHARE_EPSILON = {'documents': .43, 'pen': .26, 'mnist': .145, 'tilted': .045, 'footed': .065, 'threes': .055}
CHARS = np.array([c for c in range(32, 127) if chr(c) not in '"\\'])
TABLE = ((CHARS.astype(np.int64)[:, None] ** np.arange(11, 21)) / 2.**63).astype(np.float32)
CENTERED = TABLE - TABLE.mean(1, keepdims=True)      # the same amount added to all ten scores changes nothing
RAMP = .15

def text(choice):
    return ''.join(chr(CHARS[c]) for c in choice)

def choices(string):
    return np.searchsorted(CHARS, [ord(c) for c in string]).astype(np.int32)

def ramp(scores, y):
    """1 for a digit that is clearly wrong, 0 for one that is clearly right, straight in between."""
    rows = np.arange(len(y))
    q = scores.copy()
    true = q[rows, y].copy()
    q[rows, y] = np.inf
    margin = q.min(1) - true
    return np.clip(.5 - margin / (2 * RAMP), 0, 1), margin > 0

class Task:
    """All fitting digits. Each is scaled to a similar length, which never changes its answer."""
    def __init__(self, model):
        z = np.load(ROOT / f"data/{'epsilon' if model == 'epsilon' else 'gamma'}.npz")
        share = SHARE_EPSILON if model == 'epsilon' else SHARE
        x = np.concatenate([z[f'{n}_{model}'] for n in share])
        self.y = np.concatenate([z[f'{n}_y'] for n in share])
        self.w = np.concatenate([np.full(len(z[f'{n}_y']), s / len(z[f'{n}_y'])) for n, s in share.items()])
        self.w /= self.w.sum()
        x = x / (np.linalg.norm(x / x.std(0), axis=1, keepdims=True) + 1e-9)
        self.x = (x / np.sqrt((x ** 2).sum() / len(x))).astype(np.float32)
        self.len = x.shape[1]

    def loss(self, choice):
        cost, right = ramp(self.x @ TABLE[choice], self.y)
        return float(self.w @ cost), float(self.w @ right)

    def draw(self, rng, n):
        return np.sort(rng.choice(len(self.y), n, p=self.w))

def softmax(q):
    q = q - q.max(1, keepdims=True)
    np.exp(q, out=q)
    return q / q.sum(1, keepdims=True)

def bend(x, p, w):
    """Second derivatives of the softmax loss, as one 10 len x 10 len matrix."""
    n = x.shape[1]
    out = np.zeros((n, 10, n, 10), np.float32)
    for i in range(10):
        for j in range(i + 1):
            c = (p[:, i] * ((i == j) - p[:, j]) * w).astype(np.float32)
            out[:, i, :, j] = (x * c[:, None]).T @ x
            out[:, j, :, i] = out[:, i, :, j]
    return out.reshape(10 * n, 10 * n)

class Annealer:
    def __init__(self, library):
        floats, ints = (np.ctypeslib.ndpointer(t, flags='C_CONTIGUOUS') for t in (np.float32, np.int32))
        self.quad = ctypes.CDLL(str(library)).quad
        self.quad.restype = None
        self.quad.argtypes = [ctypes.c_int, ctypes.c_int, floats, floats, floats, floats, ints, ints,
                              ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_uint64]

    def __call__(self, choice, slope, curve, origin, loose, sweeps, hot, cold, rng):
        out = np.array(choice, np.int32)
        self.quad(len(out), len(CHARS), TABLE, curve, np.ascontiguousarray(slope, np.float32),
                  np.ascontiguousarray(origin, np.float32), out, np.ascontiguousarray(loose, np.int32),
                  len(loose), sweeps, hot, cold, int(rng.integers(1, 2**31)))
        return out

def starts(task, anneal, rng, count):
    """Fit unrestricted weights, then find strings that come close to them where it matters."""
    rows = task.draw(rng, 25000)
    x, y = task.x[rows], task.y[rows]
    target = np.eye(10, dtype=np.float32)[y]
    def cost(v):
        w = v.reshape(-1, 10).astype(np.float32)
        p = softmax(-x @ w)
        return (float(-np.log(p[np.arange(len(y)), y] + 1e-30).mean() + 3e-5 * (w ** 2).sum()),
                (x.T @ (target - p) / len(y) + 6e-5 * w).ravel().astype(float))
    free = minimize(cost, np.zeros(10 * task.len), jac=True, method='L-BFGS-B', options={'maxiter': 150}).x
    free = free.reshape(-1, 10).astype(np.float32)
    free -= free.mean(1, keepdims=True)
    half = slice(0, 12000)
    curve = bend(x[half], softmax(-.6 * x[half] @ free), np.full(12000, 1 / 12000))
    out = []
    for _ in range(count):
        b = float(np.exp(rng.uniform(np.log(5), np.log(14))))
        out.append(anneal(rng.integers(0, len(CHARS), task.len), np.zeros(10 * task.len), curve * b * b, free / b,
                          np.arange(task.len), int(rng.choice([3000, 12000])), 2., .002, rng))
    return sorted(out, key=lambda c: ramp(x @ TABLE[c], y)[0].mean())

def polish(task, anneal, choice, seconds, rng, hot):
    """Model the loss around the current string, rewrite a random group of characters, keep it if the real loss agrees."""
    now, best, lowest, part, turn, begin = choice.copy(), choice.copy(), 9., -1, 0, time.time()
    while (u := (time.time() - begin) / seconds) < 1:
        if int(8 * u) != part:                       # fresh digits eight times per run
            part, turn = int(8 * u), 0
            rows = task.draw(rng, 20000)
            x, y = task.x[rows], task.y[rows]
            scores = x @ TABLE[now]
            loss = ramp(scores, y)[0].mean()
        if turn % 6 == 0:                            # the curvature changes slowly, so it is reused
            sharp, trim = float(np.exp(rng.uniform(np.log(3), np.log(14)))), rng.choice([0., .5, 1.])
            some = rng.permutation(len(y))[:8000]
            sx, sy = x[some], y[some]
            p = softmax(-sharp * scores[some])
            w = p[np.arange(8000), sy] ** trim       # digits that look hopeless can count less
            curve = bend(sx, p, w / w.sum()) * sharp ** 2
        p = softmax(-sharp * scores[some])
        w = p[np.arange(8000), sy] ** trim
        p[np.arange(8000), sy] -= 1
        slope = -sharp * (sx.T @ (p * (w / w.sum())[:, None].astype(np.float32)))
        heat = hot * (1 - u) ** 1.5 + 1e-7
        for _ in range(50):
            size = int(rng.integers(3, task.len + 1) if rng.random() < .35 else rng.integers(2, 14))
            warm = float(np.exp(rng.uniform(np.log(.002), np.log(.05))))
            new = anneal(now, slope.ravel(), curve * float(np.exp(rng.uniform(0, np.log(6)))), CENTERED[now],
                         rng.permutation(task.len)[:size], int(rng.integers(4, 50)) * max(1, 12 // size), warm, warm / 10, rng)
            moved = np.flatnonzero(new != now)
            if not len(moved):
                continue
            after = scores + x[:, moved] @ (TABLE[new[moved]] - TABLE[now[moved]])
            cost = ramp(after, y)[0].mean()
            if cost < loss or rng.random() < np.exp((loss - cost) / heat):
                now, scores, loss = new, after, cost
                break
        turn += 1
        if turn % 25 == 0 or u > .97:
            full = task.loss(now)[0]
            if full < lowest:
                lowest, best = full, now.copy()
    return best if lowest <= task.loss(now)[0] else now

def archived(model):
    with open(HERE.parent / ('epsilon' if model == 'epsilon' else 'gamma') / 'strings.csv') as f:
        return [(r['name'], bytes.fromhex(r['string_hex']).decode()) for r in csv.DictReader(f) if r['name'].startswith(model)]

def check():
    for model in ('gamma', 'delta', 'epsilon'):
        data = ROOT / f"data/{'epsilon' if model == 'epsilon' else 'gamma'}.npz"
        if not data.exists():
            print(f'Model {model.title()} skipped, {data.name} has not been built')
            continue
        task = Task(model)
        scores = sorted((*task.loss(choices(s)), name, s) for name, s in archived(model))
        for loss, right, name, s in scores[:4]:
            print(f'{loss:.4f} loss  {right:.2%} right  {name:13s} {s}')
        shipped = (ROOT / f'models/{model}.py').read_text().split('"')[1]
        assert scores[0][3] == shipped, f'Model {model} is not the best archived string'
        print(f'Model {model.title()} has the lowest loss of {len(scores)} strings.')

def worker(model, minutes, seed, library, shared):
    task, anneal, rng, begin = Task(model), Annealer(library), np.random.default_rng(seed), time.time()
    fresh, turn = starts(task, anneal, rng, 20), 0
    while time.time() - begin < 60 * minutes - 60:
        pool = []
        for line in sorted(shared.read_text().splitlines()):
            s = line[9:]
            if all(sum(a == b for a, b in zip(s, t)) < .9 * task.len for t in pool):
                pool.append(s)
        if len(pool) < 3 or rng.random() < .55:
            begun, hot = fresh[turn % len(fresh)], .0025
            turn += 1
        else:                                        # reheat one of the best so far
            begun, hot = choices(pool[int(min(len(pool) - 1, rng.exponential(1.5)))]), rng.choice([.0008, .0015, .003])
        found = polish(task, anneal, begun, 60, rng, hot)
        loss, right = task.loss(found)
        with open(shared, 'a') as f:
            f.write(f'{loss:.6f} {text(found)}\n')
        print(f'{time.time() - begin:6.0f} s  {loss:.4f} loss  {right:.2%} right  {text(found)}', flush=True)

def run(model, minutes, seed):
    work, cores = Path(tempfile.mkdtemp()), os.cpu_count() or 1
    library, shared = work / 'quad.so', work / 'found.txt'
    subprocess.run(['gcc', '-O3', '-march=native', '-ffast-math', '-shared', '-fPIC', str(HERE / 'quad.c'), '-o', str(library), '-lm'], check=True)
    shared.touch()
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    with ProcessPoolExecutor(cores) as pool:
        for job in [pool.submit(worker, model, minutes, 1000 * seed + k, library, shared) for k in range(cores)]:
            job.result()
    print('best:', min(shared.read_text().splitlines()))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['check', 'run'])
    p.add_argument('--model', choices=['gamma', 'delta', 'epsilon'], default='gamma')
    p.add_argument('--minutes', type=float, default=20)
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    check() if a.command == 'check' else run(a.model, a.minutes, a.seed)
