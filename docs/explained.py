"""The 154-byte classifier written out step by step.

Run from the repository root:

    python docs/explained.py             # check this version, and docs/architecture.md, against the real programs
    python docs/explained.py --ceiling   # what the 57 measurements can do with unrestricted weights (minutes)
"""
from pathlib import Path
import gzip
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FEATURES = 57

def curvature(x):
    """28 x 28 picture -> 3 x 2 x 28 x 28 second differences."""
    down, across = np.gradient(x)                    # brightness change from row to row, and from column to column
    out = np.empty((3, 2, 28, 28))
    out[0] = across - down                           # d() also differentiates along its own stack of two, hence this pair
    out[1] = np.gradient(down, axis=0), np.gradient(across, axis=0)
    out[2] = np.gradient(down, axis=1), np.gradient(across, axis=1)
    return out

def address(n):
    """Which Fourier term feature n is: (i, j) mix the six channels, v counts down the page, h across it."""
    return n % 3, n // 3 % 2, n // 6 % 3, n // 18

def feature(z, n):
    """One Fourier term of the 3 x 2 x 28 x 28 block, written as the sum it is."""
    i, j, v, h = address(n)
    a, b, row, col = np.ogrid[:3, :2, :28, :28]
    twice = np.where((col == 0) | (col == 27), 1, 2) # a real inverse transform implies the mirrored half
    wave = np.cos(2 * np.pi * (a * i / 3 + b * j / 2 + row * v / 28 + col * h / 54))
    return (z * twice * wave).sum() / (3 * 2 * 28 * 54)

def weights(seed):
    """57 characters -> 10 x 57 signed 64-bit weights, by letting the powers overflow."""
    out = np.empty((10, FEATURES), np.int64)
    for digit in range(10):
        for k, c in enumerate(seed):
            p = c ** (11 + digit) % 2 ** 64
            out[digit, k] = p - 2 ** 64 if p >= 2 ** 63 else p
    return out

def classify(x, w):
    z = x * curvature(x)
    scores = w @ np.array([feature(z, n) for n in range(FEATURES)])
    return scores.argmin(), scores                   # the lowest score wins

def check():
    images = np.frombuffer(gzip.open(ROOT / 'data/t10k-images-idx3-ubyte.gz').read(), np.uint8, offset=16)
    images = images.reshape(-1, 28, 28)[:200].astype(float)
    for name in ('alpha', 'beta', 'gamma'):
        source = (ROOT / f'models/{name}.py').read_bytes()
        seed, program = source.split(b'"')[1], compile(source, name, 'exec')
        w = weights(seed)
        for x in images:
            scope = {'X': x}
            exec(program, scope)
            digit, scores = classify(x, w)
            z = x * np.array(np.gradient(np.array(np.gradient(x))))
            np.testing.assert_allclose(scores, w @ np.fft.irfftn(z).T[:, :3].flat[:57], rtol=1e-9)
            assert digit == scope['p'] == classify(x * .3, w)[0]
        print(f'{name}: the long version agrees with the program on {len(images)} pictures, at full and 30% brightness')

    parts = [b'from numpy import*\n', b'd=gradient\n', b'p=argmin([*b"', seed, b'"]**c_[11:21]@',
             b'fft.irfftn(X*d(d(X)))', b'.T[:,:3].flat[:57])']
    assert b''.join(parts) == source
    print('bytes:', ' + '.join(str(len(p)) for p in parts), '=', len(source))

    usable = [c for c in range(32, 127) if chr(c) not in '"\\']
    print(f'{len(usable)} usable characters, {FEATURES * np.log2(len(usable)):.1f} bits in {FEATURES} of them')
    for c in usable:
        off = np.flatnonzero(weights([c] * FEATURES)[:, 0] == 0)
        if len(off):
            print(f'  {chr(c)!r} gives a weight of zero to digits {off.min()}-{off.max()}')

    x = np.pad(images[0][4:24, 4:24], 4)             # black border, so nothing is lost at the edges
    z, (down, across) = x * curvature(x), np.gradient(x)
    np.testing.assert_allclose([z[1, 0].sum(), z[2, 1].sum(), z[1, 1].sum()],
                               [-(down ** 2).sum(), -(across ** 2).sum(), -(down * across).sum()])
    for name, axis in (('sideways', 1), ('up or down', 0)):
        moved = np.roll(x, 2, axis)
        zm = moved * curvature(moved)
        print(f'measurements that ignore a shift {name}:',
              [n for n in range(FEATURES) if np.isclose(feature(z, n), feature(zm, n), rtol=1e-9)])
    sys.path.insert(0, str(ROOT / 'search'))
    from data import extract
    f = extract(images)
    print('independent measurements:', np.linalg.matrix_rank(f / f.std(0), tol=1e-6))

def ceiling():
    """Multinomial logistic regression on the 57 measurements, with nothing to encode."""
    from scipy.optimize import minimize
    sys.path.insert(0, str(ROOT / 'search'))
    from data import extract, mnist
    (x, y), (xt, yt) = mnist('train'), mnist('t10k')
    f, g = extract(x), extract(xt)
    spread = f.std(0)
    f, g = (7 * a / spread / np.linalg.norm(a / spread, axis=1, keepdims=True) for a in (f, g))
    target = np.eye(10)[y]
    def cost(w):
        w = w.reshape(FEATURES, 10)
        s = f @ w
        p = np.exp(s - s.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        loss = -np.log(p[np.arange(len(y)), y] + 1e-300).mean() + 1e-7 * (w ** 2).sum()
        return loss, (f.T @ (p - target) / len(y) + 2e-7 * w).ravel()
    w = minimize(cost, np.zeros(FEATURES * 10), jac=True, method='L-BFGS-B', options={'maxiter': 600}).x
    print(f'free weights: {((g @ w.reshape(FEATURES, 10)).argmax(1) == yt).mean():.2%} on the MNIST test set')

if __name__ == '__main__':
    ceiling() if '--ceiling' in sys.argv else check()
