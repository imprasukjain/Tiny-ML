"""Rebuild the exact fitting data behind Model Alpha: 57 measurements for every digit.

Run from the repository root:  python search/alpha/features.py
Needs photo/requirements.txt and a few minutes. Writes data/alpha.npz.
"""
from multiprocessing import Pool
from pathlib import Path
import subprocess
import sys
import zipfile

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1] / 'photo')]
from cleaner import find_digits
from data import extract, mnist, root
from pen import scans

def tidy(picture):
    found = find_digits(picture, single=True)
    return found[0].pixels if found else np.zeros((28, 28))

def redraw(x):          # an MNIST digit as dark ink on a larger white sheet
    return tidy(255 - cv2.resize(x, (224, 224), interpolation=cv2.INTER_CUBIC))

def tilt(job):
    x, angle = job
    turn = cv2.getRotationMatrix2D((13.5, 13.5), angle, 1)
    return cv2.warpAffine(x, turn, (28, 28), flags=cv2.INTER_LINEAR).astype(float)

def scan(path):
    return tidy(cv2.imread(str(path), 0))

def vary(job):          # a scan, turned, slanted and stretched a little
    path, seed = job
    r = np.random.default_rng(seed)
    a = cv2.imread(str(path), 0)
    h, w = a.shape
    paper = int(np.median(np.r_[a[0], a[-1], a[:, 0], a[:, -1]]))
    a = cv2.copyMakeBorder(a, h // 3, h // 3, w // 3, w // 3, cv2.BORDER_CONSTANT, value=paper)
    h, w = a.shape
    turn, slant, wide = np.deg2rad(r.uniform(-13, 13)), r.uniform(-.18, .18), r.uniform(.82, 1.18)
    m = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]) @ np.array([[wide, slant], [0, 1 / wide]])
    c = np.array([w / 2, h / 2])
    return tidy(cv2.warpAffine(a, np.c_[m, c - m @ c], (w, h), flags=cv2.INTER_LINEAR, borderValue=paper))

def uci8(part):         # the 8 x 8 version of the UCI digits: ink counted in 4 x 4 blocks
    with zipfile.ZipFile(root / 'optdigits.zip') as f:
        raw = subprocess.check_output(['gzip', '-dc'], input=f.read(f'optdigits-orig.{part}.Z'))
    lines = raw.splitlines()[21:]
    bits = np.frombuffer(b''.join(a for a in lines if len(a) == 32), np.uint8).reshape(-1, 32, 32) - 48
    return bits.reshape(-1, 8, 4, 8, 4).sum((2, 4)), np.array([int(a) for a in lines[32::33]])

def main():
    x, y = mnist('train')
    r = np.random.default_rng(0)
    pick = r.permutation(60000)[:20000]
    tilted = [(x[i], float(r.uniform(-20, 20))) for i in pick]
    pen = scans(fitting=True)
    small, small_y = uci8('windep')
    small = [cv2.resize((a * 255 / 16).astype(np.uint8), (224, 224), interpolation=cv2.INTER_CUBIC) for a in small[:900]]
    out = {'spread': extract(x).std(0)}
    with Pool() as pool:
        for name, make, items, labels, share in [
                ('mnist', None, x[:20000], y[:20000], .235),
                ('redrawn', redraw, list(x[:15000]), y[:15000], .235),
                ('tilted', tilt, tilted, y[pick], .12),
                ('pen', scan, [p for p, _, _ in pen], [d for _, d, _ in pen], .1925),
                ('varied', vary, [(p, i + 100000 * k) for k in range(2) for i, (p, _, _) in enumerate(pen)],
                 [d for _, d, _ in pen] * 2, .1575),
                ('uci', tidy, small, small_y[:900], .06)]:
            images = np.array(pool.map(make, items, 64)) if make else items
            out[name + '_x'], out[name + '_y'] = extract(images), np.array(labels)
            out[name + '_share'] = share
            print(f'{name:8s} {len(labels):6d} digits, {share:.1%} of the score', flush=True)
    np.savez(root / 'alpha.npz', **out)

if __name__ == '__main__':
    main()
