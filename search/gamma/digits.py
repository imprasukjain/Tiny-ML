"""Rebuild the fitting data behind Models Gamma and Delta.

Run from the repository root:  python search/gamma/digits.py
Needs photo/requirements.txt, about 400 MB of downloads and ten minutes. Writes data/gamma.npz.
"""
from multiprocessing import Pool
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ('search/gamma', 'search/alpha', 'search', 'photo')]
from cleaner import find_digits
from data import mnist, root
from documents import documents, enlarge
from find import SHARE
from pen import scans
from straighten import straighten

def measure(x):
    """The 57, 96 and 120 numbers behind Models Gamma, Delta and Epsilon, for a batch of 28 x 28 pictures."""
    short, long = [], []
    for i in range(0, len(x), 160):
        a = np.asarray(x[i:i + 160], float)
        d = np.stack(np.gradient(a, axis=(1, 2)), 1)
        dd = np.stack(np.gradient(d, axis=(1, 2, 3)), 1)
        f = np.fft.irfftn(a[:, None, None] * dd, axes=(1, 2, 3, 4)).transpose(0, 4, 3, 2, 1)
        short.append(f[:, :4, :3].reshape(len(a), -1)[:, :57])
        long.append(f[:, :5, :4].reshape(len(a), -1))
    long = np.concatenate(long)
    return {'gamma': np.concatenate(short), 'delta': long[:, :96], 'epsilon': long}

def tidy(picture):
    found = find_digits(picture, single=True)
    return straighten(found[0].pixels) if found else np.zeros((28, 28))

def document(png):
    return tidy(enlarge(png))

def scan(path):
    return tidy(cv2.imread(str(path), 0))

def redraw(x):          # an MNIST digit as dark ink on a larger white sheet
    return tidy(255 - cv2.resize(x, (224, 224), interpolation=cv2.INTER_CUBIC))

def main():
    papers, pen = documents(), scans(fitting=True)
    x, y = mnist('train')
    out = {}
    with Pool() as pool:
        for name, make, items, labels in (
                ('documents', document, [p for p, _ in papers], [d for _, d in papers]),
                ('pen', scan, [p for p, _, _ in pen], [d for _, d, _ in pen]),
                ('mnist', redraw, list(x[:25000]), y[:25000])):
            pictures, labels = np.array(pool.map(make, items, 64)), np.array(labels)
            keep = pictures.max((1, 2)) > 0
            numbers = measure(pictures[keep])
            for model in ('gamma', 'delta'):
                out[f'{name}_{model}'] = numbers[model].astype(np.float32)
            out[f'{name}_y'] = labels[keep]
            print(f'{name:10s} {keep.sum():6d} digits, {SHARE[name]:.0%} of the score', flush=True)
    np.savez(root / 'gamma.npz', **out)

if __name__ == '__main__':
    main()
