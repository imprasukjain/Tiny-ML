"""Rebuild the fitting data behind Model Epsilon, and the checks for footed 1s, tilted 3s and tablet digits.

Run from the repository root:  python search/epsilon/collect.py
Needs photo/requirements.txt, scikit-learn, about 400 MB of downloads and ten minutes. Writes data/epsilon.npz.
"""
from multiprocessing import Pool
from pathlib import Path
import sys
import zlib

import cv2
import numpy as np
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ('search/gamma', 'search/alpha', 'search', 'photo', 'tests')]
from cleaner import find_digits
from data import mnist, root
from digits import measure
from documents import enlarge, listing, read, sample
from handwriting import prepare
from normalize import normalize
from pen import scans
from straighten import straighten
from tablet import long_tail, pictures, pointed, strokes, varied

def plain(picture):
    """The photo clean-up without the straightening."""
    found = find_digits(picture, single=True)
    return found[0].pixels.astype(np.uint8) if found else np.zeros((28, 28), np.uint8)

def document(png):
    return plain(enlarge(png))

def scan(path):
    return prepare(path)[1].astype(np.uint8)

def redraw(x):          # an MNIST digit as dark ink on a larger white sheet
    return plain(255 - cv2.resize(x, (224, 224), interpolation=cv2.INTER_CUBIC))

def has_foot(a):
    """Is there a bar at the bottom, in one piece, that sticks out on both sides of a narrow stem?"""
    ink = a > 90
    rows = np.flatnonzero(ink.any(1))
    if len(rows) < 10:
        return False
    top, bottom = rows[0], rows[-1]
    h = bottom - top + 1
    stem = [m for m in (np.flatnonzero(ink[r]) for r in range(top + int(.4 * h), top + int(.72 * h))) if len(m)]
    if len(stem) < 3 or np.median([np.ptp(m) + 1 for m in stem]) > .27 * h:
        return False
    slope, start = np.polyfit(np.arange(len(stem)), [m.mean() for m in stem], 1)
    base = start + slope * (len(stem) + .15 * h)     # where the stem meets the bar
    low = ink[max(top, bottom - max(2, round(.16 * h))):bottom + 1]
    def runs(row):
        edge = np.flatnonzero(np.diff(np.r_[0, row.astype(int), 0]))
        return zip(edge[::2], edge[1::2])
    for row in low:                                  # a level bar
        if any(b - a >= .34 * h and base - a >= .13 * h and b - 1 - base >= .13 * h for a, b in runs(row)):
            return True
    for a, b in runs(low.any(0)):                    # a sloping one
        if b - a >= .4 * h and base - a >= .15 * h and b - 1 - base >= .15 * h:
            y, x = np.array([np.flatnonzero(low[:, c]).mean() for c in range(a, b)]), np.arange(b - a)
            line = np.polyfit(x, y, 1)
            if np.abs(y - np.polyval(line, x)).max() <= .07 * h and abs(line[0]) < .35:
                return True
    return False

def raw_foot(png):      # a quick look at the small original first, since only one 1 in fifty has a foot
    a = cv2.imdecode(np.frombuffer(png, np.uint8), 0)
    if not has_foot(255 - a):
        return None
    x = document(png)
    return x if has_foot(x) else None

def in_box(a, limit):
    rows, cols = np.flatnonzero(a.max(1) > limit), np.flatnonzero(a.max(0) > limit)
    out = np.zeros((28, 28), np.uint8)
    if not len(rows):
        return out
    a = a[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    s = 20 / max(a.shape)
    a = cv2.resize(a, (max(1, round(a.shape[1] * s)), max(1, round(a.shape[0] * s))), interpolation=cv2.INTER_AREA)
    h, w = a.shape
    out[(28 - h) // 2:(28 - h) // 2 + h, (28 - w) // 2:(28 - w) // 2 + w] = a
    return out

def turn(x, degrees):
    out = []
    for a, d in zip(x, degrees):
        big = cv2.resize(a.astype(np.float32), (84, 84), interpolation=cv2.INTER_CUBIC).clip(0, 255)
        out.append(in_box(cv2.warpAffine(big, cv2.getRotationMatrix2D((41.5, 41.5), float(d), 1), (84, 84)), 40))
    return np.array(out)

def add_foot(x, rng):
    """Draw a foot under 1s that end in a single point. Lengths, slope and pen width vary."""
    out = []
    for a in x:
        ink = a > 90
        rows = np.flatnonzero(ink.any(1))
        if len(rows) < 12 or has_foot(a):
            continue
        bottom, h = rows[-1], rows[-1] - rows[0] + 1
        end = np.flatnonzero(ink[bottom - 1:bottom + 1].any(0))
        if np.ptp(end) > 5:                          # an upstroke that comes down to the line
            continue
        big = np.pad(cv2.resize(a.astype(np.float32), (224, 224), interpolation=cv2.INTER_CUBIC).clip(0, 255), 60)
        width = int(np.clip(rng.normal(18, 3), 12, 26))
        left, right = rng.uniform(.18, .5, 2) * h * 8
        slope, x0, y0 = rng.uniform(-.28, .12), 60 + 8 * (end.mean() + .5), 60 + 8 * (bottom + .4) - rng.uniform(0, 6)
        line = np.array([[x0 - left, y0 - slope * left], [x0, y0], [x0 + right, y0 + slope * right]])
        line[:, 1] += rng.normal(0, 3, 3)
        cv2.polylines(big, [line.round().astype(int).reshape(-1, 1, 2)], False, 255, width, cv2.LINE_AA)
        out.append(in_box(big, 60))
    return np.array(out)

def upright(x):
    return np.array([straighten(a) for a in x])

def numbers(x):         # what Epsilon sees
    return measure(normalize(x))['epsilon'].astype(np.float32)

def slanted(x):         # what Gamma and Delta see
    return measure(upright(x))['epsilon'].astype(np.float32)

def checker(x, y, extra):
    """How likely each label is, from a small neural network that did not see that digit."""
    small = lambda q: np.stack([cv2.resize(a, (16, 16), interpolation=cv2.INTER_AREA).ravel() for a in q.astype(np.float32)]) / 255
    x, extra, half, p, q = small(x), small(extra), np.arange(len(x)) % 2, np.zeros((len(x), 10)), 0
    for k in (0, 1):
        net = MLPClassifier((160,), early_stopping=True, max_iter=14, batch_size=256, random_state=k).fit(x[half != k], y[half != k])
        p[half == k] = net.predict_proba(x[half == k])
        q = q + net.predict_proba(extra) / 2
    return p, q

def main():
    rng, names = np.random.default_rng(5), listing()
    picked = sample(names=names)
    used = {name for name, _, digit in picked if digit == 3}
    others = [blob for name, blob in names[3] if name not in used]
    others = [others[i] for i in rng.permutation(len(others))[:24000]]
    x_train, y_train = mnist('train')
    ten = scans(fitting=True)
    with Pool() as pool:
        both = lambda f, items: np.array(pool.map(f, items, 64))
        docs, docs_y = both(document, read([b for _, b, _ in picked])), np.array([d for *_, d in picked])
        pen, pen_y = both(scan, [p for p, _, _ in ten]), np.array([d for _, d, _ in ten])
        images, images_y = both(redraw, list(x_train[:25000])), y_train[:25000]
        threes = both(document, read(others))
        feet = pool.map(raw_foot, read([b for _, b in names[1]]), 256)
        print('pictures ready', flush=True)

        seen = docs.max((1, 2)) > 0
        docs, docs_y = docs[seen], docs_y[seen]
        seen = images.max((1, 2)) > 0
        images, images_y = images[seen], images_y[seen]
        threes = threes[threes.max((1, 2)) > 0]
        known = np.concatenate([docs, images, pen])
        straight = np.concatenate(pool.map(upright, np.array_split(np.concatenate([known, threes]), 64)))
        p, q = checker(straight[:len(known)], np.r_[docs_y, images_y, pen_y], straight[len(known):])
        p = p[:len(docs)]
        wrong = (p[np.arange(len(docs)), docs_y] < .02) & (p.max(1) > .9)
        print(f'dropped {wrong.sum()} documents that look mislabelled')
        docs, docs_y, threes = docs[~wrong], docs_y[~wrong], threes[q[:, 3] > .5]

        # Three in ten of the footed 1s found in documents are kept out, to check the result.
        out = [zlib.crc32(name.encode()) % 10 < 3 for name, _ in names[1]]
        found = np.array([f for f, o in zip(feet, out) if f is not None and not o])
        held = np.array([f for f, o in zip(feet, out) if f is not None and o])
        keep = lambda x: x[[has_foot(a) for a in x]]
        ones = np.concatenate([images[images_y == 1], pen[pen_y == 1], pen[pen_y == 1], docs[docs_y == 1][:2500]])
        footed = np.concatenate([found, keep(pen[pen_y == 1]), keep(images[images_y == 1]), add_foot(ones, rng)])

        delta = np.frombuffer((ROOT / 'models/delta.py').read_bytes().split(b'"')[1], np.uint8).astype(np.int64)
        delta = (delta[:, None] ** np.arange(11, 21)).astype(float)
        read_as = (np.concatenate(pool.map(slanted, np.array_split(threes, 16)))[:, :96] @ delta).argmin(1)
        some = np.concatenate([threes[rng.permutation(len(threes))[:5000]], images[images_y == 3], pen[pen_y == 3]])
        threes = np.concatenate([threes[read_as != 3], turn(some, rng.uniform(-24, 24, len(some)))])

        i, j = rng.permutation(len(docs))[:10000], rng.permutation(len(images))[:10000]
        some = np.concatenate([docs[i], images[j], pen])
        tilted, tilted_y = turn(some, rng.uniform(-18, 18, len(some))), np.r_[docs_y[i], images_y[j], pen_y]

        tablet, tablet_y, _ = pictures('tra')
        tests14, tests14_y, _ = pictures('tes')
        pens = [(p, d) for p, d, _ in strokes('tra')]
        vary = both(varied, [(pens[i % len(pens)][0], 10**5 + i) for i in range(2 * len(pens))])
        tails = [(p, 10**6 + 7 * i + j) for i, (p, d) in enumerate(pens) if d == 3 for j in range(3)]
        tails = np.array([a for a in pool.map(long_tail, tails, 64) if a is not None])
        sharp = both(pointed, range(2 * 10**6, 2 * 10**6 + 4000))

        test, test_y = mnist('t10k')
        people = scans(fitting=False)
        paper, paper_y = both(scan, [p for p, _, _ in people]), np.array([d for _, d, _ in people])
        tests = np.concatenate([paper[paper_y == 3], test[test_y == 3]])
        parts = {'documents': (docs, docs_y), 'pen': (pen, pen_y), 'mnist': (images, images_y), 'tilted': (tilted, tilted_y),
                 'footed': (footed, 1), 'threes': (threes, 3), 'raw': (x_train[25000:50000], y_train[25000:50000]),
                 'tablet': (tablet, tablet_y), 'varied': (vary, np.tile(tablet_y, 2)), 'tails': (tails, 3),
                 'pointed': (sharp[:3000], 3),
                 'check tablet, 14 other people': (tests14, tests14_y),
                 'check pointed 3s': (sharp[3000:], 3),
                 'check real 1s with a foot': (np.concatenate([held, keep(paper[paper_y == 1]), keep(test[test_y == 1])]), 1),
                 'check MNIST test 1s with a foot added': (add_foot(test[test_y == 1], rng), 1),
                 'check 3s tilted by 20 degrees': (np.concatenate([turn(tests, np.full(len(tests), d)) for d in (20, -20)]), 3)}
        data = {}
        for name, (x, y) in parts.items():
            batches = np.array_split(x, 1 + len(x) // 500)
            data[name + '_epsilon'] = np.concatenate(pool.map(numbers, batches))
            if name.startswith('check'):
                data[name + '_delta'] = np.concatenate(pool.map(slanted, batches))
            data[name + '_y'] = np.full(len(x), y) if np.isscalar(y) else y
            print(f'{name:40s} {len(x):6d}', flush=True)
    np.savez(root / 'epsilon.npz', **data)

if __name__ == '__main__':
    main()
