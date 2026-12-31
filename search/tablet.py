"""Digits written on a tablet by 44 people (UCI Pendigits), drawn from their pen strokes the way the demo draws them.

30 people are for fitting ('tra') and the other 14 only for testing ('tes').
"""
from multiprocessing import Pool
import re
import subprocess

import cv2
import numpy as np

from data import root

def strokes(which):
    """One (strokes, digit, writer) per digit. A stroke is a list of points, centred, y down, longest side 1."""
    text = subprocess.check_output(['gzip', '-dc', root / f'pendigits-orig.{which}.Z']).decode('latin-1')
    out = []
    for part in text.split('.SEGMENT DIGIT')[1:]:
        digit = int(re.search(r'"(\d)"', part)[1])
        writer = int(re.search(r'\.COMMENT\s+\d+\s+(\d+)', part)[1])
        pens = [re.findall(r'(-?\d+)\s+(-?\d+)', p.split('.PEN_UP')[0]) for p in part.split('.PEN_DOWN')[1:]]
        out.append((fit([np.array(p, float) * [1, -1] for p in pens if p]), digit, writer))
    return out

def fit(pens):
    """Centre the strokes and make the longer side 1."""
    points = np.concatenate(pens)
    low, high = points.min(0), points.max(0)
    return [(p - (low + high) / 2) / max((high - low).max(), 1e-3) for p in pens]

def paint(pens, width=33, size=420):
    """Strokes on the demo's 420-pixel pad, then scaled to a 20-pixel box and centred by weight in 28 x 28."""
    pad = np.zeros((size, size), np.uint8)
    for p in pens:
        p = np.round((p + .5) * size * 16).astype(np.int32)
        cv2.polylines(pad, [p.reshape(-1, 1, 2)], False, 255, int(round(width)), cv2.LINE_AA, 4)
        for end in (p[0], p[-1]):
            cv2.circle(pad, tuple(int(v) for v in end), int(width * 8), 255, -1, cv2.LINE_AA, 4)
    r, c = np.nonzero(pad)
    long = max(np.ptp(r), np.ptp(c)) + 1
    ink, s = pad[r, c] / pad[r, c].sum(), 8 * 20 / long
    move = np.array([[s, 0, 112 - (ink @ c + .5) * s + s / 2 - .5], [0, s, 112 - (ink @ r + .5) * s + s / 2 - .5]])
    big = cv2.warpAffine(cv2.blur(pad, (max(1, round(long / 160)),) * 2), move, (224, 224), flags=cv2.INTER_LINEAR)
    return cv2.resize(big, (28, 28), interpolation=cv2.INTER_AREA)

def plain(args):
    pens, span = args
    return paint([p * span for p in pens])

def pictures(which):
    """Every digit as written, at a random size on the pad, so that the pen looks thinner or thicker."""
    items, rng = strokes(which), np.random.default_rng(which == 'tes')
    with Pool() as pool:
        x = np.array(pool.map(plain, [(p, float(rng.uniform(.45, .92))) for p, _, _ in items], 64))
    return x, np.array([d for _, d, _ in items]), np.array([w for *_, w in items])

def varied(args):
    """The same digit by a hastier hand: turned, slanted, squeezed and slightly bent, with another pen width."""
    pens, seed = args
    rng = np.random.default_rng(seed)
    pen, span = float(np.clip(rng.normal(33, 6), 20, 50)), rng.uniform(.42, .95)
    turn, slant, wide = np.deg2rad(rng.normal(0, 9)), rng.normal(0, .13), np.exp(rng.normal(0, .13))
    m = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]) @ [[wide, slant], [0, 1 / wide]]
    k, size, start = rng.uniform(1.5, 4), rng.normal(0, .018, 2), rng.uniform(0, 6.28, 2)
    out = []
    for p in pens:
        q = p @ m.T
        out.append(q + np.c_[size[0] * np.sin(2 * k * q[:, 1] + start[0]), size[1] * np.sin(2 * k * q[:, 0] + start[1])])
    return paint([p * span for p in fit(out)], pen)

def long_tail(args):
    """A 3 whose lower bow is replaced by a long, nearly straight stroke. None where the 3 doesn't allow it."""
    pens, seed = args
    rng = np.random.default_rng(seed)
    pen, span = float(np.clip(rng.normal(33, 6), 20, 50)), rng.uniform(.42, .95)
    if len(pens) != 1 or len(pens[0]) < 10:
        return None
    p = pens[0]
    half, low = len(p) // 2, int(np.argmax(p[:, 1]))
    if low < .6 * len(p):
        return None
    bow = half + int(np.argmax(p[half:low + 1, 0]))
    length, angle, bend = rng.uniform(.45, 1.1), np.deg2rad(rng.uniform(100, 140)), rng.uniform(-.08, .06)
    t = np.linspace(0, 1, 8)[1:, None]
    tail = p[bow] + t * length * [np.cos(angle), np.sin(angle)] + np.c_[bend * np.sin(np.pi * t), 0 * t]
    turn = np.deg2rad(rng.normal(0, 10))
    m = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    return paint([fit([fit([np.vstack([p[:bow + 1], tail])])[0] @ m.T])[0] * span], pen)

def pointed(seed):
    """A 3 made of sharp turns, as people draw it in one quick move, ending in a straight tail or a small hook."""
    rng = np.random.default_rng(seed)
    pen, span = float(np.clip(rng.normal(33, 6), 20, 50)), rng.uniform(.42, .95)
    top = np.array([rng.uniform(.5, .8), rng.uniform(-.04, .05)])
    notch = np.array([rng.uniform(.22, .5), rng.uniform(.26, .42)])
    bump = np.array([rng.uniform(.65, .98), rng.uniform(.28, .5)])
    angle, length = np.deg2rad(rng.uniform(100, 142)), rng.uniform(.25, .95)
    end = bump + length * np.array([np.cos(angle), np.sin(angle)])
    p = [[rng.uniform(-.05, .3), rng.uniform(.02, .28)], top, notch, bump, (bump + end) / 2 + rng.normal(0, .025, 2), end]
    if rng.random() < .4:
        p.append(end + [-rng.uniform(.08, .3), rng.uniform(-.12, .02)])
    p = np.array(p)
    for _ in range(rng.integers(1, 4)):                  # cut the corners, once for sharp turns, more for rounder ones
        cut = rng.uniform(.12, .27)
        p = np.vstack([p[:1], np.stack([p[:-1] * (1 - cut) + p[1:] * cut, p[:-1] * cut + p[1:] * (1 - cut)], 1).reshape(-1, 2), p[-1:]])
    turn, slant = np.deg2rad(rng.normal(0, 8)), rng.normal(0, .1)
    m = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]) @ [[1, slant], [0, 1]]
    return paint([fit([p @ m.T])[0] * span], pen)
