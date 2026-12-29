"""Turn a photo or drawing of digits into what the 154-byte classifiers expect.

MNIST digits are bright strokes on black, 20 pixels on the long side, centred by
weight in a 28x28 frame. This finds the ink in an ordinary picture, whatever its
lighting or colour, and rebuilds that layout for every digit it finds.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

MAX_SIDE = 640
WORK = 80              # long side of a digit while its stroke is measured
WINDOW = 13            # strokes up to this wide, out of 32 across the picture, are told from shadow
STROKE = (8.0, 14.0)   # stroke width kept as it is, at WORK scale; outside this it is thickened or thinned


@dataclass
class Digit:
    box: tuple[float, float, float, float]   # x1, y1, x2, y2 in the original picture
    pixels: np.ndarray                       # 28x28 float, 0-255, bright on black


def _ink(grey: np.ndarray) -> tuple[np.ndarray, float]:
    """How strongly each pixel is inked, 0-1, with shadows removed; and the paper brightness."""
    grey = cv2.GaussianBlur(grey, (0, 0), 1) if min(grey.shape) > 60 else grey
    h, w = grey.shape
    s = 32 / max(h, w)
    size = max(4, round(w * s)), max(4, round(h * s))
    small = cv2.resize(grey, size, interpolation=cv2.INTER_AREA)
    r = WINDOW // 2
    near = np.lib.stride_tricks.sliding_window_view(_frame(small, r, np.median), (WINDOW, WINDOW))
    lean = small - np.median(near.reshape(*small.shape, -1), axis=2)
    if (lean.astype(float) ** 3).sum() > 0:  # strokes are the rare values: here they are the bright ones
        grey, small = 255 - grey, 255 - small
    window = np.ones((WINDOW, WINDOW), np.uint8)
    paper = cv2.erode(cv2.dilate(_frame(small, 2 * r, None), window), window)[2 * r:-2 * r, 2 * r:-2 * r]
    paper = np.maximum(4, cv2.blur(paper, (3, 3), borderType=cv2.BORDER_REPLICATE))
    ink = np.clip(1 - grey / cv2.resize(paper, (w, h), interpolation=cv2.INTER_LINEAR), 0, 1)
    return ink, float(np.median(paper))


def _frame(small: np.ndarray, k: int, rule) -> np.ndarray:
    """Add a margin of plain paper, ignoring strokes that touch the edge of the picture."""
    r = WINDOW // 2
    slide = lambda v: np.lib.stride_tricks.sliding_window_view(np.pad(v, r, mode="edge"), WINDOW)
    plain = (lambda v: rule(slide(v), axis=1)) if rule else (lambda v: slide(slide(v).max(1)).min(1))
    out = np.pad(small, k, mode="edge").astype(np.float32)
    out[:k, k:-k], out[-k:, k:-k] = plain(small[0]), plain(small[-1])
    out[k:-k, :k], out[k:-k, -k:] = plain(small[:, 0])[:, None], plain(small[:, -1])[:, None]
    for ys, y in ((slice(None, k), k), (slice(-k, None), -k - 1)):
        for xs, x in ((slice(None, k), k), (slice(-k, None), -k - 1)):
            out[ys, xs] = (out[y, xs][0] + out[ys, x][0]) / 2
    return out


def _without_lines(mask: np.ndarray) -> np.ndarray:
    """Drop ruled lines that run from edge to edge, keeping strokes that cross them."""
    h, w = mask.shape
    if min(h, w) < 60 or mask.any(0).mean() < 0.85:
        return mask                          # nothing reaches from edge to edge
    best = None
    for slope in np.arange(-6, 7) / 100:     # paper is rarely perfectly straight
        drop = np.rint(slope * (np.arange(w) - w / 2)).astype(int)
        rows = np.clip(np.arange(h)[:, None] + drop, 0, h - 1)
        cover = mask[rows, np.arange(w)].mean(1)
        peak = (cover ** 4).sum()
        if best is None or peak > best[0] + 1e-9 or (abs(peak - best[0]) <= 1e-9 and abs(slope) < abs(best[3])):
            best = peak, cover, drop, slope
    _, cover, drop, _ = best
    line = cover >= 0.85
    if not line.any() or line.mean() > 0.4:
        return mask
    out, y = mask.copy(), 0
    while y < h:
        if not line[y]:
            y += 1
            continue
        end = y
        while end < h and line[end]:
            end += 1
        a, b = max(0, y - 2), min(h, end + 2)
        cols = np.arange(w)
        above = mask[np.clip(a - 1 + drop, 0, h - 1), cols] & (a > 0)
        below = mask[np.clip(b + drop, 0, h - 1), cols] & (b < h)
        near = lambda v: v | np.roll(v, 1) | np.roll(v, -1) | np.roll(v, 2) | np.roll(v, -2)
        keep = near(above) & near(below)
        for k in range(a, b):
            out[np.clip(k + drop, 0, h - 1), cols] &= keep
        y = end
    return out


def _otsu(v: np.ndarray) -> float:
    top = float(v.max())
    if top < 1e-6:
        return 0.0
    hist = np.bincount(np.minimum(255, (v * 255 / top)).astype(int).ravel(), minlength=256).astype(float)
    below = np.cumsum(hist)
    mass = np.cumsum(hist * np.arange(256))
    above = below[-1] - below
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = np.where((below > 0) & (above > 0), below * above * (mass / below - (mass[-1] - mass) / above) ** 2, 0)
    return (float(np.argmax(spread)) + 1) * top / 255


def _groups(mask: np.ndarray, single: bool) -> list[tuple[list[int], np.ndarray]]:
    """A box and a mask for each digit. Pieces stacked above each other belong together."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    parts = [(i, *stats[i, :5]) for i in range(1, n)]
    if not parts:
        return []
    biggest = max(p[5] for p in parts)
    tallest = max(max(p[3], p[4]) for p in parts if p[5] >= 0.3 * biggest)
    parts = [p for p in parts if p[5] >= 0.03 * biggest and max(p[3], p[4]) >= 0.12 * tallest]
    groups: list[list] = []                  # [x1, y1, x2, y2, area, ids]
    for i, x, y, w, h, a in sorted(parts, key=lambda p: -p[5]):
        for g in groups:
            over = min(g[2], x + w) - max(g[0], x)
            gap = max(g[1], y) - min(g[3], y + h)
            if over > 0.5 * min(w, g[2] - g[0]) and gap < 0.25 * tallest:
                g[:] = [min(g[0], x), min(g[1], y), max(g[2], x + w), max(g[3], y + h), g[4] + a, g[5] + [i]]
                break
        else:
            groups.append([x, y, x + w, y + h, a, [i]])
    size = lambda g: max(g[2] - g[0], g[3] - g[1])
    limit = max(map(size, groups))
    groups = [max(groups, key=lambda g: g[4])] if single else [g for g in groups if size(g) >= 0.4 * limit]
    rows: list[list] = []                    # reading order: top to bottom, then left to right
    for g in sorted(groups, key=lambda g: g[1] + g[3]):
        mid = (g[1] + g[3]) / 2
        if rows and mid < max(r[3] for r in rows[-1]):
            rows[-1].append(g)
        else:
            rows.append([g])
    return [(g[:4], np.isin(labels, g[5])) for r in rows for g in sorted(r, key=lambda g: g[0])]


def _layout(ink: np.ndarray) -> np.ndarray:
    """Scale to 20 pixels, even out the stroke, centre by weight."""
    h, w = ink.shape
    s = WORK / max(h, w)
    size = max(1, round(w * s)), max(1, round(h * s))
    g = cv2.resize(ink, size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    g = cv2.copyMakeBorder(g, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=0)
    m = g > 0.5
    edge = sum(int((np.diff(m.astype(np.int8), axis=k) != 0).sum()) for k in (0, 1))
    stroke = 2 * m.sum() / max(1, edge)
    r = int(round((STROKE[0] - stroke) / 2 if stroke < STROKE[0] else (STROKE[1] - stroke) / 2 if stroke > STROKE[1] else 0))
    r = max(-4, min(4, r))
    if r:
        yy, xx = np.mgrid[-abs(r):abs(r) + 1, -abs(r):abs(r) + 1]
        disc = (yy ** 2 + xx ** 2 <= r * r + 0.5).astype(np.uint8)
        g = cv2.dilate(g, disc) if r > 0 else cv2.erode(g, disc)
    ys, xs = np.where(g > 0.1)
    if not len(ys):
        return np.zeros((28, 28))
    g = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = g.shape
    s = 20 / max(h, w)
    g = cv2.resize(g, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    h, w = g.shape
    total = g.sum()
    cy, cx = (g.sum(1) @ np.arange(h)) / total, (g.sum(0) @ np.arange(w)) / total
    y, x = (int(min(28 - n, max(0, round(13.5 - c)))) for n, c in ((h, cy), (w, cx)))
    out = np.zeros((28, 28))
    out[y:y + h, x:x + w] = g
    return out * 255 / g.max()


def find_digits(picture: np.ndarray, single: bool = False) -> list[Digit]:
    """Every digit in an RGB or grey uint8 picture, in reading order; only the main one if single."""
    grey = picture.astype(np.float32)
    if grey.ndim == 3:
        grey = grey[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)
    shrink = min(1.0, MAX_SIDE / max(grey.shape))
    if shrink < 1:
        grey = cv2.resize(grey, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    ink, paper = _ink(grey)
    t = _otsu(ink)
    if t < 0.03 or t * paper < 3:            # nothing stands out from the paper
        return []
    mask = _without_lines(_without_lines(ink > t).T).T
    line = (ink > t) & ~mask
    if not mask.any():
        return []
    full = float(np.median(ink[mask]))
    soft = np.clip((ink - 0.4 * t) / max(1e-6, full - 0.4 * t), 0, 1)
    found = []
    for (x1, y1, x2, y2), own in _groups(mask, single):
        near = (cv2.dilate(own.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~(line & ~own)
        a, b, c, d = max(0, y1 - 2), y2 + 2, max(0, x1 - 2), x2 + 2
        found.append(Digit((x1 / shrink, y1 / shrink, x2 / shrink, y2 / shrink), _layout((soft * near)[a:b, c:d])))
    return found
