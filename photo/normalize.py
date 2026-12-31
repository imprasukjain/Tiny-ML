"""Straighten a digit, bring it to a similar height and width, centre it by weight and shift it to an average of zero.

Input is one 28 x 28 picture or a batch, bright ink on black. Model Epsilon expects this step after the photo
clean-up. src/digit.js does the same in the browser.
"""
import numpy as np

HEIGHT, WIDTH, PART = 5.8, 4.6, .75     # wanted spread of the ink in pixels, and how far the width goes towards its own

def normalize(x):
    x = np.asarray(x, float)
    if x.ndim == 2:
        return normalize(x[None])[0]
    x = x - x.min((1, 2), keepdims=True)                                        # a grey background isn't ink
    n = np.arange(28)
    total, rows, cols = x.sum((1, 2)), x.sum(2), x.sum(1)
    safe = np.where(total > 0, total, 1)
    y0, x0 = rows @ n / safe, cols @ n / safe                                   # centre of the ink
    dy, dx = n - y0[:, None], n - x0[:, None]
    tall, wide = (rows * dy ** 2).sum(1) / safe, (cols * dx ** 2).sum(1) / safe
    lean = np.einsum('nr,nrc,nc->n', dy, x, dx) / safe / np.maximum(tall, 1e-6)  # sideways drift per row
    wide = np.sqrt(np.maximum(wide - lean ** 2 * tall, .05)) / WIDTH             # spreads once it is upright
    tall = np.sqrt(tall) / HEIGHT
    fx = np.clip(wide ** PART * tall ** (1 - PART), .35, 2.2)
    fy = np.clip(tall, .5, 1.8)

    r, c = np.meshgrid(n - 13.5, n - 13.5, indexing='ij')
    v = fy[:, None, None] * r + y0[:, None, None]
    u = fx[:, None, None] * c + (lean * fy)[:, None, None] * r + x0[:, None, None]
    b, a = np.floor(v).astype(int), np.floor(u).astype(int)
    dv, du = v - b, u - a
    pad = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    at = lambda b, a: pad[np.arange(len(x))[:, None, None], np.clip(b + 1, 0, 29), np.clip(a + 1, 0, 29)]
    out = (1 - dv) * ((1 - du) * at(b, a) + du * at(b, a + 1)) + dv * ((1 - du) * at(b + 1, a) + du * at(b + 1, a + 1))
    return (out - out.mean((1, 2), keepdims=True)) * (total > 0)[:, None, None]
