"""Straighten a slanted digit: slide each row sideways until the ink leans neither way, then centre it by weight.

Input and output are 28 x 28, bright ink on black. Models Gamma and Delta expect this step after the photo clean-up. Epsilon expects normalize.py instead.
"""
import cv2
import numpy as np

def straighten(x):
    x = np.asarray(x, np.float32)
    total = x.sum()
    if total <= 0:
        return x.astype(float)
    n = np.arange(28)
    rows, cols = x.sum(1), x.sum(0)
    y0, x0 = rows @ n / total, cols @ n / total                          # centre of the ink
    lean = ((n - y0) @ x @ (n - x0)) / max(rows @ (n - y0) ** 2, 1e-6)   # sideways drift per row
    move = np.float32([[1, lean, x0 - 13.5 - 13.5 * lean], [0, 1, y0 - 13.5]])
    return cv2.warpAffine(x, move, (28, 28), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP).astype(float)
