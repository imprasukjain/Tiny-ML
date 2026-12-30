"""Write src/pen_samples.raw, the ten pen-and-paper samples in the demo. Run from the repository root.

The rule is fixed, so that no model is favored: the first scan of a 0 from the first test writer,
the first scan of a 1 from the second, and so on, after the photo clean-up.
"""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = ['tests', 'search/alpha']
from handwriting import prepare
from pen import scans

items = scans(fitting=False)
writers = sorted({w for _, _, w in items})
chosen = [next(p for p, d, w in items if d == digit and w == writers[digit]) for digit in range(10)]
clean = np.stack([prepare(p)[1] for p in chosen])
Path('src/pen_samples.raw').write_bytes(np.rint(clean).astype(np.uint8).tobytes())
