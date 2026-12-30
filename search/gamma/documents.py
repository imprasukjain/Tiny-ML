"""80,000 handwritten digits cut from documents: the UNCATEGORIZED set of github.com/kensanata/numbers (CC0)."""
from pathlib import Path
import random
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'alpha'))
from pen import COMMIT, HOME, fetch

def git(*args, **kw):
    return subprocess.run(['git', '-C', str(HOME), *args], check=True, **kw)

def listing():
    """(file name, git object) of every document digit, sorted, for each of the ten digits.

    The first run downloads about 400 MB.
    """
    fetch()
    done = HOME / '.git' / 'documents'
    if not done.exists():
        if not (HOME / 'UNCATEGORIZED').exists():
            git('fetch', '-q', '--refetch', '--no-filter', '--depth', '1', 'https://github.com/kensanata/numbers', COMMIT)
        done.touch()
    names = [[] for _ in range(10)]
    for line in git('ls-tree', '-r', f'{COMMIT}:UNCATEGORIZED', capture_output=True, text=True).stdout.splitlines():
        blob, name = line.split()[2:4]
        names[int(name[0])].append((name, blob))
    return [sorted(n) for n in names]

def read(blobs):
    """PNG bytes straight from git: checking out 800,000 small files would take 3 GB."""
    raw = git('cat-file', '--batch', input='\n'.join(blobs).encode(), capture_output=True).stdout
    out, at = [], 0
    for _ in blobs:
        end = raw.index(b'\n', at)
        size = int(raw[at:end].split()[2])
        out.append(raw[end + 1:end + 1 + size])
        at = end + 2 + size
    return out

def sample(count=80000, names=None):
    """(file name, git object, digit) for a fixed random sample."""
    names, pick = names or listing(), random.Random(7)
    chosen = [(name, blob, digit) for digit in range(10) for name, blob in pick.sample(names[digit], 10000)]
    pick.shuffle(chosen)
    return chosen[:count]

def documents(count=80000):
    """(PNG bytes, digit) for the fixed sample."""
    chosen = sample(count)
    return list(zip(read([blob for _, blob, _ in chosen]), [digit for *_, digit in chosen]))

def enlarge(png):
    """The crops are about 41 pixels wide and touch their edges, so give them room on a white sheet."""
    a = cv2.imdecode(np.frombuffer(png, np.uint8), 0)
    h, w = a.shape
    k = 140 / max(h, w)
    a = cv2.resize(a, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(cv2.copyMakeBorder(a, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=255), (0, 0), 1.2)
