"""Checks for the photo reader. Run from the repository root:  python photo/test_photo.py"""
import cv2
import numpy as np

from read_photo import MODELS, ROOT, Reader, load
from straighten import straighten
from cleaner import find_digits

READERS = {name: Reader(name) for name in MODELS}

def paper(n, size=260, ink=25, sheet=235):
    """A digit drawn from plain shapes, so no font is needed."""
    a, t, c = np.full((size, size), sheet, np.uint8), size // 16, size // 2
    if n == 0:
        cv2.ellipse(a, (c, c), (size // 7, size // 4), 10, 0, 360, ink, t, cv2.LINE_AA)
    elif n == 1:
        cv2.line(a, (c + size // 20, c - size // 4), (c - size // 20, c + size // 4), ink, t, cv2.LINE_AA)
    elif n == 3:
        cv2.ellipse(a, (c, c - size // 8), (size // 7, size // 8), 0, -150, 90, ink, t, cv2.LINE_AA)
        cv2.ellipse(a, (c, c + size // 8), (size // 7, size // 8), 0, -90, 150, ink, t, cv2.LINE_AA)
    elif n == 7:
        corners = [(c - size // 6, c - size // 4), (c + size // 6, c - size // 4), (c - size // 24, c + size // 4)]
        cv2.polylines(a, [np.array(corners)], False, ink, t, cv2.LINE_AA)
    return a

def read(picture, model='delta'):
    return [READERS[model](d.pixels)[0] for d in find_digits(picture)]

def test_batch_formula_matches_the_program():
    r = np.random.default_rng(0)
    for reader in READERS.values():
        for _ in range(100):
            x = r.uniform(0, 255, (28, 28))
            assert reader.digit(x) == reader.scores(x).argmin()

def test_sample_note():
    for model, wrong in (('gamma', 0), ('delta', 0), ('epsilon', 0), ('alpha', 1), ('original', 1)):
        found = read(load(ROOT / 'photo/note.png'), model)
        assert len(found) == 8 and sum(a != b for a, b in zip(found, [2, 9, 1, 2, 2, 0, 2, 6])) <= wrong, (model, found)

def test_straighten():
    upright = find_digits(paper(1))[0].pixels
    for lean in (-.3, .3):
        a = cv2.warpAffine(paper(1), np.float32([[1, lean, -130 * lean], [0, 1, 0]]), (260, 260), borderValue=235)
        slanted = find_digits(a)[0].pixels
        assert np.abs(straighten(slanted) - straighten(upright)).mean() < .5 * np.abs(slanted - upright).mean()
    assert (straighten(np.zeros((28, 28))) == 0).all()

def test_light_and_colour():
    for n in (0, 1, 3, 7):
        a = paper(n)
        shadow = (a * np.linspace(1, .25, a.shape[1])).astype(np.uint8)
        for b in (a, 255 - a, (a * .1).astype(np.uint8), shadow, cv2.cvtColor(a, cv2.COLOR_GRAY2RGB)):
            assert read(b) == [n], n

def test_ruled_paper():
    a = paper(3)
    for y in range(10, 260, 32):
        a[y:y + 2] = np.minimum(a[y:y + 2], 90)
    assert read(a) == [3]

def test_reading_order():
    a = np.vstack([np.hstack([paper(7), paper(0)]), np.hstack([paper(3), paper(1)])])
    assert read(a) == [7, 0, 3, 1]

def test_blank_paper():
    noise = np.random.default_rng(0).normal(235, 2, (200, 300)).astype(np.uint8)
    for a in (np.full((200, 300), 235, np.uint8), np.zeros((200, 300), np.uint8), noise):
        assert find_digits(a) == []

if __name__ == '__main__':
    for name, test in list(globals().items()):
        if name.startswith('test_'):
            test()
            print('ok', name[5:].replace('_', ' '))
