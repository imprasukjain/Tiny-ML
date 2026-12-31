"""Read handwritten digits from a photo with one of the byte-sized classifiers.

    python photo/read_photo.py photo/note.png
    python photo/read_photo.py my_photos/ --model gamma --save marked/
"""
from pathlib import Path
import argparse
import math
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cleaner import find_digits
from normalize import normalize
from straighten import straighten

ROOT = Path(__file__).resolve().parents[1]
# Each model's file, the last step it expects before reading a digit, and two numbers that turn a score gap into
# "how often were answers like this right". Those were fitted on 21,316 digits, half of them pen on paper from
# 19 people. They mean nothing for pictures that aren't digits.
MODELS = {'original': ('search/original.py', None, 3.38115, -.20217),
          'beta': ('models/beta.py', None, 3.88636, -.16948),
          'alpha': ('models/alpha.py', None, 4.21053, -.33756),
          'gamma': ('models/gamma.py', straighten, 3.97338, -.1294),
          'delta': ('models/delta.py', straighten, 3.74714, .04895),
          'epsilon': ('models/epsilon.py', normalize, 4.33668, -.05171)}
PICTURES = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}

class Reader:
    def __init__(self, name='epsilon'):
        path, self.ready, self.slope, self.offset = MODELS[name]
        source = (ROOT / path).read_bytes()
        self.code = compile(source, path, 'exec')
        seed = np.frombuffer(source.split(b'"')[1], np.uint8).astype(np.int64)
        self.weights = seed ** np.arange(11, 21)[:, None]        # wraps around, as in the program itself

    def digit(self, x):
        """The program's own answer, from its unmodified bytes."""
        scope = {'X': np.asarray(x, float)}
        exec(self.code, scope)
        return int(scope['p'])

    def scores(self, x):
        waves = np.fft.irfftn(x * np.array(np.gradient(np.array(np.gradient(x))))).T
        size = self.weights.shape[1]
        return self.weights @ (waves[:, :3].flat[:57] if size == 57 else waves[:size // 24, :4].flat)

    def gap(self, x):
        s = self.scores(x)
        first, second = np.sort(s)[:2]
        return (second - first) / max(s.std(), 1e-9)

    def __call__(self, pixels):
        """The digit and how sure to be of it, for one 28 x 28 picture, bright ink on black."""
        x = self.ready(pixels) if self.ready else np.asarray(pixels, float)
        return self.digit(x), min(.98, 1 / (1 + math.exp(-self.slope * self.gap(x) - self.offset)))

def load(path):
    with Image.open(path) as im:
        return np.array(ImageOps.exif_transpose(im).convert('RGB'))

def mark(rgb, found, answers):
    out, t = rgb.copy(), max(2, round(max(rgb.shape[:2]) / 400))
    for item, (digit, sure) in zip(found, answers):
        x1, y1, x2, y2 = (round(float(v)) for v in item.box)
        cv2.rectangle(out, (x1, y1), (x2, y2), (96, 66, 214), t)
        cv2.putText(out, f'{digit} {sure:.0%}', (x1, max(12 * t // 2, y1 - 2 * t)), cv2.FONT_HERSHEY_SIMPLEX,
                    t / 3, (96, 66, 214), max(1, t // 2), cv2.LINE_AA)
    return out

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('pictures', nargs='+', type=Path, help='photos, or folders of photos')
    p.add_argument('--model', choices=MODELS, default='epsilon')
    p.add_argument('--save', type=Path, metavar='DIR', help='write marked-up copies here')
    a = p.parse_args()
    paths = [f for q in a.pictures for f in
             (sorted(f for f in q.rglob('*') if f.suffix.lower() in PICTURES) if q.is_dir() else [q])]
    read, failed = Reader(a.model), not paths
    for n, path in enumerate(paths):
        try:
            rgb = load(path)
        except (OSError, ValueError) as e:
            print(f'{path}: could not open ({e})', file=sys.stderr)
            failed = True
            continue
        found = find_digits(rgb)
        answers = [read(d.pixels) for d in found]
        print(f'{path}: ' + (' '.join(str(d) for d, _ in answers) + f'  (least sure {min(s for _, s in answers):.0%})'
                             if answers else 'no digits found'))
        if a.save:
            a.save.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mark(rgb, found, answers)).save(a.save / f'{n:03d}_{path.stem}.jpg', quality=92)
    return int(failed)

if __name__ == '__main__':
    sys.exit(main())
