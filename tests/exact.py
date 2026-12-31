"""Run each literal Python program on every saved test image and compare it with the batched benchmark.

Run tests/benchmark.py --verify first. A source without saved input is skipped.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, 'photo')
from normalize import normalize
from straighten import straighten

ready = {'Model Gamma': straighten, 'Model Delta': straighten, 'Model Epsilon': normalize}
models = {}
for name, path, size in [('Original', 'search/original.py', 154), ('Model Beta', 'models/beta.py', 154),
                         ('Model Alpha', 'models/alpha.py', 154), ('Model Gamma', 'models/gamma.py', 154),
                         ('Model Delta', 'models/delta.py', 189), ('Model Epsilon', 'models/epsilon.py', 213)]:
    code = Path(path).read_bytes()
    assert len(code) == size
    models[name] = compile(code, path, 'exec')

for dataset in ['MNIST', 'USPS', 'UCI', 'Pen on paper', 'Tablet']:
    saved = Path(f'.cache/stress-{dataset}.raw')
    if not saved.exists():
        print(dataset, 'skipped, no saved input')
        continue
    images = np.fromfile(saved, np.uint8).reshape(-1, 28, 28)
    for name, program in models.items():
        found = np.empty(len(images), dtype=np.uint8)
        for i, image in enumerate(images):
            scope = {'X': ready[name](image) if name in ready else image}
            exec(program, scope)
            found[i] = scope['p']
        np.testing.assert_array_equal(found, np.fromfile(f'.cache/stress-{dataset}-{name}.pred', np.uint8))
        print(dataset, name, len(images), 'predictions match', flush=True)
