"""Run each literal Python expression on clean test images, including the ten demos."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, 'search')
from data import load

models = {}
for name in ['Alpha', 'Beta']:
    path = Path('models') / (name.lower() + '.py')
    code = path.read_bytes()
    assert len(code) == 154 and len(code.split(b'"')[1]) == 57
    models[name] = compile(code, str(path), 'exec')

for dataset, (images, labels) in zip(['MNIST', 'USPS', 'UCI'], load(True)):
    keep = np.ones(len(labels), dtype=bool)
    if dataset == 'MNIST':
        keep[[np.flatnonzero(labels == i)[0] for i in range(10)]] = False
    for name, program in models.items():
        scope = {}
        found = np.empty(len(labels), dtype=np.uint8)
        for i, image in enumerate(images):
            scope['X'] = image
            exec(program, scope)
            found[i] = scope['p']
        expected = np.fromfile(f'.cache/stress-{dataset}-Model {name}.pred', np.uint8)
        np.testing.assert_array_equal(found[keep], expected)
        print(dataset, name, int((found == labels).sum()), '/', len(labels),
              f'{(found == labels).mean():.2%}', flush=True)
