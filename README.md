# Tiny-ML

**Can 57 bytes of weights recognize a handwritten digit?** Miles Cranmer's 154-byte Python classifier gets 95.11% on MNIST, but 76.55% on pen-and-paper digits from 19 people. The models here keep his math and change the string that holds the weights.

| Model | Program | Pen on paper | On a tablet | MNIST |
| --- | ---: | ---: | ---: | ---: |
| Original | 154 B | 76.55% | 75.90% | 95.11% |
| [Beta](models/beta.py) | 154 B | 81.47% | 81.30% | 93.49% |
| [Alpha](models/alpha.py) | 154 B | 86.61% | 83.59% | 94.09% |
| [Gamma](models/gamma.py) | 154 B | 90.71% | 88.88% | 89.32% |
| [Delta](models/delta.py) | 189 B | 93.19% | 92.20% | 92.77% |
| [Epsilon](models/epsilon.py) | 213 B | **95.03%** | **96.31%** | **95.52%** |

Epsilon also reads 1s with a foot and quick, pointed 3s, which the others mostly miss.

Digits are [cleaned up](photo/README.md) first, and straightened for every model except the original, which does better without. Epsilon's are also brought to a similar size, and it depends on that. Those steps are not counted in the program size. [More on this comparison](#pen-on-paper).

**[Try the live demo](https://imprasukjain.github.io/Tiny-ML/)** · [Download it](https://github.com/imprasukjain/Tiny-ML/raw/refs/heads/main/index.html) · [How it works](docs/architecture.md) · How we found [Beta](search/README.md), [Alpha](search/alpha/README.md), [Gamma and Delta](search/gamma/README.md), [Epsilon](search/epsilon/README.md) · [Benchmark CSV](results/stress.csv) · [Photo reader](photo/README.md) · [Arduino Uno R3](arduino/README.md) · [Datasets](data/README.md)

[![A slanted handwritten 9 in the demo. The original reads it as an 8 and Model Epsilon as a 9.](docs/demo.png)](https://imprasukjain.github.io/Tiny-ML/)

## Try it

Open the [live demo](https://imprasukjain.github.io/Tiny-ML/), or download [index.html](index.html) and open it in a browser. Either way, everything runs on your device. Draw one digit, or pick a sample, and the original and Model Epsilon read it side by side. Switch from Epsilon to Delta, Gamma, Alpha or Beta to compare any of them with the original. Try shifting the input four pixels to the right. Open **Stress tests** to compare all six across thousands of images.

The opening sample is a real disagreement. The ten pen-and-paper samples were picked by a [fixed rule](src/pen_samples.py), one from each of ten people. Epsilon reads all ten, Gamma and Delta nine and the original eight. Of the ten MNIST samples, Epsilon and the original read nine, Delta eight and Gamma seven.

## What fits in 57 bytes?

| Item | Size | What it includes |
| --- | ---: | --- |
| One weight string | 57 B | ASCII values that generate 10 × 57 coefficients |
| One Python classifier | 154 B | The string, NumPy import and prediction expression |
| Model Delta | 189 B | The same, with 96 characters and 96 measurements |
| Model Epsilon | 213 B | The same, with 120 characters and 120 measurements |
| One grayscale image | 784 B | 28 × 28 unsigned bytes |
| Uno R3 program | 13,572 B | Alpha, Beta, Gamma, Delta and Epsilon, straightening and sizing, feature extraction, serial input and one demo image |

The Python count excludes the interpreter, NumPy, input preparation and working memory. Each [model file](models/) uses LF line endings with no final newline. To run Model Alpha from the project root with 64-bit NumPy, try the sample 8.

```python
from pathlib import Path
from runpy import run_path
import numpy as np

samples = np.fromfile("arduino/samples.raw", dtype=np.uint8).reshape(10, 28, 28)
for model in ("alpha", "beta"):
    path = Path("models") / f"{model}.py"
    state = run_path(str(path), init_globals={"X": samples[8]})
    print(model, int(state["p"]))  # alpha 8, beta 9
```

Each classifier multiplies the input by second differences, applies an inverse real Fourier transform and selects 57 features. Raising the seed bytes to powers 11 through 20 in signed 64-bit arithmetic generates ten weight vectors. Integer wraparound matters. The digit with the lowest dot product wins. A score is a ranking, not a probability. The [architecture page](docs/architecture.md) goes through each step, and [explained.py](docs/explained.py) is the same classifier written out in full.

## Results

### Pen on paper

11,317 scanned digits from 19 people. No search here used them, and Gamma and Delta were scored on them once, after their strings were chosen. Epsilon was picked with these scores in view, from [several equally good strings](search/epsilon/README.md#what-to-keep-in-mind) that get 94.5% to 95.0%.

| Model | Scaled and centered | Cleaned up | And straightened | And evened out in size |
| --- | ---: | ---: | ---: | ---: |
| Original | 73.87% | **76.55%** | 75.11% | 71.65% |
| Beta | 75.13% | 80.80% | **81.47%** | 75.46% |
| Alpha | 82.77% | 86.28% | **86.61%** | 82.10% |
| Gamma | 76.56% | 81.94% | **90.71%** | 83.90% |
| Delta | 81.11% | 85.68% | **93.19%** | 87.92% |
| Epsilon | 72.94% | 75.87% | 83.20% | **95.03%** |

At the same size as the original, Gamma reads 1,603 more digits correctly. Delta reads 1,883 more with 35 extra bytes, and Epsilon 2,092 more with 59. Both beat the original for 18 of the 19 writers, and Epsilon for all 19.

What differs is mostly the training data. The original gets 30% of these 9s and 42% of these 7s, and Delta gets 85% and 95%. Beta was fitted on small, tidy digits. Alpha added pen digits from ten other people. Gamma and Delta added 80,000 digits cut from documents, whose writers aren't recorded, so an overlap with the 19 can't be ruled out. The price was accuracy on MNIST, which Epsilon wins back. Its weakest digit is still the 9, at 85%.

[Counts per digit and writer](results/handwriting.csv) · [How the clean-up works](photo/README.md)

### Small, tidy digits

| Source | Images | Alpha clean | Beta clean | Alpha stressed | Beta stressed |
| --- | ---: | ---: | ---: | ---: | ---: |
| MNIST, excluding demos | 9,990 | 92.43% | 92.11% | 76.92% | 76.43% |
| USPS | 2,007 | 83.76% | 87.49% | 67.10% | 72.02% |
| UCI Optical Digits* | 1,797 | 86.25% | 85.14% | 69.77% | 68.90% |
| **Equal-source mean** | **13,794** | **87.48%** | **88.25%** | **71.26%** | **72.45%** |

\* Model Alpha was fitted on the first 900 of these UCI digits, so its UCI score and mean are not fully independent. On the other 897 it scores 88.07% and Beta 85.62%.

Each source gets one third of the weight. The stress columns average the 14 changes described below.

Here Beta leads on average. Alpha leads on clean MNIST and UCI. On 1,009 clean MNIST threes, Alpha predicted 8 on 23 images and Beta did so on 14. These are repeatedly used benchmarks. Accuracy on a new device, writer population or camera feed remains an open question. Supply centered, bright ink on black. The classifiers always choose a digit, even for an unrelated input.

### Stress tests

Accuracy averaged over 14 independent changes to the clean inputs, including shifts, blur, rotation, noise, lighting, center blocking and inversion. We kept the original labels even when a change obscured the digit.

| Source | Images | Original | Beta | Alpha | Gamma | Delta | Epsilon |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pen on paper | 11,317 | 67.55% | 69.86% | 72.99% | 78.77% | 81.48% | **81.71%** |
| Tablet | 3,498 | 66.63% | 70.79% | 72.20% | 77.28% | 80.99% | **83.79%** |
| MNIST, excluding demos | 9,990 | 80.48% | 76.43% | 76.92% | 76.45% | 79.33% | **81.23%** |
| UCI Optical Digits | 1,797 | 57.72% | 68.90% | 69.77% | 72.09% | 73.22% | **82.39%** |

Straightening also centers the digit, so shifts hardly affect Gamma, Delta and Epsilon. They do worse than the others when the center is blocked, and Epsilon also with strong noise and inverted colors, which confuse its sizing step. Heavy blur defeats all six. Only Alpha and Beta have been run on USPS. The [390 rows](results/stress.csv) cover 2,454,390 predictions.

## Reproduce the experiment

Use a 64-bit Linux environment with Python 3.12 and GNU gzip. The browser demo requires none of these dependencies. Start in the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r photo/requirements.txt
python search/download.py
OPENBLAS_NUM_THREADS=1 python tests/benchmark.py --verify
python tests/exact.py
python build.py
```

The downloader checks the included MNIST and UCI files and fetches USPS from LIBSVM. The benchmark downloads the pen digits, writes results/stress.csv and caches clean inputs and predictions in .cache. If the USPS files are missing, it keeps the saved USPS rows. The exact check runs the six literal programs on every cached input and compares them to the batch implementation. The build regenerates the self-contained index.html from [src](src/), the model files, MNIST examples and the results CSV.

With Node.js and g++ installed, check the website and the Arduino code, built for the desktop, against the saved Python predictions.

```sh
node tests/verify.cjs
(cd arduino && python verify.py)
```

On 26,602 digits, the website matched every prediction of all six models. The Arduino code matched every prediction of Alpha and Beta, all but 9 of Gamma's, 5 of Delta's and 4 of Epsilon's, because it straightens and resizes into whole bytes. An earlier run also matched Alpha and Beta on USPS. Changes to floating-point arithmetic may affect borderline scores. We used NumPy 2.5.3, SciPy 1.18.1, Pillow 13, OpenCV 5 and Node 22.

The pen-and-paper comparison, the photo reader and the architecture page have their own checks.

```sh
python tests/handwriting.py
python photo/test_photo.py
python docs/explained.py
```

## Arduino

The [sketch](arduino/PixelDigits/) runs Alpha, Beta, Gamma, Delta and Epsilon. It computes only the required Fourier terms, straightens or resizes the digit where the model needs it and accepts 784-byte frames over serial. On a **simulated** 16 MHz ATmega328P, Alpha and Beta together averaged 237 ms across the ten samples, Gamma and Delta together 389 ms with straightening, and Epsilon 778 ms with sizing. Static SRAM was 1,681 bytes and the maximum observed stack depth was 222 bytes, of 2,048 in all. Capture, resizing and serial transfer are outside that timing. No physical-board or power measurements have been made.

[Setup, memory accounting and limitations](arduino/README.md) · [Simulator output](arduino/simulation.txt)

## Origins and credit

The program and its original weights are by Miles Cranmer, who [posted it on 27 December 2026](https://x.com/MilesCranmer/status/2137236204248764563). The [starting expression](search/original.py) is his. It has also circulated as a 128-byte example with imports preloaded. The contributions here are the alternative weight strings, evaluation across five sources of handwriting, the photo clean-up, straightening and sizing, browser implementation and Arduino port.

Model Alpha merges a retrained string with four others, including Beta, and was searched for with Claude. See [how it was found](search/alpha/README.md). Model Beta is the Mixed candidate chosen from [2,833 recorded strings](search/candidates.csv), searched for with Codex. See the [search notes](search/README.md) for the selection rule, code and reproducibility limits. Models Gamma and Delta came from a [new search on real handwriting](search/gamma/README.md), made with Claude. Model Epsilon came from a [faster search on more kinds of digits](search/epsilon/README.md), after drawing on the demo showed what the others missed. [Dataset credits and licensing](data/README.md) cover the archived datasets and sample images.

## License

The code here is under the [MIT license](LICENSE). That can't cover what isn't ours: Miles Cranmer's program and string, which every model builds on, and the datasets. The MNIST digits in the demo, the sketch and the sample note keep [their own terms](data/README.md).
