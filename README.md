# Tiny-ML

**Can 57 bytes of weights recognize a handwritten digit?** On the 10,000-image MNIST test set, Model Alpha gets 9,243 digits right and Model Beta gets 9,210. They use the same math and differ only in a 57-character string.

[Download the offline demo](https://github.com/imprasukjain/Tiny-ML/raw/refs/heads/main/index.html) · [How it works](docs/architecture.md) · [How the strings were found](search/README.md) · [Benchmark CSV](results/stress.csv) · [Photo reader](photo/README.md) · [Arduino Uno R3](arduino/README.md) · [Datasets](data/README.md)

![The same handwritten 8 on the drawing pad produces an 8 from Model Alpha and a 9 from Model Beta.](docs/demo.png)

## Try it

Download [index.html](index.html) and open it in a browser. Everything runs locally. Draw one digit, or select an MNIST sample. The purple and green panels show each prediction for the same pixels. Try shifting the input four pixels to the right. Open **Stress tests** to see how often predictions change across thousands of images.

The opening sample is a real disagreement. Both models also read the sample 3 as an 8. These ten examples are excluded from the comparison below.

## What fits in 57 bytes?

| Item | Size | What it includes |
| --- | ---: | --- |
| One weight string | 57 B | ASCII values that generate 10 × 57 coefficients |
| One Python classifier | 154 B | The string, NumPy import and prediction expression |
| One grayscale image | 784 B | 28 × 28 unsigned bytes |
| Uno R3 program | 7,608 B | Both models, feature extraction, serial input and one demo image |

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

| Source | Images | Alpha clean | Beta clean | Alpha stressed | Beta stressed |
| --- | ---: | ---: | ---: | ---: | ---: |
| MNIST, excluding demos | 9,990 | 92.43% | 92.11% | 76.92% | 76.43% |
| USPS | 2,007 | 83.76% | 87.49% | 67.10% | 72.02% |
| UCI Optical Digits* | 1,797 | 86.25% | 85.14% | 69.77% | 68.90% |
| **Equal-source mean** | **13,794** | **87.48%** | **88.25%** | **71.26%** | **72.45%** |

\* Model Alpha was fitted on the first 900 of these UCI digits, so its UCI score and mean are not fully independent. On the other 897 it scores 88.07% and Beta 85.62%.

Each source gets one third of the weight. The stress columns average 14 independent changes to the clean inputs, including shifts, blur, rotation, noise, lighting, center blocking and inversion. We kept the original labels even when a transformation obscured the digit. The [90 rows](results/stress.csv) cover 413,820 predictions.

Beta leads on average. Alpha leads on clean MNIST and UCI. On 1,009 clean MNIST threes, Alpha predicted 8 on 23 images and Beta did so on 14. These are repeatedly used benchmarks. Accuracy on a new device, writer population or camera feed remains an open question. Supply centered, bright ink on black. The classifiers always choose a digit, even for an unrelated input.

### Pen on paper

The order changes on 11,317 scanned digits from 19 people, which no search here used.

| Model | Scaled and centered | With the photo clean-up |
| --- | ---: | ---: |
| Starting expression | 73.87% | 76.55% |
| Model Beta | 75.13% | 80.80% |
| **Model Alpha** | **82.77%** | **86.28%** |

Alpha was fitted partly on pen digits from ten other writers and Beta was not, which is the likely reason. The [photo reader](photo/README.md) applies the clean-up to your own pictures. [Counts per digit and writer](results/handwriting.csv).

## Reproduce the experiment

Use a 64-bit Linux environment with Python 3.12 and GNU gzip. The browser demo requires none of these dependencies. Start in the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python search/download.py
OPENBLAS_NUM_THREADS=1 python tests/benchmark.py --verify
python tests/exact.py
python build.py
```

The downloader checks the included MNIST and UCI archives and fetches USPS from LIBSVM. The benchmark writes results/stress.csv and caches clean inputs and predictions in .cache. The exact check runs both 154-byte expressions on the complete test sets and compares the shared subset to the batch implementation. The build regenerates the self-contained index.html from [src](src/), the model files, MNIST examples and the results CSV.

With Node.js and g++ installed, check the website and desktop C++ implementations against the saved Python predictions.

```sh
node tests/verify.cjs
(cd arduino && python verify.py)
```

Both implementations matched all 27,588 clean predictions in this run. Changes to floating-point arithmetic may affect borderline scores. We used NumPy 2.3.5, SciPy 1.17, Pillow 13 and Node 24.

The pen-and-paper test and the photo reader also need OpenCV.

```sh
python -m pip install -r photo/requirements.txt
python tests/handwriting.py
python photo/test_photo.py
python docs/explained.py
```

## Arduino

The [sketch](arduino/PixelDigits/) computes only the required Fourier terms, shares features between the two classifiers and accepts 784-byte frames over serial. On a **simulated** 16 MHz ATmega328P, both predictions together averaged 239 ms across the ten samples. Static SRAM was 1,280 bytes and the maximum observed stack depth was 194 bytes. Capture, resizing and serial transfer are outside that timing. No physical-board or power measurements have been made.

[Setup, memory accounting and limitations](arduino/README.md) · [Simulator output](arduino/simulation.txt)

## Origins and credit

The program and its original weights are by Miles Cranmer, who [posted it on 27 December 2026](https://x.com/MilesCranmer/status/2137236204248764563). The [starting expression](search/original.py) is his. It has also circulated as a 128-byte example with imports preloaded. The contributions here are the alternative weight strings, evaluation across four sources of handwriting, the photo clean-up, browser implementation and Arduino port.

Model Alpha merges a retrained string with four others, including Beta, and was searched for with Claude. See [how it was found](search/alpha/README.md). Model Beta is the Mixed candidate chosen from [2,833 recorded strings](search/candidates.csv), searched for with Codex. See the [search notes](search/README.md) for the selection rule, code and reproducibility limits. [Dataset credits and licensing](data/README.md) cover the archived datasets and sample images.
