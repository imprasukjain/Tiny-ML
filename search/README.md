# How Model Beta was selected

This page covers Model Beta. Model Alpha came from a different search, described in [alpha/README.md](alpha/README.md). Models Gamma and Delta came later, from a [third one](gamma/README.md), and Model Epsilon from the same search on [more kinds of digits](epsilon/README.md).

The starting expression is [original.py](original.py). The search changes only the 57 ASCII bytes between quotes. It tries printable characters that need no escaping in the byte literal, using randomized coordinate descent with a clipped multiclass margin loss. It normalizes features by a positive scalar per image during search.

A fixed permutation with seed 742 reserves 6,000 MNIST and 1,000 USPS training images for validation. UCI uses the supplied cv set of 946 examples. Training uses 54,000 MNIST, 6,291 USPS and 2,877 UCI samples. The final rule maximizes the unweighted mean of the three clean validation accuracies among candidates scoring at least 92% on MNIST validation. No test examples enter this search. The original string is by [Miles Cranmer](https://x.com/MilesCranmer/status/2137236204248764563).

The two searches differ in what they optimize for. Beta's balances three datasets of small, tidy digits and never touches their test sets. Alpha's adds scanned pen-and-paper digits and tilted ones, and used half of the UCI test set.

## Replay selection

From this directory with the Python dependencies installed, run `python select_model.py` in a fresh checkout. This reads candidates.csv and regenerates ../models/beta.py. Each row stores a hex-encoded string and three validation accuracy fractions. The 2,833 recorded candidates yield 92.00%, 91.30% and 88.69% validation accuracy for the winner.

## Repeat the full search

Work in a separate checkout. These commands write intermediate files under data/ and replace the candidate archive and Model Beta. Run from search/ on Linux with GNU gzip and a C++17 compiler.

```sh
export OPENBLAS_NUM_THREADS=1
python download.py
python data.py
g++ -shared -fPIC -std=c++17 -Ofast -march=native search.cpp -o sweep.so
python search.py 42 140
python search.py 77 200
python refine.py
python select_model.py
```

The original second search began while the first was finishing. Its starting pool can differ on a sequential run. Compiler optimizations and floating-point arithmetic can also change the trajectory. Use the archived candidates for an exact replay of selection. After changing weights, regenerate the benchmark, website and Arduino tables with tests/benchmark.py --verify, build.py and arduino/generate.py from the repository root.
