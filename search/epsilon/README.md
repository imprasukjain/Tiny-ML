# How Model Epsilon was found

Model Epsilon came from drawing on the [demo](https://imprasukjain.github.io/Tiny-ML/). Every model read a 1 with a flat foot as a 2, and a slanted, pointed 3 as something else. The test sets had not shown it, because few people in them write that way.

Epsilon is the same program with a string of 120 characters, which takes **213 bytes**. It gets **92.79%** on the 19 test writers, against 93.19% for Model Delta, and it reads the digits that Delta could not.

| None of these were used for fitting | Pictures | Gamma | Delta | Epsilon |
| --- | ---: | ---: | ---: | ---: |
| Real 1s with a foot | 573 | 32.81% | 37.35% | **95.46%** |
| MNIST test 1s with a foot drawn on | 1,113 | 24.98% | 52.38% | **97.66%** |
| 3s tilted by 20° either way | 4,282 | 72.65% | 81.43% | **92.88%** |
| Pen on paper, 19 writers | 11,317 | 90.71% | **93.19%** | 92.79% |
| MNIST test | 10,000 | 89.32% | 92.77% | **93.21%** |

The first row is mostly 1s found in documents, many of them printed.

## What it was fitted on

[collect.py](collect.py) builds this set. The share is how much each part counts, whatever its size.

| Source | Pictures | Share |
| --- | ---: | ---: |
| Digits cut from documents, as for Delta, minus 345 that look mislabelled | 79,655 | 43% |
| Pen on paper, 10 Swiss writers | 5,677 | 26% |
| MNIST training digits, enlarged as ink on paper | 24,999 | 14.5% |
| 1s with a foot: 1,300 real ones and 5,600 with a foot drawn on | 6,862 | 6.5% |
| 3s that Delta misread in documents, and tilted 3s | 9,045 | 5.5% |
| Digits from the first three rows, turned by up to 18° | 25,677 | 4.5% |

Only about one document 1 in fifty has a foot. All 94,075 were searched for them, and three in ten of those found were kept out for the table above.

## Why it is longer

At Delta's 96 characters, the same data fixed the 1s and 3s but cost about 1.5 points on the 19 writers. At Gamma's 57 there wasn't room at all. With 120 characters the cost is 0.4 points.

The program ends in `.T[:5,:4].flat)`, which adds one more half wave across the page to [Delta's measurements](../../docs/architecture.md#model-delta-and-model-epsilon).

## What to keep in mind

- The size was chosen with the 19 writers' scores in view, which was not so for Gamma and Delta. That makes its 92.79% slightly less strict.
- Plain 1s got a little worse, from 95.5% to 92.7% on the 19 writers, and 2s from 95.8% to 93.6%. 3s went from 92.0% to 94.0%.
- Like Gamma and Delta, it needs the digit straightened, and that isn't counted in its size.

## Run it

From the repository root, with gcc installed.

```sh
python -m pip install -r photo/requirements.txt scikit-learn
python search/epsilon/collect.py           # about six minutes, after a 400 MB download
python search/epsilon/compare.py           # the first three rows of the table
python search/gamma/find.py check          # recompute the loss of the archived strings
python search/gamma/find.py run --model epsilon --minutes 45
```

The search is the one in [search/gamma](../gamma/README.md). `check` confirms that Epsilon has the lowest loss, 0.0567, of the 30 strings in [strings.csv](strings.csv).
