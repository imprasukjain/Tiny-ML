# How Model Alpha was found

Model Alpha has the same 97 bytes of code as the [starting expression](../original.py) and a new 57-character string. The aim was a string that reads other people's handwriting, not only MNIST. It came out of three searches, each starting from the last. [Models Gamma and Delta](../gamma/README.md) have since passed it on pen and paper.

1. **Retrain.** From the original string, search for one that does well on a mix of handwriting. This gave *first retrain* in the table below.
2. **Combine.** Take five parents: the original, first retrain, Model Beta and two more Codex strings fitted to MNIST, USPS and UCI (*mixed 2* and *mixed 3*). Improve each, then merge the results over and over.
3. **Finish.** Take the string with the lowest loss on all the fitting data, and try to improve it on a larger sample. Nothing better turned up. That is Model Alpha.

Of its 57 characters, 40 are the same as in first retrain, 10 come from the other parents and 7 are new.

## What it was fitted on

[features.py](features.py) rebuilds this set of 72,931 pictures. The share is how much each part counts, whatever its size.

| Source | Pictures | Share |
| --- | ---: | ---: |
| MNIST training digits, as they are | 20,000 | 23.5% |
| MNIST, enlarged as ink on paper and [cleaned up](../../photo/README.md) | 15,000 | 23.5% |
| MNIST, tilted by up to 20° | 20,000 | 12% |
| Pen on paper, 10 Swiss writers | 5,677 | 19.25% |
| The same scans, turned, slanted and stretched | 11,354 | 15.75% |
| UCI digits at 8 × 8 | 900 | 6% |

**An overlap to know about:** those 900 are the first half of the UCI test set (`windep`) used in this repository's benchmark. On the other 897, which Alpha never saw, it scores 88.07% and Beta 85.62%.

## What is minimized

For each picture, the margin is the lowest wrong score minus the score of the true digit. The loss is a ramp: 1 when clearly wrong, 0 when clearly right, straight in between. The ramp gives the search a slope to follow without letting hopeless digits dominate. Every picture is first scaled to a similar feature length, which never changes its answer.

## How it searches

One character sets ten weights at once, so there is no gradient to follow. [anneal.c](anneal.c) uses simulated annealing.

- **Move:** change one character. The scores change by one column, so a move costs one pass over the pictures and not 57.
- **Accept:** always if the loss drops, sometimes if it rises, less often as the run cools.
- **Skip:** remember what each move cost last time, and mostly skip the hopeless ones.
- **Sample:** keep every hard picture and one easy one in eight, counted eight times.
- **Merge:** given several good strings, propose mostly characters that one of them already has at that position. Good strings disagree in useful places, and this finds combinations that single changes don't reach.

[merge.py](merge.py) runs the whole thing. It keeps the 24 best strings that differ in at least eight characters, and alternates fresh descents with merges.

## Results

None of these pictures was used to fit first retrain or Alpha. The pen digits are 11,317 scans from 19 people. Run [compare.py](compare.py) to get the table.

| String | MNIST test | UCI, last 897 | Pen, scaled and centered | Pen, cleaned up |
| --- | ---: | ---: | ---: | ---: |
| Original | **95.11%** | 65.66% | 73.87% | 76.55% |
| First retrain | 92.31% | 83.28% | **83.07%** | 86.25% |
| Model Beta | 92.10% | 85.62% | 75.13% | 80.80% |
| Mixed 2 | 91.84% | 83.05% | 71.79% | 76.92% |
| Mixed 3 | 91.78% | 82.27% | 71.72% | 78.27% |
| **Model Alpha** | 92.43% | **88.07%** | 82.77% | **86.28%** |

Retraining made the big difference on pen and paper. Combining did not add to that, but it lifted the UCI score by almost five points. The price of both is 2.7 points on MNIST.

## What didn't work

- **Merging only the parents' own characters** gave first retrain back. The parents had to be improved separately first.
- **A quadratic approximation of the loss**, which makes moves almost free, was too rough to be useful.

## Run it

From the repository root, with gcc installed.

```sh
python -m pip install -r photo/requirements.txt
python search/alpha/features.py            # a few minutes, downloads the pen digits
python search/alpha/merge.py check         # recompute the loss of all 28 archived strings
python search/alpha/merge.py run --minutes 45
python search/alpha/compare.py
```

`check` is the exact replay: it recomputes the fitting loss of every string in [strings.csv](strings.csv) and confirms that Model Alpha has the lowest, 0.1329. `run` searches again from the five parents, without looking at Alpha. The path depends on timing and on the number of cores, so expect a different string.

In a 19-minute trial on two cores, this version found new strings down to 0.1339. That is close to the best parent, first retrain at 0.1337, but it did not reach Alpha. Allow it longer, or try several seeds.

The code here is a tidied version of what was used. In the original run, Alpha appeared seven and a half minutes into the merging. Half an hour more, and a last pass that changed two characters at a time, found nothing lower. That last pass is left out here. *Mixed 2* and *mixed 3* are not in [candidates.csv](../candidates.csv), so which UCI digits they saw isn't recorded.
