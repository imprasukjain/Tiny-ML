# How Models Gamma and Delta were found

The aim was real handwriting. The target was 92% on [pen-and-paper digits from 19 people](../../tests/handwriting.py), where Model Alpha gets 86.6% at best.

- **Model Gamma** is the 154-byte program with a new 57-character string: **90.71%**.
- **Model Delta** keeps 96 measurements where Gamma keeps 57, which takes 189 bytes: **93.19%**.

[Model Epsilon](../epsilon/README.md) has since been made for 1s with a foot and slanted 3s, which both of these mostly miss.

## What changed since Alpha

**The formula wasn't the limit.** With unrestricted weights, the same 57 measurements reach about 94% on ten writers they weren't fitted to, and about 96% once the digits are straightened. The rest is lost in squeezing the weights into a string, and in what the string is fitted on.

1. **More handwriting.** [documents.py](documents.py) reads 80,000 digits that were cut from real documents. They have the long-stroke 1s and crossed 7s that MNIST lacks.
2. **Straightening.** [straighten.py](../../photo/straighten.py) slides each row of a digit sideways until the ink leans neither way. Both models depend on it. Without it, Gamma drops to 81.94% and Delta to 85.68%.
3. **A better search.** It rewrites groups of characters at once, as described below.

## What they were fitted on

[digits.py](digits.py) rebuilds this set. Every digit goes through the photo clean-up and is straightened. The share is how much each part counts, whatever its size.

| Source | Pictures | Share |
| --- | ---: | ---: |
| Digits cut from documents | 80,000 | 55% |
| Pen on paper, 10 Swiss writers | 5,677 | 30% |
| MNIST training digits, enlarged as ink on paper | 24,999 | 15% |

## How it searches

The loss is the same kind of ramp as in [Alpha's search](../alpha/README.md). [find.py](find.py) does this:

- **Start** from the best unrestricted weights, and find strings that come close to them where it matters.
- **Model** the loss around the current string with its slope and curvature. This turns checking a change into a microsecond of arithmetic.
- **Rewrite** a random group of characters, from two to all of them, by annealing on that model ([quad.c](quad.c)).
- **Check** the result on the real loss, and keep it only if that agrees.

Runs of one minute from many starts did better than a few long ones. The final strings are the ones with the lowest loss on all the fitting digits.

Alpha's search tried a similar approximation and found it too rough. The difference is that here it only makes suggestions.

## Results

Each model gets the clean-up it does best with. The 19 people were scored once, after the strings were chosen.

| Model | Program | Straightened | Pen on paper | MNIST test, same setting |
| --- | ---: | --- | ---: | ---: |
| Original | 154 B | no | 76.55% | **95.11%** |
| Beta | 154 B | yes | 81.47% | 93.49% |
| Alpha | 154 B | yes | 86.61% | 94.09% |
| **Gamma** | 154 B | yes | 90.71% | 89.32% |
| **Delta** | 189 B | yes | **93.19%** | 92.77% |

Gamma and Delta each beat the original for 18 of the 19 writers. The exception is the writer the original already reads best, at 91%.

## What to keep in mind

- Neither the photo clean-up nor the straightening counts towards the program size.
- MNIST got worse. These strings are specialists.
- The document digits come with no record of who wrote them, so an overlap with the 19 people can't be ruled out. The two sets were collected separately.
- Some document digits are printed or mislabelled. They were left in.

## What didn't help

These were compared on the fitting digits, with short searches or with unrestricted weights.

- **Small formula changes** that fit in 154 bytes, `X**.7`, `+X` and powers starting at 12 or 13, made no difference beyond chance.
- **Evening out the size and width** of digits, on top of straightening, gained at most 0.3 points.

## Run it

From the repository root, with gcc installed.

```sh
python -m pip install -r photo/requirements.txt
python search/gamma/digits.py              # about five minutes, after a 400 MB download
python search/gamma/find.py check          # recompute the loss of all 56 archived strings
python search/gamma/find.py run --model gamma --minutes 20
python tests/handwriting.py
```

`check` is the exact replay: it recomputes the loss of every string in [strings.csv](strings.csv) and confirms that Gamma (0.0894) and Delta (0.0638) have the lowest. `run` starts from nothing. An 8-minute trial on two cores reached 0.0929 for Gamma's size. The path depends on timing, so expect a different string.

## Credit

The idea of letting a quadratic model suggest group changes comes from [ajanraj/mnist](https://github.com/ajanraj/mnist) and its adaptation in [paul-tian/mnist-154](https://github.com/paul-tian/mnist-154). The code here was written separately. Delta's shorter ending, `.T[:4,:4].flat`, follows entries on the [MNIST byte golf leaderboard](https://github.com/paperpaper886/mnist-byte-golf-bench). The program is by [Miles Cranmer](https://x.com/MilesCranmer/status/2137236204248764563).
