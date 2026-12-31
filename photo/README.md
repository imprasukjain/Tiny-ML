# Reading digits from photos

The classifiers expect a digit the way MNIST draws it. A photo has paper, shadows, ruled lines and several digits. This folder gets from one to the other.

```sh
python -m pip install -r photo/requirements.txt
python photo/read_photo.py photo/note.png
python photo/read_photo.py my_photos/ --model gamma --save marked/
```

![A white note with the digits 2 9 1 2 2 0 2 6.](note.png)

It uses Model Epsilon unless you name another. Delta, Epsilon, Gamma and Beta read all eight digits of this note. Alpha and the original take the fifth for an 8. The note is put together from MNIST test digits.

## What the clean-up does

[cleaner.py](cleaner.py) uses OpenCV and no trained parts.

1. **Which is the ink?** Strokes are the rare values, so it checks whether they are darker or brighter than their surroundings.
2. **Remove the paper.** It estimates the bare paper behind the ink and divides by it, which takes out shadows and lighting.
3. **Find the strokes** with an automatic threshold, and drop ruled lines that run from edge to edge.
4. **Split into digits**, keep pieces stacked above each other together, and sort them into reading order.
5. **Redraw each digit** with an even stroke, 20 pixels on its long side, centered by weight in 28 × 28.

For Models Gamma and Delta, [straighten.py](straighten.py) adds one more step: it slides each row sideways until the digit no longer leans. For Model Epsilon, [normalize.py](normalize.py) does that and also evens out the digit's height and width.

None of this counts towards the size of the programs.

## How well it works

[tests/handwriting.py](../tests/handwriting.py) scores 11,317 pen-and-paper digits from 19 people. No search in this repository used them.

| Model | Scaled and centered | Cleaned up | And straightened | And evened out in size |
| --- | ---: | ---: | ---: | ---: |
| Original | 73.87% | 76.55% | 75.11% | 71.65% |
| Beta | 75.13% | 80.80% | 81.47% | 75.46% |
| Alpha | 82.77% | 86.28% | 86.61% | 82.10% |
| Gamma | 76.56% | 81.94% | 90.71% | 83.90% |
| Delta | 81.11% | 85.68% | 93.19% | 87.92% |
| **Epsilon** | 72.94% | 75.87% | 83.20% | **95.03%** |

Epsilon's weak spot is 9, with 85% right. By writer it ranges from 88% to 100%. Counts per digit and per writer are in [handwriting.csv](../results/handwriting.csv).

## Limits

- It looks for dark or bright strokes on fairly plain paper. Touching digits are read as one.
- The confidence was fitted on digits. A letter or a doodle can still get a high one, because the classifier always picks a digit.
- Tilt still matters a little. With every digit turned by 10° and 20°, Epsilon falls from 95% to 94% and 90%, and Delta from 93% to 91% and 85%.
