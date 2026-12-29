# Reading digits from photos

The classifiers expect a digit the way MNIST draws it. A photo has paper, shadows, ruled lines and several digits. This folder gets from one to the other.

```sh
python -m pip install -r photo/requirements.txt
python photo/read_photo.py photo/note.png
python photo/read_photo.py my_photos/ --model beta --save marked/
```

![A white note with the digits 2 9 1 2 2 0 2 6.](note.png)

On this note, Model Alpha reads `2 9 1 2 8 0 2 6` and gets the fifth digit wrong. Model Beta reads all eight. The note is put together from MNIST test digits.

## What the clean-up does

[cleaner.py](cleaner.py) uses OpenCV and no trained parts.

1. **Which is the ink?** Strokes are the rare values, so it checks whether they are darker or brighter than their surroundings.
2. **Remove the paper.** It estimates the bare paper behind the ink and divides by it, which takes out shadows and lighting.
3. **Find the strokes** with an automatic threshold, and drop ruled lines that run from edge to edge.
4. **Split into digits**, keep pieces stacked above each other together, and sort them into reading order.
5. **Redraw each digit** with an even stroke, 20 pixels on its long side, centered by weight in 28 × 28.

None of this is part of the 154 bytes.

## How well it works

[tests/handwriting.py](../tests/handwriting.py) scores 11,317 pen-and-paper digits from 19 people. No search in this repository used them.

| Model | Scaled and centered | Cleaned up |
| --- | ---: | ---: |
| Original | 73.87% | 76.55% |
| Model Beta | 75.13% | 80.80% |
| **Model Alpha** | **82.77%** | **86.28%** |

Alpha beats the original for 18 of the 19 writers. Its weak spot is 9, with 61% right. Counts per digit and per writer are in [handwriting.csv](../results/handwriting.csv).

## Limits

- It looks for dark or bright strokes on fairly plain paper. Touching digits are read as one.
- The confidence was fitted on digits. A letter or a doodle can still get a high one, because the classifier always picks a digit.
- Tilt matters. In a test on 1,000 tidied digits, Model Alpha read 91% correctly at 10° and 70% at 25°.
