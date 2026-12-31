# How the classifier works

Models Alpha, Beta and Gamma are this program, with a different string in the quotes. [Models Delta and Epsilon](#model-delta-and-model-epsilon) are the same with longer ones. `X` is a 28 × 28 picture, bright ink on black, and `p` is the digit.

```python
from numpy import*
d=gradient
p=argmin([*b"…57 characters…"]**c_[11:21]@fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])
```

It is a linear classifier: 57 measurements, 10 rows of weights, lowest score wins. What makes it small is that the measurements need no parameters and the weights are computed from the string. [explained.py](explained.py) is the same classifier written out in full. Run it to check the facts on this page against the real programs.

```mermaid
flowchart LR
  X["Picture<br>28 × 28"] --> D["Second differences<br>d(d(X))<br>3 × 2 × 28 × 28"]
  D --> M["Times the picture<br>X*…"]
  X --> M
  M --> F["Inverse Fourier transform<br>3 × 2 × 28 × 54"]
  F --> K["Keep the 57<br>slowest waves"]
  S["57 characters"] --> P["Powers 11 to 20,<br>with overflow<br>10 × 57 weights"]
  K --> A["10 scores<br>lowest wins"]
  P --> A
```

## 1. Second differences

`gradient` of a picture returns two arrays: the change down the page and the change across it. Applying it again to that stack differentiates along three axes, because the stack of two counts as an axis too. The result has six channels.

| First index | Channel 0 | Channel 1 |
| --- | --- | --- |
| 0, along the stack | across − down | across − down, again |
| 1, down the page | curvature down the page | mixed curvature |
| 2, across the page | mixed curvature, again | curvature across the page |

Only four of the six differ. The repeats cost nothing in bytes, and removing them would.

## 2. Times the picture

Multiplying by `X` makes every measurement quadratic in brightness, and gives it a meaning. Summed over a picture with a black border, `X` times its curvature across the page equals minus the squared slope across the page. So each channel measures **edge strength in one direction**: how much of the digit is drawn upright, flat or slanted.

It also makes the program ignore overall brightness. Dimming the picture to 30% multiplies all ten scores by 0.09, and the lowest stays the lowest.

## 3. Fifty-seven slow waves

`irfftn` transforms all four axes. The last one is treated as half of a symmetric spectrum, so 28 columns become 54. After `.T[:,:3].flat[:57]`, measurement `n` is one cosine sum:

$$f_n=\frac{1}{9072}\sum_{a,b,r,c} m_c\,Z_{abrc}\cos 2\pi\left(\frac{ai}{3}+\frac{bj}{2}+\frac{rv}{28}+\frac{ch}{54}\right)$$

`Z` is the product from step 2, `m` is 1 in the first and last columns and 2 elsewhere, and

| Index | Formula | Meaning |
| --- | --- | --- |
| `i` | `n % 3` | how the three rows of the channel table are mixed |
| `j` | `n // 3 % 2` | how the two columns are mixed |
| `v` | `n // 6 % 3` | waves down the page: 0, 1 or 2 |
| `h` | `n // 18` | half waves across the page: 0, 1, 2 or 3 |

Together they say how much edge there is in each direction, and roughly where. The shortest wave is 14 pixels long, so no fine detail gets through. That is enough for a centered digit, and it explains some of the [stress results](../results/stress.csv):

- **Shifts hurt.** 18 measurements ignore a sideways shift, 21 ignore one up or down, and only the first 6 ignore both. The rest compare the digit with fixed places in the frame. Moving MNIST digits by two pixels takes Model Alpha from 92.4% to 83.8% sideways and 70.5% down the page.
- **Noise hardly matters.** Long waves average it away: 91.8% with σ = 30.

Because of the repeated channels, only 46 of the 57 measurements are independent. A logistic regression on them, with unrestricted weights, scores 97.4% on the MNIST test set. That is a fair idea of what the string is giving up.

## 4. Ten weights from one character

`c_[11:21]` is a column of the numbers 11 to 20. Raising the 57 character codes to those powers gives a 10 × 57 table, one row per digit. The numbers don't fit in 64 bits. NumPy keeps the lowest 64 and reads them as a signed number, which scatters the results over the whole range, positive and negative.

So a character isn't a weight. It is a choice of one column out of a fixed catalogue, and that column sets the weight of one measurement for all ten digits at once. This is why the string can't be trained by gradient descent, and has to be [searched for](../search/README.md).

A few characters give exact zeros, because their codes contain enough factors of two to push every remaining bit out.

| Character | Digits that ignore the measurement |
| --- | --- |
| `@` | all ten |
| space, `` ` `` | 2 to 9 |
| `0`, `P`, `p` | 5 to 9 |

The arithmetic must be signed 64-bit integers. In floating point or 32 bits the same string means nothing.

## Where the 154 bytes go

| Part | Bytes |
| --- | ---: |
| `from numpy import*` and newline | 19 |
| `d=gradient` and newline | 11 |
| `p=argmin([*b"` | 13 |
| **the string** | **57** |
| `"]**c_[11:21]@` | 14 |
| `fft.irfftn(X*d(d(X)))` | 21 |
| `.T[:,:3].flat[:57])` | 19 |
| **Total** | **154** |

93 printable characters can stand in the quotes without an escape, so the string holds at most 57 × log₂ 93 = 373 bits, or 47 bytes. NumPy, Python and the preparation of the picture are not counted.

## Model Delta and Model Epsilon

Delta ends in `.T[:4,:4].flat)`. That keeps four waves down the page and four half waves across it, for 4 × 4 × 6 = 96 measurements. The shortest wave down the page is now 9 pixels long. The ending is four bytes shorter than `.T[:,:3].flat[:57])`, so with 96 characters the program takes 93 + 96 = 189 bytes. Everything else on this page still holds, with `v = n // 6 % 4` and `h = n // 24`.

Epsilon ends in `.T[:5,:4].flat)`, which adds a fifth half wave across the page. That makes 120 measurements, 120 characters and 93 + 120 = 213 bytes.

## What the picture has to look like

The classifier expects what MNIST gives it: one digit, bright on black, about 20 pixels on its long side, centered by weight in 28 × 28. How a picture gets there matters as much as the string. On pen-and-paper digits, Model Alpha scores 82.8% when the scan is only scaled and centered, and 86.3% after the [clean-up](../photo/README.md). Gamma and Delta also expect the digit to be [straightened](../photo/straighten.py).

Epsilon expects one step more. [normalize.py](../photo/normalize.py) straightens the digit, brings its height to a fixed spread and its width three quarters of the way to one, and shifts the picture to an average of zero. A tall thin 7 and a short wide one then make similar waves, so the string has less to cover. With the same 120 characters, that is worth more than any other formula we tried.

## On a microcontroller

A full transform of 3 × 2 × 28 × 54 numbers would not fit in 2 KB of memory, and isn't needed. The [Arduino version](../arduino/README.md) adds each pixel's contribution to the needed sums while it walks over the picture, and computes the weights from the strings as it goes. For Gamma and Delta it first straightens the digit inside the same 784 bytes. For Epsilon it makes the rows of the resized digit when they are needed and keeps only five.
