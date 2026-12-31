# Handwriting data

Run `python search/download.py` from the project root to verify the local files and fetch missing data. Source URLs and expected SHA-256 digests are recorded in [download.py](../search/download.py). The app and Arduino examples are already embedded and require no network connection.

## MNIST

Yann LeCun, Corinna Cortes and Christopher J. C. Burges, *The MNIST Database of Handwritten Digits*. The four unmodified IDX gzip files are from the [CVDF mirror](https://github.com/cvdfoundation/mnist). Copyright Yann LeCun and Corinna Cortes. The [Keras dataset documentation](https://github.com/keras-team/keras/blob/master/keras/src/datasets/mnist.py) identifies [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).

The train split has 60,000 images. The test split has 10,000. The drawing pad and arduino/samples.raw use the first test image of each class, reordered from 0 to 9. The sketch embeds the 8. The website renders the samples in purple, including in the README screenshot. These MNIST images and adaptations retain the same terms.

## UCI Optical Recognition of Handwritten Digits

Ethem Alpaydin and Cenk Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository. The [dataset page](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The repository includes the unmodified optdigits.zip archive.

We use the original 32 × 32 bitmaps, combining tra and wdep for training, cv for validation and windep for the independent-writer test.

## UCI Pen-Based Recognition of Handwritten Digits

Ethem Alpaydin and Fevzi Alimoglu (1996), [Pen-Based Recognition of Handwritten Digits](https://doi.org/10.24432/C5MG6K), UCI Machine Learning Repository. The [dataset page](https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits) specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The repository includes the two unmodified files with the raw pen strokes, pendigits-orig.tra.Z and pendigits-orig.tes.Z.

44 people wrote about 250 digits each on a tablet. The 7,494 digits from 30 of them helped to fit Model Epsilon. The 3,498 from the other 14 are only used for testing. [tablet.py](../search/tablet.py) draws the strokes the way the demo does.

## USPS

The [LIBSVM mirror](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass.html#usps) distributes 7,291 training images and 2,007 test images. Source credited by LIBSVM to J. J. Hull, *A Database for Handwritten Text Recognition Research*, 1994. The mirror does not state redistribution terms for this dataset, so the two compressed files are fetched directly from the source and ignored by Git.

## Pen-and-paper digits

[kensanata/numbers](https://github.com/kensanata/numbers), by Alex Schroeder and contributors, dedicated to the public domain under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The manual collection has scans of digits written by 29 people. The first ten writers helped to fit Models Alpha, Gamma, Delta and Epsilon. The other 19 are the test in [handwriting.py](../tests/handwriting.py). [pen.py](../search/alpha/pen.py) downloads commit `fb1f8fb` into .cache on the first run.

The same repository has over 800,000 digits cut from documents, sorted automatically and without a record of the writers. A fixed random sample of 80,000 helped to fit Models Gamma, Delta and Epsilon, and Epsilon also uses more of the 1s and 3s. [documents.py](../search/gamma/documents.py) downloads them.

The ten pen samples in the demo, [pen_samples.raw](../src/pen_samples.raw), come from the manual collection after the photo clean-up.

## Input preparation

MNIST uses its original grayscale pixels. USPS and UCI images are converted to grayscale, cropped around ink above intensity 25 and bilinearly resized to fit a 20-pixel square. The loader centers the ink by intensity on a black 28 × 28 canvas. See [data.py](../search/data.py).
