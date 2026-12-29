# PixelDigits for Arduino Uno R3

Run Model Alpha (V2) and Model Beta (Mixed) on a single prepared 28 × 28 digit. The Arduino sketch includes both models, feature extraction and a startup test. No Python, NumPy or network connection is required on the board.

## Try the sketch

1. Extract the ZIP. Open PixelDigits/PixelDigits.ino in Arduino IDE with the Arduino AVR Boards package installed. Keep both header files alongside the sketch.
2. Select Arduino Uno (ATmega328P, 16 MHz), choose the board's serial port and upload.
3. Open Serial Monitor at 115200 baud. Reset the board to repeat the startup test. The built-in MNIST 8 should produce Alpha=8 Beta=9, then a duration in microseconds and READY. Beta misreads this particular 8.
4. To send all ten examples, close Serial Monitor and run the following commands on the connected computer with Python 3.8 or newer. Substitute your port for COM3.

```sh
python -m pip install pyserial
python send.py COM3 samples.raw
```

Opening the port normally resets the Uno. If it does not, press reset while the sender waits for the startup line. The ten frames are the first MNIST test example for each digit, ordered 0 to 9, from the MNIST database by LeCun, Cortes and Burges. We excluded these examples from the published comparison. They demonstrate operation and do not estimate accuracy.

## Supply another input

After READY send exactly 784 binary bytes per image, row by row from top left, with values 0 for background to 255 for bright ink. Wait for READY before each frame. No header, newline, PNG or JPEG encoding. A one-second serial timeout discards an incomplete frame. The sender accepts any file with one or more such frames.

Center a single digit by ink mass and scale its ink bounding box to fit within 20 × 20 pixels, preserving aspect ratio. Capture, segmentation, resizing and centering must happen before the sketch receives the frame. To connect a sensor directly, fill frame with these pixels and call classify(). Both models always pick a digit, including for blank or unrelated images. Gate invalid inputs separately.

## Measurements

The sketch was cross-compiled with avr-g++ 14.2.0 and Arduino AVR core 1.8.7 with size optimization and link-time optimization. The simulator was simavr 1.6 configured as an ATmega328P at 16 MHz. Physical hardware, power draw, attached sensors and a real serial connection have not been tested. Different toolchains may change memory use and timing.

| Resource | Measurement |
| --- | ---: |
| Firmware flash including the demo, both models and serial code | 7,608 B |
| Static SRAM including serial buffers | 1,280 B |
| Maximum stack observed on startup and the ten frames | 194 B |
| Remaining SRAM at that observation | 574 B |
| Combined inference time, mean of ten examples | 238.9 ms |
| Range | 201.0 to 261.0 ms |

Flash is .text plus .data. Static SRAM is .data plus .bss. The stack observation is a sample, not a worst-case guarantee. The 784-byte frame, 228-byte feature array and 80-byte intermediate array are included in static SRAM. The code shares the feature vector between the two predictors. Timings exclude the serial transfer, startup and input preparation. Dark pixels are skipped, so a dense input can take considerably longer. One random dense frame took about 499 ms in simulation.

The desktop build of the same C++ classifier matched all 27,588 clean NumPy predictions across 9,990 MNIST, 2,007 USPS and 1,797 UCI inputs per model. This checks implementation agreement. The equal-source clean accuracies were 87.48% for Alpha and 88.25% for Beta. The Python benchmarks averaged 71.26% and 72.45% across 14 distortions, respectively. These figures do not predict performance on a particular sensor. The C++ implementation uses 32-bit floats, so borderline inputs could differ from NumPy.

## Implementation and checks

Each model has a 57-byte ASCII seed plus a C string terminator in flash. Unsigned 64-bit integer powers reproduce NumPy wraparound on this target. The two models share four distinct gradient fields. The code computes only the needed Fourier terms using fixed trigonometric tables in flash and column sums in SRAM. The 154-byte count refers to one Python expression with its import and excludes its runtime.

For the regular Arduino IDE workflow only the PixelDigits folder is needed. The repository includes simulator output and developer tools. Run uno.sh to build the HEX file without a bootloader. The source repository uses generate.py from the project root to regenerate the tables and example inputs. Run verify.py inside arduino after the repository test suite has prepared the reference arrays. The checked-in tables and sample file let the sketch run without these datasets.

To reproduce the simulation on Linux with the Arduino AVR core, avr-gcc, avr-libc and libsimavr-dev installed, run from the folder containing uno.sh. Set ARDUINO_AVR to the core package directory if necessary.

```sh
bash uno.sh
cc -O2 -I/usr/include/simavr simulate.c -lsimavr -o /tmp/pixel-sim
/tmp/pixel-sim /tmp/pixel-uno/PixelDigits.elf < samples.raw
```
