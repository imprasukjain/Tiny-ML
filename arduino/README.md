# PixelDigits for Arduino Uno R3

Run Models Alpha, Beta, Gamma, Delta and Epsilon on a single prepared 28 × 28 digit. The Arduino sketch includes all five models, the straightening that Gamma and Delta need, the sizing that Epsilon needs, feature extraction and a startup test. No Python, NumPy or network connection is required on the board.

## Try the sketch

1. Extract the ZIP. Open PixelDigits/PixelDigits.ino in Arduino IDE with the Arduino AVR Boards package installed. Keep both header files alongside the sketch.
2. Select Arduino Uno (ATmega328P, 16 MHz), choose the board's serial port and upload.
3. Open Serial Monitor at 115200 baud. Reset the board to repeat the startup test. The built-in MNIST 8 should produce Alpha=8 Beta=9 with their time in microseconds, then Epsilon=8 with its own, then Gamma=2 Delta=8 with theirs, then READY. Beta and Gamma misread this particular 8.
4. To send all ten examples, close Serial Monitor and run the following commands on the connected computer with Python 3.8 or newer. Substitute your port for COM3.

```sh
python -m pip install pyserial
python send.py COM3 samples.raw
```

Opening the port normally resets the Uno. If it does not, press reset while the sender waits for the startup line. The ten frames are the first MNIST test example for each digit, ordered 0 to 9, from the MNIST database by LeCun, Cortes and Burges. We excluded these examples from the published MNIST comparison. They demonstrate operation and do not estimate accuracy. Alpha and Epsilon get nine of the ten right, Beta and Delta eight, and Gamma seven.

## Supply another input

After READY send exactly 784 binary bytes per image, row by row from top left, with values 0 for background to 255 for bright ink. Wait for READY before each frame. No header, newline, PNG or JPEG encoding. A one-second serial timeout discards an incomplete frame. The sender accepts any file with one or more such frames.

Center a single digit by ink mass and scale its ink bounding box to fit within 20 × 20 pixels, preserving aspect ratio. Capture, segmentation, resizing and centering must happen before the sketch receives the frame. To connect a sensor directly, fill frame with these pixels and call classify(). It straightens the frame in place for Gamma and Delta, so fill it again before the next call. If you only want Epsilon, call digits::predictEven(frame), which leaves the frame as it is. The models always pick a digit, including for blank or unrelated images. Gate invalid inputs separately.

## Measurements

The sketch was cross-compiled with avr-g++ 7.3.0 and Arduino AVR core 1.8.8 with size optimization and link-time optimization. The simulator was simavr 1.6 configured as an ATmega328P at 16 MHz. Physical hardware, power draw, attached sensors and a real serial connection have not been tested. Different toolchains may change memory use and timing.

| Resource | Measurement |
| --- | ---: |
| Firmware flash including the demo, five models and serial code | 13,572 B of 32,256 |
| Static SRAM including serial buffers | 1,681 B of 2,048 |
| Maximum stack observed on startup and 317 frames | 222 B |
| Remaining SRAM at that observation | 145 B |
| Alpha and Beta together, mean of ten examples | 236.8 ms, from 198.8 to 259.0 |
| Gamma and Delta with straightening, mean of ten examples | 389.0 ms, from 317.8 to 431.3 |
| Epsilon with sizing, mean of ten examples | 778.3 ms, from 674.1 to 848.1 |

With the same tools, the sketch with only Alpha and Beta took 7,548 B of flash and 1,280 B of static SRAM. Gamma and Delta brought it to 9,580 B and 1,484 B. Epsilon adds 3,992 B of flash and 197 B of SRAM, mostly for five rows of the resized digit.

Flash is .text plus .data. Static SRAM is .data plus .bss. The stack observation is a sample, not a worst-case guarantee. The 784-byte frame, 384-byte feature array and 128-byte intermediate array are included in static SRAM. Alpha and Beta share one set of features. Gamma and Delta share a second one, from the straightened digit. Epsilon fills the same array twice, for its first 96 measurements and then the other 24, because all 120 at once would leave too little memory. Timings exclude the serial transfer, startup and input preparation. Dark pixels are skipped, so a dense input can take considerably longer. One random dense frame took 493 ms for Alpha and Beta, 716 ms for Gamma and Delta and 887 ms for Epsilon in simulation.

The desktop build of the same C++ code was compared with NumPy on 26,602 digits: 11,317 pen on paper, 9,990 MNIST, 3,498 from a tablet and 1,797 UCI. Alpha and Beta matched on all of them, Gamma on all but 9, Delta on all but 5 and Epsilon on all but 4. The sketch straightens and resizes into whole bytes to save memory, so a few of the closest calls go the other way. In the simulator, 307 frames gave exactly the answers of the desktop build: 200 random pen digits, 100 from the tablet, and seven odd ones, such as a blank frame, a full one and random noise.

On the cleaned-up pen digits, this code reads 86.29% correctly with Alpha, 80.81% with Beta, 90.72% with Gamma, 93.18% with Delta and 95.03% with Epsilon. The [photo clean-up](../photo/README.md) runs on a computer, not on the board. With digits that were only scaled and centered, Epsilon gets 92.4% and Delta 90.0%. These figures do not predict performance on a particular sensor.

## Implementation and checks

Alpha, Beta and Gamma each have a 57-byte ASCII seed in flash, Delta has 96 bytes and Epsilon 120, plus a C string terminator. Unsigned 64-bit integer powers reproduce NumPy wraparound on this target. All models use the same four distinct gradient fields. Straightening moves one row at a time, so it needs 28 bytes and not a second frame. Epsilon's resized digit is never stored. Its rows are made when they are needed, and five of them are kept. The code computes only the needed Fourier terms using fixed trigonometric tables in flash and column sums in SRAM. The 154, 189 and 213-byte counts refer to one Python expression with its import and exclude its runtime.

For the regular Arduino IDE workflow only the PixelDigits folder is needed. The repository includes simulator output and developer tools. Run uno.sh to build the HEX file without a bootloader. The source repository uses generate.py from the project root to regenerate the tables and example inputs. Run verify.py inside arduino after the repository test suite has prepared the reference arrays. The checked-in tables and sample file let the sketch run without these datasets.

To reproduce the simulation on Linux with the Arduino AVR core, avr-gcc, avr-libc and libsimavr-dev installed, run from the folder containing uno.sh. Set ARDUINO_AVR to the core package directory if necessary.

```sh
bash uno.sh
cc -O2 -I/usr/include/simavr simulate.c -lsimavr -o /tmp/pixel-sim
/tmp/pixel-sim /tmp/pixel-uno/PixelDigits.elf < samples.raw
```
