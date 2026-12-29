#!/bin/bash
# Run in the arduino directory. Use Arduino AVR Boards and avr-gcc.
set -eu
avr=${ARDUINO_AVR:-/usr/share/arduino/hardware/arduino/avr}
core=$avr/cores/arduino
out=${OUT:-/tmp/pixel-uno}
mkdir -p "$out"
flags=(-mmcu=atmega328p -DF_CPU=16000000UL -DARDUINO=10819 -DARDUINO_AVR_UNO -DARDUINO_ARCH_AVR -I"$core" -I"$avr/variants/standard" -Os -ffunction-sections -fdata-sections -flto)
objs=()
for src in "$core"/{wiring.c,hooks.c,main.cpp,HardwareSerial.cpp,HardwareSerial0.cpp,Print.cpp,Stream.cpp,abi.cpp} PixelDigits/PixelDigits.ino; do
  obj="$out/$(basename "$src").o"
  if [[ $src == *.c ]]; then
    avr-gcc -std=gnu11 "${flags[@]}" -c "$src" -o "$obj"
  else
    avr-g++ -x c++ -std=gnu++11 -fno-exceptions -fno-threadsafe-statics "${flags[@]}" -c "$src" -o "$obj"
  fi
  objs+=("$obj")
done
avr-g++ "${flags[@]}" -Wl,--gc-sections "${objs[@]}" -lm -o "$out/PixelDigits.elf"
avr-size "$out/PixelDigits.elf"
avr-objcopy -O ihex -R .eeprom "$out/PixelDigits.elf" "$out/PixelDigits.hex"
