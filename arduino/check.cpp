#include "PixelDigits/digits.h"
#include <stdio.h>
int main() {
  uint8_t frame[784];
  while (fread(frame,1,sizeof frame,stdin)==sizeof frame) {
    digits::extract(frame);
    putchar(digits::predict(alpha));
    putchar(digits::predict(beta));
    const int e=digits::predictEven(frame);
    digits::straighten(frame);
    digits::extract(frame,4);
    putchar(digits::predict(gamma_model,57,4));
    putchar(digits::predict(delta,96));
    putchar(e);
  }
}
