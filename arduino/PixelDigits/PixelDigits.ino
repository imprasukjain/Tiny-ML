#include <Arduino.h>
#include "digits.h"

static uint8_t frame[784];

static void classify() {
  const uint32_t start = micros();
  digits::extract(frame);
  const uint8_t a = digits::predict(alpha);
  const uint8_t b = digits::predict(beta);
  const uint32_t second = micros();
  const uint8_t e = digits::predictEven(frame);
  const uint32_t third = micros();
  digits::straighten(frame);  // changes the frame, so Gamma and Delta go last
  digits::extract(frame,4);
  const uint8_t c = digits::predict(gamma_model,57,4);
  const uint8_t d = digits::predict(delta,96);
  const uint32_t end = micros();
  Serial.print(F("Alpha=")); Serial.print(a);
  Serial.print(F(" Beta=")); Serial.print(b);
  Serial.print(F(" us=")); Serial.print(second - start);
  Serial.print(F(" Epsilon=")); Serial.print(e);
  Serial.print(F(" us=")); Serial.print(third - second);
  Serial.print(F(" Gamma=")); Serial.print(c);
  Serial.print(F(" Delta=")); Serial.print(d);
  Serial.print(F(" us=")); Serial.println(end - third);
}

void setup() {
  Serial.begin(115200);
#ifdef __AVR__
  memcpy_P(frame,example8,sizeof frame);
#else
  memcpy(frame,example8,sizeof frame);
#endif
  classify();  // MNIST 8 from Tiny-ML
  Serial.println(F("READY"));
}

void loop() {
  if (!Serial.available()) return;
  if (Serial.readBytes((char*)frame,sizeof frame) == sizeof frame) classify();
  else Serial.println(F("Incomplete frame"));
  Serial.println(F("READY"));
}
