#include <Arduino.h>
#include "digits.h"

static uint8_t frame[784];

static void classify() {
  const uint32_t start = micros();
  digits::extract(frame);
  const uint8_t a = digits::predict(alpha);
  const uint8_t b = digits::predict(beta);
  const uint32_t elapsed = micros() - start;
  Serial.print(F("Alpha=")); Serial.print(a);
  Serial.print(F(" Beta=")); Serial.print(b);
  Serial.print(F(" us=")); Serial.println(elapsed);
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
