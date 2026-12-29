#pragma once
#include <stdint.h>
#include <string.h>
#ifdef __AVR__
#include <avr/pgmspace.h>
#else
#define PROGMEM
#define pgm_read_float(p) (*(p))
#define pgm_read_byte(p) (*(p))
#endif
#include "tables.h"

namespace digits {
// One shared workspace for both models. The caller owns the input frame.
static float feature[57];
static float part[10][2];

// Twice the first difference, using one-sided gradients at the edges.
static int16_t diff(const uint8_t *p, int8_t step, uint8_t pos) {
  if (pos == 0) return 2 * (p[step] - p[0]);
  if (pos == 27) return 2 * (p[0] - p[-step]);
  return p[step] - p[-step];
}

// Four times the second difference. The common scale cancels in argmin.
static int16_t field(const uint8_t *p, uint8_t r, uint8_t c, uint8_t kind) {
  if (kind == 0) return 2 * (diff(p,1,c) - diff(p,28,r));
  const int8_t step = kind == 3 ? 1 : 28;
  const uint8_t pos = kind == 3 ? c : r;
  const int8_t inner = kind == 1 ? 28 : 1;
  const uint8_t j = kind == 1 ? r : c;
  const int8_t plus = pos != 27, minus = pos != 0;
  const int16_t hi = diff(p + plus*step, inner, j + (kind == 2 ? 0 : plus));
  const int16_t lo = diff(p - minus*step, inner, j - (kind == 2 ? 0 : minus));
  return (hi - lo) * (plus && minus ? 1 : 2);
}

// Project a single field into the ten spatial frequency bins we need.
// Transform one column at a time, so no full gradient or FFT buffer is needed.
static void project(const uint8_t *image, uint8_t kind) {
  memset(part,0,sizeof part);
  for (uint8_t c=0;c<28;c++) {
    float re[3]={}, im[3]={};
    for (uint8_t r=0;r<28;r++) {
      const uint8_t *p = image + 28*r + c;
      if (!*p) continue;
      const int16_t d = field(p,r,c,kind);
      if (!d) continue;
      const float v = (int32_t)*p * d;
      re[0] += v;
      for (uint8_t y=1;y<3;y++) {
        re[y] += v * pgm_read_float(&yWave[y-1][r][0]);
        im[y] += v * pgm_read_float(&yWave[y-1][r][1]);
      }
    }
    const float factor = (c==0 || c==27) ? 1.0f : 2.0f;
    for (uint8_t x=0;x<4;x++) {
      const float cr = x ? factor * pgm_read_float(&xWave[x-1][c][0]) : factor;
      const float ci = x ? factor * pgm_read_float(&xWave[x-1][c][1]) : 0.0f;
      for (uint8_t y=0;y<(x==3 ? 1 : 3);y++) {
        const uint8_t bin = 3*x+y;
        part[bin][0] += re[y]*cr - im[y]*ci;
        part[bin][1] += re[y]*ci + im[y]*cr;
      }
    }
  }
}

static void extract(const uint8_t *image) {
  memset(feature,0,sizeof feature);
  // d(d(X)) has six channels. Two are identical, as are the mixed partials.
  for (uint8_t kind=0;kind<4;kind++) {
    project(image,kind);
    for (uint8_t ch=0;ch<6;ch++) {
      const uint8_t channelKind = ch<2 ? 0 : ch==2 ? 1 : ch==5 ? 3 : 2;
      if (channelKind!=kind) continue;
      const uint8_t a=ch/2, b=ch%2;
      for (uint8_t t=0;t<57;t++) {
        const uint8_t phase = (t%3)*a%3;
        const float cr = phase==0 ? 1.0f : -0.5f;
        const float ci = phase==0 ? 0.0f : phase==1 ? 0.866025404f : -0.866025404f;
        const float v=part[t/6][0]*cr - part[t/6][1]*ci;
        feature[t] += (b && t%6>=3) ? -v : v;
      }
    }
  }
}

static uint8_t predict(const char *seed) {
  float score[10]={};
  for (uint8_t i=0;i<57;i++) {
    const uint8_t v=pgm_read_byte(seed+i);
    // Unsigned arithmetic wraps modulo 2^64. Interpret the bits as signed
    // when scoring, just like the int64 powers in the NumPy expression.
    uint64_t power=v;
    for (uint8_t k=1;k<11;k++) power*=v;
    for (uint8_t k=0;k<10;k++) {
      score[k] += feature[i] * (float)(int64_t)power;
      power*=v;
    }
  }
  uint8_t best=0;
  for (uint8_t k=1;k<10;k++) if (score[k]<score[best]) best=k;
  return best;
}
}
