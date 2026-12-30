#pragma once
#include <math.h>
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
// One shared workspace for all models. The caller owns the input frame.
// Models Alpha, Beta and Gamma use 57 measurements from three waves down the page. Delta uses 96 from four.
static float feature[96];
static float part[16][2];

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

// Project a single field into the spatial frequency bins we need, 10 of them for three rows and 16 for four.
// Transform one column at a time, so no full gradient or FFT buffer is needed.
static void project(const uint8_t *image, uint8_t kind, uint8_t rows) {
  memset(part,0,sizeof part);
  for (uint8_t c=0;c<28;c++) {
    float re[4]={}, im[4]={};
    for (uint8_t r=0;r<28;r++) {
      const uint8_t *p = image + 28*r + c;
      if (!*p) continue;
      const int16_t d = field(p,r,c,kind);
      if (!d) continue;
      const float v = (int32_t)*p * d;
      re[0] += v;
      for (uint8_t y=1;y<rows;y++) {
        re[y] += v * pgm_read_float(&yWave[y-1][r][0]);
        im[y] += v * pgm_read_float(&yWave[y-1][r][1]);
      }
    }
    const float factor = (c==0 || c==27) ? 1.0f : 2.0f;
    for (uint8_t x=0;x<4;x++) {
      const float cr = x ? factor * pgm_read_float(&xWave[x-1][c][0]) : factor;
      const float ci = x ? factor * pgm_read_float(&xWave[x-1][c][1]) : 0.0f;
      for (uint8_t y=0;y<(x==3 && rows==3 ? 1 : rows);y++) {
        const uint8_t bin = rows*x+y;
        part[bin][0] += re[y]*cr - im[y]*ci;
        part[bin][1] += re[y]*ci + im[y]*cr;
      }
    }
  }
}

static void extract(const uint8_t *image, uint8_t rows = 3) {
  const uint8_t count = rows==3 ? 57 : 96;
  memset(feature,0,sizeof feature);
  // d(d(X)) has six channels. Two are identical, as are the mixed partials.
  for (uint8_t kind=0;kind<4;kind++) {
    project(image,kind,rows);
    for (uint8_t ch=0;ch<6;ch++) {
      const uint8_t channelKind = ch<2 ? 0 : ch==2 ? 1 : ch==5 ? 3 : 2;
      if (channelKind!=kind) continue;
      const uint8_t a=ch/2, b=ch%2;
      for (uint8_t t=0;t<count;t++) {
        const uint8_t phase = (t%3)*a%3;
        const float cr = phase==0 ? 1.0f : -0.5f;
        const float ci = phase==0 ? 0.0f : phase==1 ? 0.866025404f : -0.866025404f;
        const float v=part[t/6][0]*cr - part[t/6][1]*ci;
        feature[t] += (b && t%6>=3) ? -v : v;
      }
    }
  }
}

// Models Gamma and Delta expect an upright digit. Slide each row sideways until the ink leans neither way and
// center it by weight, as photo/straighten.py does. This overwrites the frame, one row at a time.
static void straighten(uint8_t *image) {
  uint32_t total=0, sr=0, sc=0, srr=0, src=0;
  const uint8_t *p=image;
  for (uint8_t r=0;r<28;r++) {
    uint16_t row=0;
    uint32_t across=0;
    for (uint8_t c=0;c<28;c++) {
      const uint8_t v=*p++;
      row+=v;
      across+=(uint16_t)v*c;
    }
    total+=row; sc+=across;
    sr+=(uint32_t)row*r; srr+=(uint32_t)row*(uint16_t)(r*r); src+=across*r;
  }
  if (!total) return;
  const float y0=(float)sr/total, x0=(float)sc/total;
  const float spread=srr-y0*sr, lean=spread>0 ? (src-y0*sc)/spread : 0;
  const int16_t down=lround((y0-13.5f)*256);         // positions in steps of 1/256 pixel
  const int8_t m=down>>8;
  const uint8_t g=down;
  uint8_t out[28];
  for (uint8_t n=0;n<28;n++) {
    const uint8_t r=m<0 ? 27-n : n;                  // never overwrite a row that is still needed
    float to=(lean*(r-13.5f)+x0-13.5f)*256;
    to=to>7168 ? 7168 : to<-7168 ? -7168 : to;
    const int16_t side=lround(to);
    const int8_t k=side>>8;
    const uint8_t f=side;
    for (uint8_t c=0;c<28;c++) {
      uint32_t v=32768;
      for (uint8_t corner=0;corner<4;corner++) {
        const int8_t y=r+m+(corner>>1), x=c+k+(corner&1);
        if (y<0 || y>27 || x<0 || x>27) continue;
        const uint16_t wy=corner>>1 ? g : 256-g, wx=corner&1 ? f : 256-f;
        v+=(uint32_t)wy*wx*image[28*y+x];
      }
      out[c]=v>>16;
    }
    memcpy(image+28*r,out,28);
  }
}

// Delta's 96 measurements include the 57 of the other models, so Gamma can use the same pass (rows = 4).
static uint8_t predict(const char *seed, uint8_t count = 57, uint8_t rows = 3) {
  float score[10]={};
  for (uint8_t i=0;i<count;i++) {
    const uint8_t v=pgm_read_byte(seed+i);
    const float f=feature[count==57 && rows==4 ? i + i/18*6 : i];
    // Unsigned arithmetic wraps modulo 2^64. Interpret the bits as signed
    // when scoring, just like the int64 powers in the NumPy expression.
    uint64_t power=v;
    for (uint8_t k=1;k<11;k++) power*=v;
    for (uint8_t k=0;k<10;k++) {
      score[k] += f * (float)(int64_t)power;
      power*=v;
    }
  }
  uint8_t best=0;
  for (uint8_t k=1;k<10;k++) if (score[k]<score[best]) best=k;
  return best;
}
}
