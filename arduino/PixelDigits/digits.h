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
// Epsilon uses 120, and takes the last 24 in a second pass to save memory.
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

// Combine one gradient field into the measurements.
// d(d(X)) has six channels. Two are identical, as are the mixed partials.
static void collect(uint8_t kind, uint8_t count) {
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

static void extract(const uint8_t *image, uint8_t rows = 3) {
  memset(feature,0,sizeof feature);
  for (uint8_t kind=0;kind<4;kind++) {
    project(image,kind,rows);
    collect(kind,rows==3 ? 57 : 96);
  }
}

// Where the ink is and how far it spreads. `dark` is the background level, which doesn't count as ink.
struct Shape {
  uint32_t total;
  float y0, x0, tall, wide, both;                    // spreads are variances times total
};
static Shape shape(const uint8_t *p, uint8_t dark = 0) {
  uint32_t total=0, sr=0, sc=0, srr=0, src=0, scc=0;
  for (uint8_t r=0;r<28;r++) {
    uint16_t row=0;
    uint32_t across=0;
    for (uint8_t c=0;c<28;c++) {
      const uint8_t v=*p++-dark;
      const uint16_t vc=(uint16_t)v*c;
      row+=v;
      across+=vc;
      scc+=(uint32_t)vc*c;
    }
    total+=row; sc+=across;
    sr+=(uint32_t)row*r; srr+=(uint32_t)row*(uint16_t)(r*r); src+=across*r;
  }
  Shape s={total,0,0,0,0,0};
  if (!total) return s;
  s.y0=(float)sr/total; s.x0=(float)sc/total;
  s.tall=srr-s.y0*sr; s.wide=scc-s.x0*sc; s.both=src-s.y0*sc;
  return s;
}

// Read 28 pixels along a line that falls between two rows and between columns. v is the row in 256ths. u is the
// first column and step the distance to the next, in 65536ths. Every pixel blends its four neighbors into a byte.
static void __attribute__((noinline)) readRow(const uint8_t *image, int16_t v, int32_t u, int32_t step, uint8_t dark, uint8_t *out) {
  const int16_t y=v>>8;
  const uint8_t g=v;
  const uint8_t *top=y>=0 && y<28 ? image+28*y : 0, *low=y>=-1 && y<27 ? image+28*(y+1) : 0;
  int16_t at=-1000;
  uint16_t left=0, right=0;                          // two neighboring columns, already blended down the page
  for (uint8_t c=0;c<28;c++,u+=step) {
    const int16_t x=u>>16;
    while (at!=x) {
      at=x>at+2 ? x-1 : at+1;                        // the line only moves to the right
      left=right;
      right=0;
      const int16_t n=at+1;
      if (n<0 || n>27) continue;
      if (top) right=(uint16_t)(256-g)*(uint8_t)(top[n]-dark);
      if (low) right+=(uint16_t)g*(uint8_t)(low[n]-dark);
    }
    const uint8_t f=u>>8;
    out[c]=left || right ? ((uint32_t)left*(256-f)+(uint32_t)right*f+32768)>>16 : 0;
  }
}

// Models Gamma and Delta expect an upright digit. Slide each row sideways until the ink leans neither way and
// center it by weight, as photo/straighten.py does. This overwrites the frame, one row at a time.
static void straighten(uint8_t *image) {
  const Shape s=shape(image);
  if (!s.total) return;
  const float lean=s.tall>0 ? s.both/s.tall : 0;
  const int16_t down=lround((s.y0-13.5f)*256);       // positions in steps of 1/256 pixel
  uint8_t out[28];
  for (uint8_t n=0;n<28;n++) {
    const uint8_t r=down<0 ? 27-n : n;               // never overwrite a row that is still needed
    float to=(lean*(r-13.5f)+s.x0-13.5f)*256;
    to=to>7168 ? 7168 : to<-7168 ? -7168 : to;
    const int16_t side=lround(to);
    readRow(image,256*r+down,(int32_t)side*256,65536,0,out);
    memcpy(image+28*r,out,28);
  }
}

// Model Epsilon expects the digit upright, at a similar height and width, and shifted to an average of zero, as in
// photo/normalize.py. There is no room for a second picture, so its rows are made when they are needed.
static struct {
  float fy, fx, lean, y0, x0, mean;
  uint8_t dark;
  uint8_t row[5][28];                                // the row being measured is the middle one
  float wave[4][2];
} even;

static float limit(float v, float low, float high) { return v<low ? low : v>high ? high : v; }

static void __attribute__((noinline)) makeRow(const uint8_t *image, uint8_t r) {
  const float down=even.fy*(r-13.5f);
  const int16_t v=lround((down+even.y0)*256);
  const int32_t u=lround(limit(even.lean*down+even.x0-13.5f*even.fx,-90,90)*65536)+128;
  readRow(image,v,u,lround(even.fx*65536),even.dark,even.row[4]);
}

static void __attribute__((noinline)) measureShape(const uint8_t *image) {
  even.dark=255;
  for (uint16_t i=0;i<784;i++) if (image[i]<even.dark) even.dark=image[i];
  const Shape s=shape(image,even.dark);
  const float n=s.total ? s.total : 1;
  even.lean=s.tall>0 ? s.both/s.tall : 0;
  even.y0=s.y0; even.x0=s.x0;
  const float left=(s.wide-even.lean*s.both)/n;
  const float tall=sqrtf(s.tall>0 ? s.tall/n : 0)/5.8f, wide=sqrtf(left>.05f ? left : .05f)/4.6f;
  const float half=sqrtf(wide);
  even.fx=limit(half*sqrtf(half)*sqrtf(sqrtf(tall)),.35f,2.2f);
  even.fy=limit(tall,.5f,1.8f);
  uint32_t sum=0;
  for (uint8_t r=0;r<28;r++) {
    makeRow(image,r);
    for (uint8_t c=0;c<28;c++) sum+=even.row[4][c];
  }
  even.mean=sum/784.0f;
}

// Like project(image,kind,4), for waves `first` up to `last` across the page and rows made on the way.
static void __attribute__((noinline)) projectEven(const uint8_t *image, uint8_t kind, uint8_t first, uint8_t last) {
  memset(part,0,sizeof part);
  makeRow(image,0);
  memcpy(even.row[3],even.row[4],28);
  makeRow(image,1);
  for (uint8_t r=0;r<28;r++) {
    memmove(even.row[0],even.row[1],4*28);
    if (r<26) makeRow(image,r+2);
    memset(even.wave,0,sizeof even.wave);
    bool any=false;
    for (uint8_t c=0;c<28;c++) {
      const uint8_t *p=even.row[2]+c;
      const int16_t d=field(p,r,c,kind);
      if (!d) continue;
      any=true;
      float v=(*p-even.mean)*d;
      if (c!=0 && c!=27) v*=2;
      for (uint8_t x=first;x<last;x++) {
        float *w=even.wave[x-first];
        if (!x) { w[0]+=v; continue; }
        w[0]+=v*pgm_read_float(&xWave[x-1][c][0]);
        w[1]+=v*pgm_read_float(&xWave[x-1][c][1]);
      }
    }
    if (!any) continue;
    for (uint8_t x=0;x<last-first;x++) {
      const float re=even.wave[x][0], im=even.wave[x][1];
      float (*bin)[2]=part+4*x;
      bin[0][0]+=re;
      bin[0][1]+=im;
      for (uint8_t y=1;y<4;y++) {
        const float cr=pgm_read_float(&yWave[y-1][r][0]), ci=pgm_read_float(&yWave[y-1][r][1]);
        bin[y][0]+=re*cr-im*ci;
        bin[y][1]+=re*ci+im*cr;
      }
    }
  }
}

// Add count characters times their measurements to the ten scores.
// Delta's 96 measurements include the 57 of the other models, so Gamma can use the same pass (rows = 4).
static void weigh(const char *seed, uint8_t count, uint8_t rows, float *score) {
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
}

static uint8_t lowest(const float *score) {
  uint8_t best=0;
  for (uint8_t k=1;k<10;k++) if (score[k]<score[best]) best=k;
  return best;
}

static uint8_t predict(const char *seed, uint8_t count = 57, uint8_t rows = 3) {
  float score[10]={};
  weigh(seed,count,rows,score);
  return lowest(score);
}

// Model Epsilon from the prepared picture, which stays as it is.
static uint8_t predictEven(const uint8_t *image) {
  float score[10]={};
  measureShape(image);
  for (uint8_t pass=0;pass<2;pass++) {
    const uint8_t count=pass ? 24 : 96;
    memset(feature,0,sizeof feature);
    for (uint8_t kind=0;kind<4;kind++) {
      projectEven(image,kind,pass ? 4 : 0,pass ? 5 : 4);
      collect(kind,count);
    }
    weigh(pass ? epsilon+96 : epsilon,count,4,score);
  }
  return lowest(score);
}
}
