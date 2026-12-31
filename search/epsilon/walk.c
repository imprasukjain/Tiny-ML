/* Annealing on the real loss, with a quadratic model choosing the steps.
 *
 * Each round redraws a few characters from the quadratic model at the current heat, then scores the new string on
 * all n digits and corrects for whatever the model got wrong. So the model only decides what is worth trying.
 *
 * x        len rows of n measurements, digits sorted by class; first[d] is where class d begins
 * table    chars rows of ten weights, one row per character
 * E(w) = slope . (w - origin) + (w - origin)' bend (w - origin) / 2   approximates the loss near origin
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define BLOCK 1024

static inline uint32_t rnd(uint64_t *s) { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; return (uint32_t)(*s >> 24); }
static inline double uni(uint64_t *s) { return (rnd(s) & 0xffffff) / 16777216.0; }

static double loss_of(int n, const int *first, const float *restrict q, float ramp) {
  double sum = 0;
  float up = .5f / ramp;
  for (int d = 0; d < 10; d++)
    for (int a = first[d]; a < first[d + 1]; a += BLOCK) {
      int m = first[d + 1] - a < BLOCK ? first[d + 1] - a : BLOCK;
      float low[BLOCK], part = 0;
      for (int i = 0; i < m; i++) low[i] = 1e30f;
      for (int j = 0; j < 10; j++) if (j != d) { const float *r = q + (size_t)j * n + a; for (int i = 0; i < m; i++) low[i] = r[i] < low[i] ? r[i] : low[i]; }
      const float *t = q + (size_t)d * n + a;
      for (int i = 0; i < m; i++) { float c = .5f - (low[i] - t[i]) * up; c = c < 0 ? 0 : c; part += c > 1 ? 1 : c; }
      sum += part;
    }
  return sum / n;
}
void score(int len, int n, const float *x, const float *table, const int *choice, float *q) {
  memset(q, 0, sizeof(float) * 10 * n);
  for (int k = 0; k < len; k++) for (int j = 0; j < 10; j++) { float w = table[choice[k] * 10 + j]; const float *r = x + (size_t)k * n; float *o = q + (size_t)j * n; for (int i = 0; i < n; i++) o[i] += w * r[i]; }
}
double real(int n, const int *first, const float *q, double ramp) { return loss_of(n, first, q, (float)ramp); }

/* stats: rounds with a change, accepted, lowest loss. Returns the loss at the end. */
double walk(int len, int chars, int n, const float *x, const int *first, const float *table, const float *bend, const float *slope,
            const float *origin, int *choice, int *best, double ramp, int rounds, int most, double hot, double cold, uint64_t seed, double *stats) {
  int dim = 10 * len; uint64_t s = seed * 2654435761ULL + 88172645463325252ULL; for (int i = 0; i < 20; i++) rnd(&s);
  float *q = aligned_alloc(64, sizeof(float) * 10 * n + 64), *r = aligned_alloc(64, sizeof(float) * 10 * n + 64), *grad = malloc(4 * dim), *keep = malloc(4 * dim);
  float *own = malloc(4 * len * chars), *turned = malloc(40 * chars), *energy = malloc(4 * chars), *chance = malloc(4 * chars); int *was = malloc(4 * len);
  for (int j = 0; j < 10; j++) for (int c = 0; c < chars; c++) turned[j * chars + c] = table[c * 10 + j];
  for (int k = 0; k < len; k++) for (int c = 0; c < chars; c++) { double t = 0; for (int i = 0; i < 10; i++) for (int j = 0; j < 10; j++) t += table[c * 10 + i] * bend[(size_t)(10 * k + i) * dim + 10 * k + j] * table[c * 10 + j]; own[k * chars + c] = (float)(t / 2); }
  for (int i = 0; i < dim; i++) { double t = slope[i]; for (int k = 0; k < len; k++) for (int j = 0; j < 10; j++) t += bend[(size_t)i * dim + 10 * k + j] * (table[choice[k] * 10 + j] - origin[10 * k + j]); grad[i] = (float)t; }
  score(len, n, x, table, choice, q);
  double now = loss_of(n, first, q, (float)ramp), low = stats[2]; long tried = 0, taken = 0;
  for (int round = 0; round < rounds; round++) {
    double heat = hot * pow(cold / hot, rounds > 1 ? (double)round / (rounds - 1) : 1), model = 0;
    int steps = 1 + (int)(uni(&s) * uni(&s) * most), changed = 0;
    memcpy(was, choice, 4 * len); memcpy(keep, grad, 4 * dim);
    for (int step = 0; step < steps; step++) {
      int k = rnd(&s) % len, old = choice[k], pick = 0;
      memcpy(energy, own + k * chars, 4 * chars);
      for (int i = 0; i < 10; i++) { float t = grad[10 * k + i]; for (int j = 0; j < 10; j++) t -= bend[(size_t)(10 * k + i) * dim + 10 * k + j] * table[old * 10 + j]; for (int c = 0; c < chars; c++) energy[c] += t * turned[i * chars + c]; }
      float floor = energy[0]; for (int c = 1; c < chars; c++) floor = energy[c] < floor ? energy[c] : floor;
      double sum = 0; for (int c = 0; c < chars; c++) { float v = (energy[c] - floor) / (float)heat; chance[c] = v < 30 ? expf(-v) : 0; sum += chance[c]; }
      double u = uni(&s) * sum; for (pick = 0; pick < chars - 1 && (u -= chance[pick]) > 0; pick++) {}
      if (pick == old) continue;
      model += energy[pick] - energy[old]; choice[k] = pick; changed = 1;
      for (int j = 0; j < 10; j++) { float d = table[pick * 10 + j] - table[old * 10 + j]; const float *row = bend + (size_t)(10 * k + j) * dim; for (int i = 0; i < dim; i++) grad[i] += d * row[i]; }
    }
    if (!changed) continue;
    int moved[64], count = 0; for (int k = 0; k < len; k++) if (choice[k] != was[k] && count < 64) moved[count++] = k;
    if (!count) continue;
    tried++;
    for (int j = 0; j < 10; j++) {
      const float *a = q + (size_t)j * n; float *o = r + (size_t)j * n;
      for (int m = 0; m < count; m++) { float d = table[choice[moved[m]] * 10 + j] - table[was[moved[m]] * 10 + j]; const float *v = x + (size_t)moved[m] * n; if (m == 0) for (int i = 0; i < n; i++) o[i] = a[i] + d * v[i]; else for (int i = 0; i < n; i++) o[i] += d * v[i]; }
    }
    double next = loss_of(n, first, r, (float)ramp);
    if (uni(&s) < exp(-((next - now) - model) / heat)) { float *t = q; q = r; r = t; now = next; taken++; if (now < low - 1e-7) { low = now; memcpy(best, choice, 4 * len); } }
    else { memcpy(choice, was, 4 * len); memcpy(grad, keep, 4 * dim); }
  }
  stats[0] = tried; stats[1] = taken; stats[2] = low;
  free(q); free(r); free(grad); free(keep); free(own); free(turned); free(energy); free(chance); free(was); return now;
}
