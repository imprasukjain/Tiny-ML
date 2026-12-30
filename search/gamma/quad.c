/* Annealing on a quadratic model of the loss.
 *
 *   E(w) = slope . (w - origin) + (w - origin)' bend (w - origin) / 2
 *
 * w holds ten weights for each of len positions, and each group of ten must be one row of the table: the ten
 * weights that one character stands for. A step picks a position and draws its new character from all of them at
 * once, the better ones more often. That costs about a microsecond, so whole groups of characters can be
 * rewritten together before the real loss is checked once.
 *
 * choice   the current character of each position, replaced by the best found
 * loose    the positions that may change
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rnd(uint64_t *s) {
  *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17;
  return (uint32_t)(*s >> 24);
}

void quad(int len, int chars, const float *table, const float *bend, const float *slope, const float *origin,
          int *choice, const int *loose, int count, int sweeps, double hot, double cold, uint64_t seed) {
  int n = 10 * len;
  uint64_t s = seed * 2654435761ULL + 88172645463325252ULL;
  for (int i = 0; i < 20; i++) rnd(&s);
  float *grad = malloc(sizeof(float) * n), *own = malloc(sizeof(float) * len * chars);
  float *turned = malloc(sizeof(float) * 10 * chars), *energy = malloc(sizeof(float) * chars);
  float *chance = malloc(sizeof(float) * chars);
  int *best = malloc(sizeof(int) * len);
  for (int j = 0; j < 10; j++)
    for (int c = 0; c < chars; c++) turned[j * chars + c] = table[c * 10 + j];
  for (int k = 0; k < len; k++)                      /* what each character costs at each position by itself */
    for (int c = 0; c < chars; c++) {
      double t = 0;
      for (int i = 0; i < 10; i++)
        for (int j = 0; j < 10; j++)
          t += table[c * 10 + i] * bend[(size_t)(10 * k + i) * n + 10 * k + j] * table[c * 10 + j];
      own[k * chars + c] = (float)(t / 2);
    }
  for (int i = 0; i < n; i++) {
    double t = slope[i];
    for (int k = 0; k < len; k++)
      for (int j = 0; j < 10; j++) t += bend[(size_t)i * n + 10 * k + j] * (table[choice[k] * 10 + j] - origin[10 * k + j]);
    grad[i] = (float)t;
  }
  double now = 0, low = 0;
  memcpy(best, choice, sizeof(int) * len);
  for (int sweep = 0; sweep < sweeps; sweep++) {
    double u = sweeps > 1 ? (double)sweep / (sweeps - 1) : 1, heat = hot * pow(cold / hot, u);
    for (int step = 0; step < count; step++) {
      int k = loose[rnd(&s) % count], old = choice[k], pick = 0;
      memcpy(energy, own + k * chars, sizeof(float) * chars);
      for (int i = 0; i < 10; i++) {
        float t = grad[10 * k + i];
        for (int j = 0; j < 10; j++) t -= bend[(size_t)(10 * k + i) * n + 10 * k + j] * table[old * 10 + j];
        for (int c = 0; c < chars; c++) energy[c] += t * turned[i * chars + c];
      }
      for (int c = 1; c < chars; c++)
        if (energy[c] < energy[pick]) pick = c;
      if (u <= .97) {                                /* the last sweeps are greedy */
        float floor = energy[pick];
        double sum = 0;
        for (int c = 0; c < chars; c++) {
          float v = (energy[c] - floor) / (float)heat;
          sum += chance[c] = v < 30 ? expf(-v) : 0;
        }
        double r = (rnd(&s) & 0xffffff) / 16777216.0 * sum;
        for (pick = 0; pick < chars - 1 && (r -= chance[pick]) > 0; pick++) {}
      }
      if (pick == old) continue;
      now += energy[pick] - energy[old];
      choice[k] = pick;
      for (int j = 0; j < 10; j++) {
        float d = table[pick * 10 + j] - table[old * 10 + j];
        const float *row = bend + (size_t)(10 * k + j) * n;
        for (int i = 0; i < n; i++) grad[i] += d * row[i];
      }
      if (now < low - 1e-9) { low = now; memcpy(best, choice, sizeof(int) * len); }
    }
  }
  memcpy(choice, best, sizeof(int) * len);
  free(grad); free(own); free(turned); free(energy); free(chance); free(best);
}
