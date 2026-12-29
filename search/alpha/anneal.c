/* Simulated annealing over 57 printable characters.
 *
 * usage: anneal DATA SECONDS SEED T_START T_END START [POOL]
 *
 * DATA is written by merge.py: for each digit, its feature vectors and weights.
 * START is the 57-character string to begin from. POOL is an optional file of
 * strings, one per line: with it, nearly all proposals reuse a character that
 * some string in the pool already has at that position. That is how several
 * good strings are merged into one.
 *
 * A move changes one character, which replaces ten weights at once. The loss of
 * a digit is a ramp on its margin (best wrong score minus true score): 1 when
 * clearly wrong, 0 when clearly right, linear in between.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { LEN = 57, DIGITS = 10, BLOCK = 256 };
enum { SCALE = 4000, RAMP = 300 };       /* typical feature length, and half the ramp width, in int16 units */

static int rows, first[DIGITS + 1];      /* samples are sorted by their true digit */
static int16_t *feature, *score;         /* [LEN][rows] and [DIGITS][rows] */
static int16_t *importance;
static double total, table[128][DIGITS]; /* the ten weights each character stands for, from -1 to 1 */
static uint64_t state;

static uint32_t rnd(void) {
  state ^= state << 13; state ^= state >> 7; state ^= state << 17;
  return state >> 16;
}
static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}
static int usable(int c) { return c >= 32 && c < 127 && c != '"' && c != '\\'; }
static int16_t fixed(double x) {         /* -2..2 as half-scale Q15 */
  x *= 16384;
  return x > 32767 ? 32767 : x < -32768 ? -32768 : (int16_t)lrint(x);
}
static inline int16_t scaled(int16_t a, int16_t b) { return (int16_t)(((int32_t)a * b + 0x4000) >> 15); }

/* Loss of the current string if the weights at position k changed by delta. */
static double loss(int k, const double *delta) {
  const int16_t *f = feature + (size_t)k * rows;
  double sum = 0;
  for (int y = 0; y < DIGITS; y++) {
    int16_t d[DIGITS];
    for (int j = 0; j < DIGITS; j++) d[j] = fixed(delta[j]);
    for (int at = first[y]; at < first[y + 1]; at += BLOCK) {
      int n = first[y + 1] - at < BLOCK ? first[y + 1] - at : BLOCK;
      int16_t margin[BLOCK];
      for (int i = 0; i < n; i++) margin[i] = 32767;
      for (int j = 0; j < DIGITS; j++) {
        if (j == y) continue;
        const int16_t *s = score + (size_t)j * rows + at, *g = f + at, dj = d[j];
        for (int i = 0; i < n; i++) {
          int16_t v = (int16_t)(s[i] + scaled(dj, g[i]));
          margin[i] = v < margin[i] ? v : margin[i];
        }
      }
      const int16_t *s = score + (size_t)y * rows + at, *g = f + at, dy = d[y];
      const int16_t *w = importance + at;
      int32_t part = 0;
      for (int i = 0; i < n; i++) {
        int16_t r = (int16_t)(s[i] + scaled(dy, g[i]));
        r = (int16_t)(RAMP - (int16_t)(margin[i] - r));
        r = r < 0 ? 0 : r;
        margin[i] = r > 2 * RAMP ? 2 * RAMP : r;
      }
      for (int i = 0; i < n; i++) part += (int32_t)margin[i] * w[i];
      sum += part;
    }
  }
  return sum / (2.0 * RAMP * total);
}
static void apply(int k, const double *delta) {
  const int16_t *f = feature + (size_t)k * rows;
  for (int j = 0; j < DIGITS; j++) {
    int16_t *s = score + (size_t)j * rows, d = fixed(delta[j]);
    for (int i = 0; i < rows; i++) s[i] = (int16_t)(s[i] + scaled(d, f[i]));
  }
}
static void rebuild(const char *w) {     /* recompute every score, clearing rounding drift */
  double *t = calloc(rows, sizeof *t);
  for (int j = 0; j < DIGITS; j++) {
    memset(t, 0, rows * sizeof *t);
    for (int k = 0; k < LEN; k++) {
      double c = table[(int)w[k]][j] / 2;
      const int16_t *f = feature + (size_t)k * rows;
      for (int i = 0; i < rows; i++) t[i] += c * f[i];
    }
    for (int i = 0; i < rows; i++) score[(size_t)j * rows + i] = (int16_t)lrint(t[i]);
  }
  free(t);
}
static void change(double *delta, int from, int to) {
  for (int j = 0; j < DIGITS; j++) delta[j] = table[to][j] - table[from][j];
}

static void load(const char *path) {
  FILE *f = fopen(path, "rb");
  int32_t head[DIGITS + 2];
  if (!f || fread(head, 4, DIGITS + 2, f) != DIGITS + 2) exit(1);
  rows = head[0];
  for (int j = 0; j <= DIGITS; j++) first[j] = head[1 + j];
  float *x = malloc((size_t)rows * LEN * 4), *w = malloc((size_t)rows * 4);
  if (fread(x, 4, (size_t)rows * LEN, f) != (size_t)rows * LEN || fread(w, 4, rows, f) != (size_t)rows) exit(1);
  fclose(f);
  feature = malloc((size_t)rows * LEN * 2);
  score = malloc((size_t)rows * DIGITS * 2);
  importance = malloc((size_t)rows * 2);
  double squares = 0, top = 0;
  for (size_t i = 0; i < (size_t)rows * LEN; i++) squares += (double)x[i] * x[i];
  for (int i = 0; i < rows; i++) top = w[i] > top ? w[i] : top;
  double unit = SCALE / sqrt(squares / rows);
  for (int i = 0; i < rows; i++) {
    double reach = 0;                    /* the largest score this sample could get; margins must fit int16 */
    for (int k = 0; k < LEN; k++) reach += fabs(x[(size_t)k * rows + i]) * unit / 2;
    double shrink = reach > 16000 ? 16000 / reach : 1;
    for (int k = 0; k < LEN; k++) feature[(size_t)k * rows + i] = (int16_t)lrint(x[(size_t)k * rows + i] * unit * shrink);
    importance[i] = (int16_t)lrint(w[i] / top * 1000);
    total += importance[i];
  }
  free(x);
  free(w);
}

int main(int argc, char **argv) {
  if (argc < 7 || strlen(argv[6]) != LEN) {
    fprintf(stderr, "usage: anneal DATA SECONDS SEED T_START T_END START [POOL]\n");
    return 1;
  }
  load(argv[1]);
  double seconds = atof(argv[2]), hot = atof(argv[4]), cold = atof(argv[5]);
  state = 88172645463325252ULL * (2 * strtoull(argv[3], 0, 10) + 1);
  for (int c = 32; c < 127; c++) {       /* int64 overflow turns one byte into ten scattered weights */
    uint64_t p = 1;
    for (int i = 0; i < 11; i++) p *= c;
    for (int j = 0; j < DIGITS; j++, p *= c) table[c][j] = (double)(int64_t)p / 9223372036854775808.0;
  }

  static char pool[LEN][128];
  static int choices[LEN];
  if (argc > 7) {
    char line[256];
    FILE *f = fopen(argv[7], "r");
    while (f && fgets(line, sizeof line, f))
      if (strlen(line) >= LEN)
        for (int k = 0; k < LEN; k++)
          if (usable(line[k]) && !memchr(pool[k], line[k], choices[k])) pool[k][choices[k]++] = line[k];
    if (f) fclose(f);
  }

  char w[LEN + 1], best[LEN + 1];
  strcpy(w, argv[6]);
  strcpy(best, w);
  const double none[DIGITS] = {0};
  static float guess[LEN][128];          /* the last seen cost of each move, relative to the current string */
  rebuild(w);
  double current = loss(0, none), lowest = current, start = now(), heat = hot, delta[DIGITS];
  for (long n = 0;; n++) {
    if (n % 256 == 0) {
      double t = (now() - start) / seconds;
      if (t >= 1) break;
      heat = hot * pow(cold / hot, t);
    }
    if (n % 262144 == 0) { rebuild(w); current = loss(0, none); }
    int k = rnd() % LEN;
    int c = choices[k] && rnd() % 100 < 97 ? pool[k][rnd() % choices[k]] : 32 + (int)(rnd() % 95);
    if (!usable(c) || c == w[k]) continue;
    if (guess[k][c] > 9 * heat && rnd() % 100 < 96) continue;   /* almost certainly hopeless, so mostly skip it */
    change(delta, w[k], c);
    double next = loss(k, delta), cost = next - current;
    guess[k][c] = (float)cost;
    if (cost > 0 && (rnd() + 0.5) / 4294967296.0 >= exp(-cost / heat)) continue;
    apply(k, delta);
    guess[k][(int)w[k]] = 0;
    for (int j = 32; j < 127; j++) guess[k][j] -= (float)cost;
    w[k] = (char)c;
    current = next;
    if (current < lowest - 1e-9) { lowest = current; strcpy(best, w); }
  }

  strcpy(w, best);                       /* finish at a point no single character can improve */
  rebuild(w);
  current = loss(0, none);
  for (int improved = 1; improved;) {
    improved = 0;
    for (int k = 0; k < LEN; k++)
      for (int c = 32; c < 127; c++) {
        if (!usable(c) || c == w[k]) continue;
        change(delta, w[k], c);
        double next = loss(k, delta);
        if (next < current - 1e-7) { apply(k, delta); w[k] = (char)c; current = next; improved = 1; }
      }
  }
  puts(w);
  return 0;
}
