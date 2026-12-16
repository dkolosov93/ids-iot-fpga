/* RUNS ON THE KV260 A53. The ps_c runner (model code: ps_c.c, included) and psc_eval, the metrics every runner reports.
 *
 *   gcc -O3 -mcpu=cortex-a53 -ffp-contract=off -o ps_c ps_c_eval.c -lm
 *   ./ps_c CELL/c > ps_c.json
 *   ./ps_c CELL/c SECS     power.sh: the timed one-row step looped for SECS s -> {"loop_rows", "loop_s"}
 *   gcc ... -DPS_C_LIB -c ps_c_eval.c -o ps_c_lib.o: no main; psc_load / psc_width / psc_prep / psc_eval for run_*.cpp
 *
 * Per-sample latency over the whole test split, then throughput as rows/s of a second full pass. Reports accuracy,
 * macro-F1, benign recall ($BENIGN = the benign class index), agreement with the Python pipeline's predictions
 * (pred.i32) and with export_c.py's reference (ref.i32, same arithmetic in numpy). Exact kinds (boosted trees, linear,
 * k-NN, without a float32 PCA projection) must agree with the reference on every row, else exit 1.
 * $PRED_OUT: per-row predictions written there (int32). $PACE_HZ (loop mode): one row every 1/PACE_HZ s.
 */
#include "ps_c.c"

/* shared by ps_c and the accelerator runners (npy.hpp report()): writes pred to $PRED_OUT (int32) when set and
 * appends ', "macro_f1": f, "benign_recall": r' to buf. macro-F1 over the classes present in y or pred (sklearn
 * f1_score average="macro"); benign recall = recall of class $BENIGN (omitted when unset). Returns 0, or 1 when the
 * prediction file cannot be written. */
int psc_eval(const int32_t *pred, const int32_t *y, long n, char *buf, size_t len) {
  int rc = 0, K = 0;
  const char *po = getenv("PRED_OUT"), *be = getenv("BENIGN");
  if (po) {
    FILE *f = fopen(po, "wb");
    if (!f || fwrite(pred, sizeof(int32_t), (size_t)n, f) != (size_t)n) { perror(po); rc = 1; }
    if (f) fclose(f);
  }
  for (long i = 0; i < n; i++) { if (y[i] + 1 > K) K = y[i] + 1; if (pred[i] + 1 > K) K = pred[i] + 1; }
  double *tp = calloc(K, sizeof(double)), *fp = calloc(K, sizeof(double)), *fn = calloc(K, sizeof(double));
  char *seen = calloc(K, 1);
  for (long i = 0; i < n; i++) {
    seen[y[i]] = seen[pred[i]] = 1;
    if (pred[i] == y[i]) tp[y[i]]++; else { fp[pred[i]]++; fn[y[i]]++; }
  }
  double f1 = 0; int kk = 0;
  for (int k = 0; k < K; k++) if (seen[k]) { f1 += tp[k] ? 2 * tp[k] / (2 * tp[k] + fp[k] + fn[k]) : 0; kk++; }
  size_t o = (size_t)snprintf(buf, len, ", \"macro_f1\": %.6f", kk ? f1 / kk : 0);
  int b = be ? atoi(be) : -1;
  if (b >= 0 && b < K && o < len) snprintf(buf + o, len - o, ", \"benign_recall\": %.6f", tp[b] + fn[b] ? tp[b] / (tp[b] + fn[b]) : 0);
  free(tp); free(fp); free(fn); free(seen);
  return rc;
}

#ifndef PS_C_LIB
static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double pct(const double *v, long n, double q) {  /* sorted v; linear interpolation, as np.percentile and npy.hpp */
  double p = q * (n - 1); long i = (long)p; double f = p - i;
  return i + 1 < n ? v[i] * (1 - f) + v[i + 1] * f : v[i];
}

int main(int argc, char **argv) {
  if (argc != 2 && argc != 3) { fprintf(stderr, "usage: %s CELL/c [loop_secs]\n", argv[0]); return 2; }
  char p[4096];
  size_t lx, ly, lp;
  snprintf(p, sizeof p, "%s/model.bin", argv[1]); load(p);
  snprintf(p, sizeof p, "%s/X.f32", argv[1]); float *X = slurp(p, &lx);
  snprintf(p, sizeof p, "%s/y.i32", argv[1]); int32_t *y = slurp(p, &ly);
  snprintf(p, sizeof p, "%s/pred.i32", argv[1]); int32_t *py = slurp(p, &lp);
  const long n = (long)(ly / sizeof(int32_t));
  if (lx != (size_t)n * d_raw * sizeof(float) || lp != ly) { fprintf(stderr, "size mismatch\n"); return 1; }
  int32_t *ref = py;  /* export_c.py's reference (ref.i32); older exports have none: the pipeline's predictions */
  size_t lr = ly;
  snprintf(p, sizeof p, "%s/ref.i32", argv[1]);
  FILE *rf = fopen(p, "rb");
  if (rf) { fclose(rf); ref = slurp(p, &lr); if (lr != ly) { fprintf(stderr, "ref.i32 size mismatch\n"); return 1; } }
  const int exact = ((kind == 0 || kind == 3) && (!n_proj || proj64)) || kind == 6;

  float *xs = malloc(sizeof(float) * d_sel);
  double *ms = malloc(sizeof(double) * n);
  long hit = 0, agree = 0;
  for (long i = 0; i < 100 && i < n; i++) { prep(X + i * d_raw, xs); (void)classify(xs); } /* warm-up */
  if (argc == 3) {  /* power.sh: the timed step below, looped; pwr.sh samples only while $PWR_MARK exists */
    const char *m = getenv("PWR_MARK");
    if (m) fclose(fopen(m, "w"));
    double t0 = now_ms(), end = t0 + atof(argv[2]) * 1e3;
    volatile long sink = 0, k = 0;
    const double hz = getenv("PACE_HZ") ? atof(getenv("PACE_HZ")) : 0;
    if (hz > 0) {  /* P(f): one row per period at absolute deadlines; behind schedule = flat out (achieved rate < hz) */
      struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
      const long per = (long)(1e9 / hz);
      while (now_ms() < end) {
        long i = k++ % n; prep(X + i * d_raw, xs); sink += classify(xs);
        ts.tv_nsec += per; while (ts.tv_nsec >= 1000000000L) { ts.tv_nsec -= 1000000000L; ts.tv_sec++; }
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL);
      }
    } else
      while (now_ms() < end)  /* clock read every 64 rows: its cost is not in the fastest models' energy */
        for (int j = 0; j < 64; j++) { long i = k++ % n; prep(X + i * d_raw, xs); sink += classify(xs); }
    double t = (now_ms() - t0) / 1e3;
    if (m) unlink(m);
    printf("{\"loop_rows\": %ld, \"loop_s\": %.3f}\n", (long)k, t);
    return 0;
  }
  int32_t *pred = malloc(sizeof(int32_t) * n);
  long agree_ref = 0;
  for (long i = 0; i < n; i++) {
    double t0 = now_ms();
    prep(X + i * d_raw, xs);
    int c = classify(xs);
    ms[i] = now_ms() - t0;
    pred[i] = c; hit += c == y[i]; agree += c == py[i]; agree_ref += c == ref[i];
  }
  double t0 = now_ms();
  volatile long sink = 0;
  for (long i = 0; i < n; i++) { prep(X + i * d_raw, xs); sink += classify(xs); }
  double total = now_ms() - t0, sum = 0;
  for (long i = 0; i < n; i++) sum += ms[i];
  qsort(ms, n, sizeof(double), cmpd);
  double tm[1001];  /* timer overhead: one back-to-back now_ms() pair, median (inside every e2e sample once) */
  for (int i = 0; i < 1001; i++) { double a = now_ms(); tm[i] = now_ms() - a; }
  qsort(tm, 1001, sizeof(double), cmpd);
  char ev[160];
  int erc = psc_eval(pred, y, n, ev, sizeof ev);
  printf("{\"device\": \"ps_c\", \"n\": %ld, \"accuracy\": %.6f%s, \"agree_python\": %.6f, \"agree_export\": %.6f, "
         "\"exact\": %s, \"e2e_ms_mean\": %.6f, \"e2e_ms_p50\": %.6f, \"e2e_ms_p95\": %.6f, \"e2e_ms_p99\": %.6f, "
         "\"timer_ms\": %.6f, \"rows_per_s\": %.1f}\n",
         n, (double)hit / n, ev, (double)agree / n, (double)agree_ref / n, exact ? "true" : "false", sum / n,
         pct(ms, n, 0.5), pct(ms, n, 0.95), pct(ms, n, 0.99), tm[500], n / total * 1e3);
  return erc || (exact && agree_ref != n);  /* exact kinds must match the reference on every row */
}
#endif
