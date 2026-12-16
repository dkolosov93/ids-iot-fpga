/* RUNS ON THE KV260 A53. One exported cell (code/export_c.py -> c/) in plain C: scaler + feature selection + boosted
 * trees, forest / tree, BN-folded cnn, linear (LR, linear SVM), Gaussian NB, kernel SVM, k-NN or MLP/DNN,
 * one sample at a time, single thread. Model loading, pre-processing and the classifiers; ps_c_eval.c #includes this
 * file and adds the metrics (psc_eval) and the ps_c benchmark main: build that file, not this one.
 *
 *   gcc -O3 -mcpu=cortex-a53 -ffp-contract=off -o ps_c ps_c_eval.c -lm                    the ps_c runner
 *   gcc -O3 -mcpu=cortex-a53 -ffp-contract=off -DPS_C_LIB -c ps_c_eval.c -o ps_c_lib.o    the accelerator runners' library
 */
#define _DEFAULT_SOURCE  /* M_PI, clock_gettime */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <unistd.h>

typedef struct { double val; int32_t feat, left, right, pad; } node_t;  /* == export_c.NODE */

static int32_t kind, d_raw, n_sel, d_sel, n_cls, cmp_lt;  /* d_sel: the classifier's input width */
static float *mean, *scale;
static int32_t *sel;
static int32_t n_proj, *pin, *pout;                /* PCA / autoencoder projection after the scaler */
static float **pW, **pb, *pbuf0, *pbuf1;
static int32_t proj64;                            /* 1: autoencoder layers stored and run in double */
static int32_t log1p_in;                          /* 1: sign(x) log1p(|x|) before the scaler (header kind | 0x100) */
static double **pWd, **pbd, *dbuf0, *dbuf1;
static int32_t n_trees, K, *root, *cls;           /* trees */
static node_t *nodes;
static double *base;
static int32_t n_leaves;                          /* forest: leaf -> row of class fractions */
static double *prob;
static int32_t R, dd;                             /* linear (R rows) / gnb (K classes); dd = width */
static double *LW, *Lb, *th, *var, *lp, *gconst;
static int32_t kern, deg, n_sv, *nsv, *svs;       /* svc */
static double gam, coef0, *sv, *dual, *icpt, *kv;
static int32_t knn_k, n_fit, *fy;                 /* knn */
static float *fXt; static double *kdist;                        /* training rows stored feature-major: fXt[j][i] */
static int32_t n_dense, *din, *dout;              /* dense */
static float **dW, **db;
static int32_t n_layers, ksz, *ci, *co, n_in, n_out; /* cnn */
static float **w, **b, *W, *hb, *buf0, *buf1;

static const char *cur;
static const void *take(size_t n) { const void *p = cur; cur += n; return p; }
#define TAKE(T, n) ((T *)take(sizeof(T) * (size_t)(n)))

static void *slurp(const char *path, size_t *len) {
  FILE *f = fopen(path, "rb");
  if (!f) { perror(path); exit(1); }
  fseek(f, 0, SEEK_END); *len = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
  void *p = malloc(*len);
  if (!p) { fprintf(stderr, "%s: cannot allocate %zu bytes\n", path, *len); exit(1); }
  if (fread(p, 1, *len, f) != *len) { perror(path); exit(1); }
  fclose(f);
  return p;
}

static void load(const char *path) {
  size_t len;
  cur = slurp(path, &len);
  const int32_t *h = TAKE(int32_t, 8);
  if (h[0] != 0x1D5C) { fprintf(stderr, "%s: bad magic\n", path); exit(1); }
  kind = h[1] & 0xff; log1p_in = (h[1] >> 8) & 1; d_raw = h[2]; n_sel = h[3]; n_cls = h[4]; cmp_lt = h[5]; n_proj = h[6]; proj64 = h[7];
  mean = TAKE(float, d_raw); scale = TAKE(float, d_raw); sel = TAKE(int32_t, n_sel);
  d_sel = n_sel;
  if (n_proj > 0) {
    pin = malloc(sizeof(int32_t) * n_proj); pout = malloc(sizeof(int32_t) * n_proj);
    pW = malloc(sizeof(float *) * n_proj); pb = malloc(sizeof(float *) * n_proj);
    pWd = malloc(sizeof(double *) * n_proj); pbd = malloc(sizeof(double *) * n_proj);
    int32_t wmax = n_sel;
    for (int l = 0; l < n_proj; l++) {
      const int32_t *s = TAKE(int32_t, 2);
      pin[l] = s[0]; pout[l] = s[1]; wmax = pout[l] > wmax ? pout[l] : wmax;
      if (proj64) { pWd[l] = TAKE(double, (size_t)pin[l] * pout[l]); pbd[l] = TAKE(double, pout[l]); }
      else { pW[l] = TAKE(float, (size_t)pin[l] * pout[l]); pb[l] = TAKE(float, pout[l]); }  /* W^T: [in][out] */
    }
    pbuf0 = malloc(sizeof(float) * wmax); pbuf1 = malloc(sizeof(float) * wmax);
    dbuf0 = malloc(sizeof(double) * wmax); dbuf1 = malloc(sizeof(double) * wmax);
    d_sel = pout[n_proj - 1];
    for (int l = 0; l < n_proj; l++)  /* the layers must chain: n_sel -> ... -> d_sel */
      if (pin[l] != (l ? pout[l - 1] : n_sel)) { fprintf(stderr, "%s: projection layer %d width mismatch\n", path, l); exit(1); }
  }
  if (kind == 0) {
    const int32_t *t = TAKE(int32_t, 3);
    n_trees = t[0]; K = t[2];
    root = TAKE(int32_t, n_trees); cls = TAKE(int32_t, n_trees);
    nodes = TAKE(node_t, t[1]); base = TAKE(double, K);
  } else if (kind == 2) {
    const int32_t *t = TAKE(int32_t, 4);
    n_trees = t[0]; n_leaves = t[2]; K = t[3];
    root = TAKE(int32_t, n_trees); nodes = TAKE(node_t, t[1]); prob = TAKE(double, (size_t)n_leaves * K);
  } else if (kind == 3) {
    const int32_t *t = TAKE(int32_t, 2);
    R = t[0]; dd = t[1]; LW = TAKE(double, R * dd); Lb = TAKE(double, R);
  } else if (kind == 4) {
    const int32_t *t = TAKE(int32_t, 2);
    K = t[0]; dd = t[1]; th = TAKE(double, K * dd); var = TAKE(double, K * dd); lp = TAKE(double, K);
    /* the per-class normaliser is a constant of the model: compute it once, as numpy's lp - 0.5 * sum(log) */
    gconst = malloc(sizeof(double) * K);
    for (int c = 0; c < K; c++) {
      double z = 0;
      for (int j = 0; j < dd; j++) z += log(2 * M_PI * var[(size_t)c * dd + j]);
      gconst[c] = lp[c] - 0.5 * z;
    }
  } else if (kind == 5) {
    const int32_t *t = TAKE(int32_t, 5);
    kern = t[0]; deg = t[1]; K = t[2]; n_sv = t[3]; dd = t[4];
    const double *gc = TAKE(double, 2);
    gam = gc[0]; coef0 = gc[1];
    nsv = TAKE(int32_t, K); sv = TAKE(double, (size_t)n_sv * dd);
    dual = TAKE(double, (size_t)(K - 1) * n_sv); icpt = TAKE(double, K * (K - 1) / 2);
    svs = malloc(sizeof(int32_t) * (K + 1)); svs[0] = 0;
    for (int c = 0; c < K; c++) svs[c + 1] = svs[c] + nsv[c];
    kv = malloc(sizeof(double) * n_sv);
  } else if (kind == 6) {
    const int32_t *t = TAKE(int32_t, 4);
    knn_k = t[0]; K = t[1]; n_fit = t[2]; dd = t[3];
    fXt = TAKE(float, (size_t)n_fit * dd); fy = TAKE(int32_t, n_fit);
    kdist = malloc(sizeof(double) * n_fit);
  } else if (kind == 7) {
    n_dense = *TAKE(int32_t, 1);
    din = malloc(sizeof(int32_t) * n_dense); dout = malloc(sizeof(int32_t) * n_dense);
    dW = malloc(sizeof(float *) * n_dense); db = malloc(sizeof(float *) * n_dense);
    int32_t wmax = d_sel;
    for (int l = 0; l < n_dense; l++) {
      const int32_t *s = TAKE(int32_t, 2);
      din[l] = s[0]; dout[l] = s[1]; wmax = dout[l] > wmax ? dout[l] : wmax;
      dW[l] = TAKE(float, (size_t)din[l] * dout[l]); db[l] = TAKE(float, dout[l]);  /* W^T: [in][out] */
    }
    buf0 = malloc(sizeof(float) * wmax); buf1 = malloc(sizeof(float) * wmax);
  } else if (kind == 8) {
    /* pre-processing only: the classifier runs on an accelerator (DPU / NPU / FINN runners link this file) */
  } else {
    const int32_t *t = TAKE(int32_t, 2);
    n_layers = t[0]; ksz = t[1];
    ci = malloc(sizeof(int32_t) * n_layers); co = malloc(sizeof(int32_t) * n_layers);
    w = malloc(sizeof(float *) * n_layers); b = malloc(sizeof(float *) * n_layers);
    int32_t cmax = 1;
    for (int l = 0; l < n_layers; l++) {
      const int32_t *s = TAKE(int32_t, 2);
      ci[l] = s[0]; co[l] = s[1]; cmax = co[l] > cmax ? co[l] : cmax;
      w[l] = TAKE(float, co[l] * ci[l] * ksz); b[l] = TAKE(float, co[l]);
    }
    const int32_t *s = TAKE(int32_t, 2);
    n_in = s[0]; n_out = s[1];
    W = TAKE(float, n_out * n_in); hb = TAKE(float, n_out);
    /* zero once: the padding columns are never written */
    buf0 = calloc((size_t)cmax * (d_sel + 2 * (ksz / 2)), sizeof(float));
    buf1 = calloc((size_t)cmax * (d_sel + 2 * (ksz / 2)), sizeof(float));
  }  /* fixed-size per-class / per-neighbour arrays in trees(), forest(), svc(), knn() */
  if ((kind == 7 && din[0] != d_sel) || ((kind == 3 || kind == 4 || kind == 5 || kind == 6) && dd != d_sel)) {
    fprintf(stderr, "%s: classifier width does not match the features (%d)\n", path, d_sel); exit(1);
  }
  if (K > 64 || knn_k > 32) { fprintf(stderr, "%s: K=%d or k=%d over the C limits (64, 32)\n", path, K, knn_k); exit(1); }
}

/* same float32 ops, same order as sklearn: [signed log1p,] (x - mean) / scale, then gather the selected columns; PCA / autoencoder
 * cells then run their dense projection (axpy over the outputs, as dense()), the last layer writing into out */
static void prep(const float *x, float *out) {
  float *g = n_proj ? pbuf0 : out;
  if (log1p_in)
    for (int j = 0; j < n_sel; j++) { int f = sel[j]; float v = copysignf(log1pf(fabsf(x[f])), x[f]); g[j] = (v - mean[f]) / scale[f]; }
  else
    for (int j = 0; j < n_sel; j++) { int f = sel[j]; g[j] = (x[f] - mean[f]) / scale[f]; }
  if (proj64) {  /* autoencoder: AESelector.transform's float64 ops in its order (bias, then inputs in order) */
    double *din = dbuf0;
    for (int j = 0; j < n_sel; j++) din[j] = g[j];
    for (int l = 0; l < n_proj; l++) {
      double *o = din == dbuf0 ? dbuf1 : dbuf0;
      const int no = pout[l];
      for (int k = 0; k < no; k++) o[k] = pbd[l][k];
      for (int j = 0; j < pin[l]; j++) {
        const double xj = din[j], *w = pWd[l] + (size_t)j * no;
        for (int k = 0; k < no; k++) o[k] += xj * w[k];
      }
      if (l < n_proj - 1) for (int k = 0; k < no; k++) o[k] = o[k] > 0 ? o[k] : 0;
      din = o;
    }
    for (int k = 0; k < d_sel; k++) out[k] = (float)din[k];
    return;
  }
  const float *in = g;
  for (int l = 0; l < n_proj; l++) {
    float *o = l == n_proj - 1 ? out : (in == pbuf0 ? pbuf1 : pbuf0);
    const int no = pout[l];
    for (int k = 0; k < no; k++) o[k] = pb[l][k];
    for (int j = 0; j < pin[l]; j++) {
      const float xj = in[j], *w = pW[l] + (size_t)j * no;
      for (int k = 0; k < no; k++) o[k] += w[k] * xj;
    }
    if (l < n_proj - 1) for (int k = 0; k < no; k++) o[k] = o[k] > 0 ? o[k] : 0;
    in = o;
  }
}

static int trees(const float *x) {
  double m[64] = {0};  /* K <= 34 */
  for (int t = 0; t < n_trees; t++) {
    const node_t *n = nodes + root[t];
    if (cmp_lt) while (n->feat >= 0) n = nodes + ((double)x[n->feat] < n->val ? n->left : n->right);
    else        while (n->feat >= 0) n = nodes + ((double)x[n->feat] <= n->val ? n->left : n->right);
    m[cls[t]] += n->val;
  }
  if (K == 1) return m[0] + base[0] > 0;
  int best = 0;
  for (int c = 0; c < K; c++) { m[c] += base[c]; if (m[c] > m[best]) best = c; }
  return best;
}

/* sklearn predict_proba: sum the leaf's class fractions over trees in order, divide by the tree count, argmax */
static int forest(const float *x) {
  double m[64] = {0};  /* K <= 34 */
  for (int t = 0; t < n_trees; t++) {
    const node_t *n = nodes + root[t];
    while (n->feat >= 0) n = nodes + ((double)x[n->feat] <= n->val ? n->left : n->right);
    const double *p = prob + (size_t)n->left * K;
    for (int c = 0; c < K; c++) m[c] += p[c];
  }
  int best = 0;
  for (int c = 0; c < K; c++) { m[c] /= n_trees; if (m[c] > m[best]) best = c; }
  return best;
}

static int linear(const float *x) {
  int best = 0; double bv = 0;
  for (int r = 0; r < R; r++) {
    double s = 0;  /* products in feature order, bias last: export_linear's reference (x W^T + b) op for op */
    for (int j = 0; j < dd; j++) s += LW[(size_t)r * dd + j] * (double)x[j];
    s += Lb[r];
    if (R == 1) return s > 0;
    if (r == 0 || s > bv) { bv = s; best = r; }
  }
  return best;
}

/* GaussianNB joint log-likelihood */
static int gnb(const float *x) {
  int best = 0; double bv = 0;
  for (int c = 0; c < K; c++) {
    double q = 0;
    for (int j = 0; j < dd; j++) {
      const double e = (double)x[j] - th[(size_t)c * dd + j];
      q += e * e / var[(size_t)c * dd + j];
    }
    const double s = gconst[c] - 0.5 * q;
    if (c == 0 || s > bv) { bv = s; best = c; }
  }
  return best;
}

/* libsvm's powi: integer power by repeated squaring */
static double powi(double b, int t) {
  double r = 1;
  for (; t > 0; t /= 2) { if (t % 2) r *= b; b *= b; }
  return r;
}

/* libsvm svm_predict: kernel to every support vector, one-vs-one decisions, votes, first max wins */
static int svc(const float *x) {
  for (int i = 0; i < n_sv; i++) {
    const double *v = sv + (size_t)i * dd;
    double s = 0;
    if (kern == 1) { for (int j = 0; j < dd; j++) s += (double)x[j] * v[j]; kv[i] = powi(gam * s + coef0, deg); }
    else { for (int j = 0; j < dd; j++) { double e = (double)x[j] - v[j]; s += e * e; } kv[i] = exp(-gam * s); }
  }
  int votes[64] = {0}, p = 0;
  for (int i = 0; i < K; i++)
    for (int j = i + 1; j < K; j++, p++) {
      double d = icpt[p];
      for (int k = svs[i]; k < svs[i + 1]; k++) d += dual[(size_t)(j - 1) * n_sv + k] * kv[k];
      for (int k = svs[j]; k < svs[j + 1]; k++) d += dual[(size_t)i * n_sv + k] * kv[k];
      votes[d > 0 ? i : j]++;
    }
  int best = 0;
  for (int c = 1; c < K; c++) if (votes[c] > votes[best]) best = c;
  return best;
}

/* brute-force k-NN, ExactKNN's ops: float64 squared distance to every training row, accumulated feature by feature
 * over all rows (the inner loop over rows vectorizes; each row still sums its features in order), then keep the k
 * smallest (insertion, first index wins ties), majority vote (lowest class wins ties) */
static int knn(const float *x) {
  for (int i = 0; i < n_fit; i++) kdist[i] = 0;
  for (int j = 0; j < dd; j++) {
    const double xj = x[j]; const float *col = fXt + (size_t)j * n_fit;
    for (int i = 0; i < n_fit; i++) { const double e = xj - (double)col[i]; kdist[i] += e * e; }
  }
  double bd[32]; int bi[32], m = 0;  /* k <= 32, checked in load() */
  for (int i = 0; i < n_fit; i++) {
    const double s = kdist[i];
    if (m < knn_k || s < bd[m - 1]) {
      int q = m < knn_k ? m++ : m - 1;
      while (q > 0 && bd[q - 1] > s) { bd[q] = bd[q - 1]; bi[q] = bi[q - 1]; q--; }
      bd[q] = s; bi[q] = i;
    }
  }
  int votes[64] = {0}, best = 0;
  for (int q = 0; q < m; q++) votes[fy[bi[q]]]++;
  for (int c = 1; c < K; c++) if (votes[c] > votes[best]) best = c;
  return best;
}

/* MLP / DNN: Linear + ReLU, last Linear without; argmax of the logits. Written as axpy over the outputs (W stored
 * transposed), like the cnn, so the inner loop vectorizes; each output still sums its inputs in order. */
static int dense(const float *x) {
  const float *in = x; float *out = buf0;
  for (int l = 0; l < n_dense; l++) {
    const int no = dout[l];
    for (int o = 0; o < no; o++) out[o] = db[l][o];
    for (int j = 0; j < din[l]; j++) {
      const float xj = in[j], *w = dW[l] + (size_t)j * no;
      for (int o = 0; o < no; o++) out[o] += w[o] * xj;
    }
    if (l < n_dense - 1) for (int o = 0; o < no; o++) out[o] = out[o] > 0 ? out[o] : 0;
    in = out; out = out == buf0 ? buf1 : buf0;
  }
  int best = 0;
  for (int o = 1; o < dout[n_dense - 1]; o++) if (in[o] > in[best]) best = o;
  return best;
}

/* Conv2d (1, k), padding k/2, BN folded, ReLU; then flatten (c, d) and the linear head. Every channel row is
 * stored with k/2 zeros on each side (stride ds), so the inner loop over j has no bounds test and vectorizes. */
static int cnn(const float *x) {
  const int d = d_sel, p = ksz / 2, ds = d + 2 * p;
  float *in = buf1, *out = buf0;
  memcpy(in + p, x, sizeof(float) * d);
  for (int l = 0; l < n_layers; l++) {
    for (int o = 0; o < co[l]; o++) {
      float *acc = out + (size_t)o * ds + p;
      for (int j = 0; j < d; j++) acc[j] = b[l][o];
      for (int c = 0; c < ci[l]; c++)
        for (int t = 0; t < ksz; t++) {
          const float wv = w[l][((size_t)o * ci[l] + c) * ksz + t], *src = in + (size_t)c * ds + t;
          for (int j = 0; j < d; j++) acc[j] += wv * src[j];
        }
      for (int j = 0; j < d; j++) acc[j] = acc[j] > 0 ? acc[j] : 0;
    }
    float *tmp = in; in = out; out = tmp;
  }
  int best = 0; float bv = 0;
  for (int o = 0; o < n_out; o++) {
    float s = hb[o];
    const float *wr = W + (size_t)o * n_in;
    for (int c = 0; c < n_in / d; c++)
      for (int j = 0; j < d; j++) s += wr[c * d + j] * in[(size_t)c * ds + p + j];
    if (o == 0 || s > bv) { bv = s; best = o; }
  }
  return best;
}

static int classify(const float *x) {
  switch (kind) {
    case 0: return trees(x);  case 1: return cnn(x);    case 2: return forest(x); case 3: return linear(x);
    case 4: return gnb(x);    case 5: return svc(x);    case 6: return knn(x);    default: return dense(x);
  }
}

#ifdef PS_C_LIB
/* gcc -O3 -mcpu=cortex-a53 -ffp-contract=off -DPS_C_LIB -c ps_c_eval.c: the accelerator runners (run_dpu / run_npu /
 * run_finn) take the raw rows of CELL/c and run this pre-processing inside their timed step, as ps_c does */
int psc_load(const char *path) { load(path); return d_raw; }
int psc_width(void) { return d_sel; }
void psc_prep(const float *x, float *out) { prep(x, out); }
#endif
