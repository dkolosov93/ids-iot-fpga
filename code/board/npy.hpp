// Shared by the C++ board runners (run_dpu, run_npu, run_finn, run_pltree; all link ps_c_lib.o): .npy loading and
// the result line.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// C-order little-endian .npy of dtype `descr` ("<f4", "<i8"); returns the data, n = first dim
template <class T>
std::vector<T> load_npy(const std::string& path, const char* descr, size_t* n) {
  std::ifstream f(path, std::ios::binary);
  char pre[10];
  if (!f.read(pre, 10) || std::string(pre + 1, 5) != "NUMPY" || pre[6] != 1)
    throw std::runtime_error(path + ": not a v1 .npy");
  std::string h((uint8_t)pre[8] | (uint8_t)pre[9] << 8, ' ');
  f.read(&h[0], h.size());
  if (h.find(std::string("'descr': '") + descr + "'") == std::string::npos || h.find("True") != std::string::npos)
    throw std::runtime_error(path + ": want C-order " + descr + ", got " + h);
  *n = std::stoul(h.substr(h.find("'shape': (") + 10));
  std::vector<T> v;
  for (T x; f.read(reinterpret_cast<char*>(&x), sizeof x);) v.push_back(x);
  return v;
}

template <class T>
std::vector<T> read_bin(const std::string& path) {  // raw little-endian array (export_c.py's X.f32, y.i32, pred.i32)
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error(path + ": cannot open");
  std::vector<T> v((size_t)f.tellg() / sizeof(T));
  f.seekg(0).read(reinterpret_cast<char*>(v.data()), v.size() * sizeof(T));
  return v;
}

// PS pre-processing of ps_c.c (ps_c_eval.c built with -DPS_C_LIB): signed log1p, scaler, FS / PCA / AE, same float ops as the
// A53 C port. The accelerator runners take CELL/c (export_c.py) and run it on each raw row inside the timed step.
extern "C" {
int psc_load(const char* path);
int psc_width(void);
void psc_prep(const float* x, float* out);
int psc_eval(const int32_t* pred, const int32_t* y, long n, char* buf, size_t len);  // $PRED_OUT, macro-F1, benign recall
}

struct Cell {
  std::vector<float> X;      // raw rows, n x d_raw
  std::vector<int64_t> y;    // labels
  std::vector<int32_t> py;   // the Python pipeline's predictions (pred.i32), empty if absent (FINN cells)
  size_t n = 0, d_raw = 0, d = 0;  // d: width after pre-processing
  explicit Cell(const std::string& c) {
    d_raw = psc_load((c + "/model.bin").c_str()), d = psc_width();
    X = read_bin<float>(c + "/X.f32");
    auto yi = read_bin<int32_t>(c + "/y.i32");
    n = yi.size(), y.assign(yi.begin(), yi.end());
    if (std::ifstream(c + "/pred.i32")) py = read_bin<int32_t>(c + "/pred.i32");
    if (X.size() != n * d_raw || (!py.empty() && py.size() != n)) throw std::runtime_error(c + ": X / y / pred sizes");
  }
  void prep(size_t i, float* out) const { psc_prep(X.data() + i * d_raw, out); }
  // ", \"agree_python\": a" (when pred.i32 exists) + ", \"repeat_matches\": true|false" for report()'s extra
  std::string checks(const std::vector<int64_t>& pred, const std::vector<int64_t>& again) const {
    std::string s;
    if (!py.empty()) {
      size_t a = 0;
      for (size_t i = 0; i < n; i++) a += pred[i] == py[i];
      char b[48];
      std::snprintf(b, sizeof b, ", \"agree_python\": %.6f", (double)a / n);
      s += b;
    }
    return s + ", \"repeat_matches\": " + (pred == again ? "true" : "false");
  }
};

inline double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// one JSON line: accuracy, macro-F1, benign recall ($BENIGN), per-sample e2e and accelerator-call latency
// (mean, p50, p95, p99), the timer overhead (one back-to-back now_ms() pair, median), throughput of a second
// back-to-back pass. Per-row predictions go to $PRED_OUT (int32) when set. Returns 1 if that file cannot be written.
inline int report(const char* device, const std::vector<int64_t>& pred, const std::vector<int64_t>& y,
                   std::vector<double> e2e, std::vector<double> run, double pass_ms,
                   const std::string& extra = "") {  // extra: more ", \"key\": value" pairs for the same line
  size_t n = y.size(), hit = 0;
  for (size_t i = 0; i < n; i++) hit += pred[i] == y[i];
  auto stats = [](std::vector<double>& v, double* m, double* p50, double* p95, double* p99) {
    *m = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
    std::sort(v.begin(), v.end());
    auto pct = [&](double q) {  // linear interpolation, as np.percentile
      double p = q * (v.size() - 1), f = p - (size_t)p;
      size_t i = p;
      return i + 1 < v.size() ? v[i] * (1 - f) + v[i + 1] * f : v[i];
    };
    *p50 = pct(0.5), *p95 = pct(0.95), *p99 = pct(0.99);
  };
  double em, e50, e95, e99, rm, r50, r95, r99, tm, t50, t95, t99;
  stats(e2e, &em, &e50, &e95, &e99), stats(run, &rm, &r50, &r95, &r99);
  std::vector<double> tv(1001);
  for (auto& t : tv) { double a = now_ms(); t = now_ms() - a; }
  stats(tv, &tm, &t50, &t95, &t99);
  std::vector<int32_t> p32(pred.begin(), pred.end()), y32(y.begin(), y.end());
  char ev[160];
  int rc = psc_eval(p32.data(), y32.data(), (long)n, ev, sizeof ev);
  std::printf("{\"device\": \"%s\", \"n\": %zu, \"accuracy\": %.6f%s, \"e2e_ms_mean\": %.6f, \"e2e_ms_p50\": %.6f, "
              "\"e2e_ms_p95\": %.6f, \"e2e_ms_p99\": %.6f, \"run_ms_mean\": %.6f, \"run_ms_p50\": %.6f, "
              "\"run_ms_p95\": %.6f, \"run_ms_p99\": %.6f, \"timer_ms\": %.6f, \"rows_per_s\": %.1f%s}\n",
              device, n, (double)hit / n, ev, em, e50, e95, e99, rm, r50, r95, r99, t50, n / pass_ms * 1e3, extra.c_str());
  return rc;
}

// power.sh: the same one-row e2e step as the latency pass, rows in order and wrapping, for secs seconds.
// pwr.sh samples power only while the $PWR_MARK file exists, so model loading and exit are not in the window.
// $PACE_HZ > 0 (P(f) windows): one row per 1/PACE_HZ s at absolute deadlines, sleeping in between; a runner that
// falls behind runs flat out, so loop_rows / loop_s is the achieved rate.
template <class F> int power_loop(size_t n, double secs, F one) {
  const char* m = std::getenv("PWR_MARK");
  const char* hz = std::getenv("PACE_HZ");
  const double per = hz && std::atof(hz) > 0 ? 1.0 / std::atof(hz) : 0;
  if (m) std::fclose(std::fopen(m, "w"));
  double t0 = now_ms(), end = t0 + secs * 1e3;
  size_t k = 0;
  if (per > 0) {
    auto next = std::chrono::steady_clock::now();
    const auto step = std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(per));
    while (now_ms() < end) one(k++ % n), next += step, std::this_thread::sleep_until(next);
  } else
    while (now_ms() < end)  // clock read every 64 rows
      for (int j = 0; j < 64; j++) one(k++ % n);
  double t = (now_ms() - t0) / 1e3;
  if (m) std::remove(m);
  return std::printf("{\"loop_rows\": %zu, \"loop_s\": %.3f}\n", k, t), 0;
}
