// RUNS ON THE KV260 (overlay pltrees_multi or pltrees_single, code/pl_trees/, built with Vivado 2025.2). C++ driver
// for the PL tree engine, same structure as run_finn.cpp: /dev/mem registers, an
// uncached reserved-memory pool for the kernel's m_axi buffers, the usual result line (npy.hpp).
//
//   gcc -O3 -mcpu=cortex-a53 -ffp-contract=off -DPS_C_LIB -c ps_c_eval.c -o ps_c_lib.o     (psc_eval: metrics, $PRED_OUT)
//   g++ -O3 -mcpu=cortex-a53 -std=c++17 -ffp-contract=off -o run_pltree run_pltree.cpp ps_c_lib.o -lm
//   xmutil unloadapp; xmutil loadapp pltrees_multi
//   ./run_pltree CELL > pltree_cpp.json            CELL holds c/{model.bin,X.f32,y.i32} + pl/{image_*.u64,thr.bin,pred.i32}
//   ./run_pltree CELL SECS                         power.sh: the one-row e2e step looped for SECS s
//
// Per row, everything after the raw float32 features (d_raw of model.bin) is timed (e2e): the PS scaler + feature selection (float32,
// as ps_c.c and sklearn), the exact threshold-index lookup (binary search per feature in the model's sorted
// thresholds), packing, one kernel call (mode 1, 1 row), the class read back. run_ms = the kernel call alone,
// pre_ms = scaler + FS + lookup. Also: one kernel call over the whole split (bins precomputed): batch_rows_per_s.
// Accuracy against y, and agreement with the exporter's integer predictions (pl/pred.i32), which must be exact.
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstring>
#include <fstream>

#include "npy.hpp"

namespace {
constexpr uint64_t KERNEL = 0xA0000000;  // pl_trees s_axi_control (build_bit.tcl address map, overlay dtsi)
// s_axi_control (HLS driver xpl_trees_hw.h)
constexpr int CTRL = 0x00 / 4, IN_LO = 0x10 / 4, IN_HI = 0x14 / 4, OUT_LO = 0x1c / 4, OUT_HI = 0x20 / 4, MODE = 0x28 / 4,
              N_WORDS = 0x30 / 4, N_ROWS = 0x38 / 4;
constexpr int NF = 40, ROW_WORDS = NF / 4;  // pl_trees.h: 40 x u16 bins per row
// same DMA pool as run_finn.cpp: the top 16 MB of the NPU's no-map reserved memory, free while this overlay is loaded
constexpr uint64_t POOL = 0x60000000 + 0x1F000000, POOL_LEN = 16u << 20;

struct Buf {
  uint8_t* p;
  uint64_t phys;
};
Buf alloc(int mem, size_t len) {
  static size_t used = 0;
  static uint8_t* base = nullptr;
  if (!base) {
    void* v = mmap(nullptr, POOL_LEN, PROT_READ | PROT_WRITE, MAP_SHARED, mem, POOL);
    if (v == MAP_FAILED) throw std::runtime_error("mmap DMA pool");
    base = (uint8_t*)v;
  }
  len = (len + 4095) / 4096 * 4096;
  if (used + len > POOL_LEN) throw std::runtime_error("DMA pool too small");
  Buf b{base + used, POOL + used};
  used += len;
  return b;
}
// Device memory: aligned 32-bit stores only (memcpy faults there, see run_finn.cpp)
void put32(const Buf& b, size_t off_words, const uint32_t* src, size_t words) {
  auto dst = (volatile uint32_t*)b.p + off_words;
  for (size_t i = 0; i < words; i++) dst[i] = src[i];
}

std::vector<char> slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + p);
  return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// PS side of one cell: c/model.bin header (scaler + selection, export_c.py) and pl/thr.bin (export_pl_trees.py)
struct Prep {
  int d_raw, n_sel, cmp;
  std::vector<float> mean, scale;
  std::vector<int32_t> sel, off;
  std::vector<double> thr;
  // raw row -> 40 u16 bins packed in 10 64-bit words (as 20 u32)
  void bins(const float* x, uint32_t* w) const {
    uint16_t b[NF] = {0};
    for (int j = 0; j < n_sel; j++) {
      int f = sel[j];
      float g = (x[f] - mean[f]) / scale[f];  // float32, the order sklearn / ps_c.c use
      double v = g;
      const double *lo = thr.data() + off[j], *hi = thr.data() + off[j + 1];
      // xgb (cmp 1, x < t): #{t <= x}; lgbm / sklearn (cmp 0, x <= t): #{t < x}
      b[j] = (uint16_t)((cmp ? std::upper_bound(lo, hi, v) : std::lower_bound(lo, hi, v)) - lo);
    }
    std::memcpy(w, b, sizeof b);
  }
};

Prep load_prep(const std::string& cell) {
  auto m = slurp(cell + "/c/model.bin");
  auto h = (const int32_t*)m.data();
  if (h[0] != 0x1D5C) throw std::runtime_error("model.bin: bad magic");
  if (h[6] != 0) throw std::runtime_error("model.bin: PCA / AE projection cells are not PL-tree cells");
  Prep p;
  p.d_raw = h[2], p.n_sel = h[3];
  auto f = (const float*)(h + 8);
  p.mean.assign(f, f + p.d_raw), p.scale.assign(f + p.d_raw, f + 2 * p.d_raw);
  auto s = (const int32_t*)(f + 2 * p.d_raw);
  p.sel.assign(s, s + p.n_sel);
  auto t = slurp(cell + "/pl/thr.bin");
  auto ti = (const int32_t*)t.data();
  if (ti[0] != p.n_sel) throw std::runtime_error("thr.bin: feature count differs from model.bin");
  if (p.n_sel > NF) throw std::runtime_error("more than 40 features");
  p.cmp = ti[1];
  p.off.assign(ti + 2, ti + 2 + p.n_sel + 1);
  auto td = (const double*)(ti + 2 + p.n_sel + 1);
  p.thr.assign(td, td + p.off.back());
  return p;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) return std::fprintf(stderr, "usage: %s CELL [loop_secs]\n", argv[0]), 2;
  const std::string cell = argv[1];
  Prep prep = load_prep(cell);
  auto Xb = slurp(cell + "/c/X.f32"), yb = slurp(cell + "/c/y.i32"), pb = slurp(cell + "/pl/pred.i32");
  const size_t n = yb.size() / 4, d = prep.d_raw;
  if (Xb.size() != n * d * 4 || pb.size() != yb.size()) return std::fprintf(stderr, "size mismatch\n"), 1;
  auto X = (const float*)Xb.data();
  auto yi = (const int32_t*)yb.data(), pref = (const int32_t*)pb.data();
  std::string img_path = cell + "/pl/image_multi.u64";
  if (!std::ifstream(img_path)) img_path = cell + "/pl/image_single.u64";
  auto img = slurp(img_path);

  int mem = open("/dev/mem", O_RDWR | O_SYNC);
  if (mem < 0) return std::perror("/dev/mem"), 1;
  void* rp = mmap(nullptr, 0x1000, PROT_READ | PROT_WRITE, MAP_SHARED, mem, KERNEL);
  if (rp == MAP_FAILED) return std::perror("mmap kernel"), 1;
  auto r = (volatile uint32_t*)rp;
  if (!(r[CTRL] & 0x4)) return std::fprintf(stderr, "kernel not idle: is a pltrees overlay loaded?\n"), 1;

  auto call = [&](const Buf& in, const Buf& out, int mode, uint32_t n_words, uint32_t n_rows) {
    r[IN_LO] = (uint32_t)in.phys, r[IN_HI] = (uint32_t)(in.phys >> 32);
    r[OUT_LO] = (uint32_t)out.phys, r[OUT_HI] = (uint32_t)(out.phys >> 32);
    r[MODE] = mode, r[N_WORDS] = n_words, r[N_ROWS] = n_rows;
    r[CTRL] = 1;
    while (!(r[CTRL] & 0x2)) {}
  };
  // load the model image once (not timed): the image's ENGINES / DEPTH must match the loaded overlay's build
  Buf bimg = alloc(mem, img.size()), in1 = alloc(mem, ROW_WORDS * 8), out1 = alloc(mem, 4);
  Buf in = alloc(mem, n * ROW_WORDS * 8), out = alloc(mem, n * 4);
  put32(bimg, 0, (const uint32_t*)img.data(), img.size() / 4);
  call(bimg, out1, 0, img.size() / 8, 0);

  uint32_t w[2 * ROW_WORDS];
  auto one = [&](size_t i) {
    prep.bins(X + i * d, w);
    put32(in1, 0, w, 2 * ROW_WORDS);
    call(in1, out1, 1, 0, 1);
    return (int64_t)((volatile int32_t*)out1.p)[0];
  };
  for (int i = 0; i < 20; i++) one(0);
  volatile int64_t sink = 0;
  if (argc == 3) return power_loop(n, std::atof(argv[2]), [&](size_t i) { sink += one(i); });

  std::vector<int64_t> pred(n), y(yi, yi + n);
  std::vector<double> e2e(n), run_ms(n), pre_ms(n);
  for (size_t i = 0; i < n; i++) {
    double t0 = now_ms();
    prep.bins(X + i * d, w);
    double t1 = now_ms();
    put32(in1, 0, w, 2 * ROW_WORDS);
    double t2 = now_ms();
    call(in1, out1, 1, 0, 1);
    double t3 = now_ms();
    pred[i] = ((volatile int32_t*)out1.p)[0];
    e2e[i] = now_ms() - t0, run_ms[i] = t3 - t2, pre_ms[i] = t1 - t0;
  }
  double t0 = now_ms();
  for (size_t i = 0; i < n; i++) one(i);
  double pass = now_ms() - t0;

  // whole split in one kernel call: bins on the PS first (timed separately), then the PL alone
  t0 = now_ms();
  for (size_t i = 0; i < n; i++) prep.bins(X + i * d, w), put32(in, i * 2 * ROW_WORDS, w, 2 * ROW_WORDS);
  double batch_pre = now_ms() - t0;
  for (size_t i = 0; i < n; i++) ((volatile int32_t*)out.p)[i] = -1;
  t0 = now_ms();
  call(in, out, 1, 0, n);
  double batch = now_ms() - t0;
  size_t same = 0, agree = 0;
  for (size_t i = 0; i < n; i++) same += ((volatile int32_t*)out.p)[i] == pred[i], agree += pred[i] == pref[i];
  if (same != n) std::fprintf(stderr, "WARNING: batch pass disagrees with per-row pass on %zu rows\n", n - same);
  if (agree != n) std::fprintf(stderr, "WARNING: %zu rows differ from the exporter's integer model\n", n - agree);

  double pm = std::accumulate(pre_ms.begin(), pre_ms.end(), 0.0) / n;
  char extra[400];  // macro-F1 and benign recall: report() (psc_eval)
  std::snprintf(extra, sizeof extra,
                ", \"pre_ms_mean\": %.6f, \"agree_export\": %.6f, \"mismatch_export\": %zu, \"batch_rows_per_s\": %.1f, "
                "\"batch_ms\": %.3f, \"batch_pre_ms\": %.3f, \"batch_matches_rows\": %s, \"image\": \"%s\"",
                pm, (double)agree / n, n - agree, n / batch * 1e3, batch, batch_pre, same == n ? "true" : "false",
                img_path.substr(img_path.rfind('/') + 1).c_str());
  int rc = report("pltree_cpp", pred, y, e2e, run_ms, pass, extra);
  return agree == n && same == n ? rc : 1;
}
