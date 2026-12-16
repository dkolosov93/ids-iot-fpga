// RUNS ON THE KV260 (overlay finn_ids<task>, built by FINN with Vivado 2025.2). C++ driver for a FINN zynq-iodma
// accelerator without PYNQ: the same register sequence as FINN's generated driver_base.py (execute_on_buffers /
// wait_until_finished), with an uncached reserved-memory pool instead of pynq.allocate.
//
//   gcc -O3 -mcpu=cortex-a53 -ffp-contract=off -DPS_C_LIB -c ps_c_eval.c -o ps_c_lib.o
//   g++ -O3 -mcpu=cortex-a53 -std=c++17 -o run_finn run_finn.cpp ps_c_lib.o -lm
//   xmutil unloadapp; xmutil loadapp finn3_8_none_dnn_300
//   ./run_finn CELL/c > finn_cpp.json     (root: /dev/mem; CELL/c from export_c.py --finn)
//
// Input: the raw rows of CELL/c, pre-processed on the PS by ps_c.c (signed log1p + scaler + FS) and quantised to INT8
// codes q = clamp(rint(x / scale), -128, 127) (scale: CELL/c/input_scale.f32, export_finn.py), both inside the timed
// path, 1 byte per feature (FINN's INT8 idt, rows packed back to back).
// Output: one uint8 class index per row (the TopK FINN puts in hardware).
// Prints the usual result line, with batch_rows_per_s added: all n rows in ONE DMA transfer (FINN's throughput_test).
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cmath>
#include <cstring>

#include "npy.hpp"

namespace {
constexpr uint64_t IDMA = 0xA0000000, ODMA = 0xA0001000;  // from the build's finn-accel.hwh
// IODMA s_axi_control (FINN driver_base.py): 0x00 ap_ctrl (bit0 start, bit1 done, bit2 idle), 0x10/0x14 buffer
// address low/high, 0x1C number of samples
constexpr int CTRL = 0x00, ADDR_LO = 0x10 / 4, ADDR_HI = 0x14 / 4, REPS = 0x1C / 4;

// DMA buffers: the top 16 MB of the NPU's reserved-memory carve-out (0x60000000 + 512 MB, `no-map`, see
// /proc/device-tree/reserved-memory/ddr0-npu_zynqmp@0). Free while the FINN overlay is loaded (one overlay at a time),
// never in Linux's linear map, so mapping it O_SYNC through /dev/mem is uncached and needs no flush / invalidate.
// (dma-buf from /dev/dma_heap/reserved would be the clean route, but pagemap hides dma-buf PFNs, so no address.)
constexpr uint64_t POOL = 0x60000000 + 0x1F000000, POOL_LEN = 16u << 20;

struct Buf {
  uint8_t* p;
  uint64_t phys;
};

Buf alloc(int mem, size_t len) {  // bump allocator over the pool, 4 KB aligned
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

// The pool is Device memory (/dev/mem, outside Linux's RAM): memcpy / memset fault there (unaligned stores, DC ZVA),
// so put_q copies aligned 32-bit words.
// INT8 input: quantise k floats into a word-padded host buffer (rint = round half to even, as np.round in
// export_finn.py), then copy it as aligned words; the pad bytes past k are never read by the DMA.
void put_q(const Buf& b, const float* src, size_t k, float scale, std::vector<int8_t>& tmp) {
  tmp.assign((k + 3) / 4 * 4, 0);
  for (size_t j = 0; j < k; j++) tmp[j] = (int8_t)std::fmin(127.f, std::fmax(-128.f, std::rint(src[j] / scale)));
  auto dst = (volatile uint32_t*)b.p;
  auto w = (const uint32_t*)tmp.data();
  for (size_t i = 0; i < tmp.size() / 4; i++) dst[i] = w[i];
}

volatile uint32_t* map_regs(int mem, uint64_t base) {
  void* p = mmap(nullptr, 0x1000, PROT_READ | PROT_WRITE, MAP_SHARED, mem, base);
  if (p == MAP_FAILED) throw std::runtime_error("mmap /dev/mem");
  return (volatile uint32_t*)p;
}

void arm(volatile uint32_t* r, uint64_t addr, uint32_t n) {
  r[ADDR_LO] = (uint32_t)addr, r[ADDR_HI] = (uint32_t)(addr >> 32), r[REPS] = n, r[CTRL] = 1;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) return std::fprintf(stderr, "usage: %s CELL/c [loop_secs]\n", argv[0]), 2;
  const Cell c(argv[1]);
  const size_t n = c.n, d = c.d;
  float scale = 0;
  FILE* f = std::fopen((std::string(argv[1]) + "/input_scale.f32").c_str(), "rb");
  if (!f || std::fread(&scale, sizeof scale, 1, f) != 1 || !(scale > 0)) return std::fprintf(stderr, "bad input_scale.f32\n"), 1;
  std::fclose(f);
  const size_t row = d;
  std::vector<int8_t> qbuf;
  std::vector<float> xs(d), all(n * d);
  auto put_row = [&](const Buf& b, size_t i) { c.prep(i, xs.data()), put_q(b, xs.data(), d, scale, qbuf); };

  int mem = open("/dev/mem", O_RDWR | O_SYNC);
  if (mem < 0) return std::perror("/dev/mem"), 1;
  auto idma = map_regs(mem, IDMA), odma = map_regs(mem, ODMA);
  if (!(odma[CTRL] & 0x4)) return std::fprintf(stderr, "output DMA not idle: is the finn overlay loaded?\n"), 1;

  Buf in1 = alloc(mem, row + 4), out1 = alloc(mem, 1), in = alloc(mem, n * row + 4), out = alloc(mem, n);
  auto run = [&](const Buf& i, const Buf& o, uint32_t cnt) {  // output DMA first, then input, as driver_base.py
    arm(odma, o.phys, cnt);
    arm(idma, i.phys, cnt);
    while (!(odma[CTRL] & 0x2)) {}
  };
  auto one = [&](size_t i) { put_row(in1, i), run(in1, out1, 1); return (int64_t)((volatile uint8_t*)out1.p)[0]; };

  for (int i = 0; i < 20; i++) one(0);
  volatile int64_t sink = 0;
  if (argc == 3) return power_loop(n, std::atof(argv[2]), [&](size_t i) { sink += one(i); });  // power.sh: one row at a time
  std::vector<int64_t> pred(n), again(n);
  std::vector<double> e2e(n), acc_ms(n);
  for (size_t i = 0; i < n; i++) {  // as the DPU / NPU runners: e2e = PS pre-processing + copy in + accelerator + read out
    double t0 = now_ms();
    put_row(in1, i);
    double t1 = now_ms();
    run(in1, out1, 1);
    double t2 = now_ms();
    pred[i] = ((volatile uint8_t*)out1.p)[0];
    e2e[i] = now_ms() - t0, acc_ms[i] = t2 - t1;
  }
  double t0 = now_ms();
  for (size_t i = 0; i < n; i++) again[i] = one(i);
  double pass = now_ms() - t0;

  for (size_t i = 0; i < n; i++) ((volatile uint8_t*)out.p)[i] = 0xFF;
  t0 = now_ms();
  for (size_t i = 0; i < n; i++) c.prep(i, all.data() + i * d);  // the whole split: pre-process, quantise, one transfer
  put_q(in, all.data(), n * d, scale, qbuf);
  run(in, out, n);
  double batch = now_ms() - t0;
  size_t same = 0;
  for (size_t i = 0; i < n; i++) same += ((volatile uint8_t*)out.p)[i] == pred[i];
  if (same != n) std::fprintf(stderr, "WARNING: batch pass disagrees with per-row pass on %zu rows\n", n - same);

  char extra[160];
  std::snprintf(extra, sizeof extra, ", \"batch_rows_per_s\": %.1f, \"batch_ms\": %.3f, \"batch_matches_rows\": %s",
                n / batch * 1e3, batch, same == n ? "true" : "false");
  return report("finn_cpp", pred, c.y, e2e, acc_ms, pass, extra + c.checks(pred, again));
}
