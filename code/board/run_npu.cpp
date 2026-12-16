// RUNS ON THE KV260 (overlay zu_npu_ip_1104). C++ counterpart of run_npu.py: float CPU tensors in and out, the
// runner quantizes and lays out on the ARM exactly as the Python path does, no interpreter in the loop, and the PS
// pre-processing (ps_c.c, -DPS_C_LIB) on each raw row inside the timed step.
//
//   gcc -O3 -mcpu=cortex-a53 -ffp-contract=off -DPS_C_LIB -c ps_c_eval.c -o ps_c_lib.o
//   g++ -O3 -mcpu=cortex-a53 -std=c++17 -o run_npu run_npu.cpp ps_c_lib.o -lvart_ml_runner -lm
//   source /etc/vai.sh ""; export NPU_XCLBIN_PATH=... NPU_IP=ZU_NPU_IP_1104
//   ./run_npu SNAPSHOT_DIR CELL/c > npu_cpp.json
//   ./run_npu SNAPSHOT_DIR CELL/c SECS     (power.sh: the e2e step looped, see power_loop)
#include <vart_ml_runner/vart_runner_factory.hpp>  // not vart_ml_runner.hpp: it needs nlohmann/json, absent on the image

#include "npy.hpp"

using vart::TensorDirection, vart::TensorType;

int main(int argc, char** argv) {
  if (argc != 3 && argc != 4) return std::fprintf(stderr, "usage: %s SNAPSHOT CELL/c [loop_secs]\n", argv[0]), 2;
  auto r = vart::RunnerFactory::create_runner(vart::RunnerType::VAIML, argv[1], {{"npu_only", false}});
  auto ii = r->get_tensors_info(TensorDirection::INPUT, TensorType::CPU),
       oi = r->get_tensors_info(TensorDirection::OUTPUT, TensorType::CPU);
  if (ii.size() != 1 || oi.size() != 1 || ii[0].data_type != vart::DataType::FLOAT32 ||
      oi[0].data_type != vart::DataType::FLOAT32)
    return std::fprintf(stderr, "want 1 float32 input and output\n"), 1;
  const size_t d = ii[0].size, k = oi[0].size;

  const Cell c(argv[2]);
  const size_t n = c.n;
  // deploy_npu.py adds one zero input column to some nets (vaisw CHANNEL_PAD): psc_prep fills the first c.d values
  // of a zeroed buffer and the last one stays 0
  if (c.d != d && c.d + 1 != d) return std::fprintf(stderr, "pre-processing gives %zu features, NPU wants %zu\n", c.d, d), 1;
  size_t n_cls = *std::max_element(c.y.begin(), c.y.end()) + 1;
  if (k != n_cls) return std::fprintf(stderr, "NPU output has %zu values for %zu classes (padded?)\n", k, n_cls), 1;

  // (1,1,1,d): NCHW and NHWC are the same bytes because C = H = 1, so rows go in as they are
  std::vector<float> xin(d), yout(k);
  std::vector<std::vector<vart::NpuTensor>> in{{vart::NpuTensor(ii[0], xin.data(), vart::MemoryType::USER_POINTER_NON_CMA)}},
      out{{vart::NpuTensor(oi[0], yout.data(), vart::MemoryType::USER_POINTER_NON_CMA)}};
  auto exec = [&] { if (r->execute(in, out) != vart::StatusCode::SUCCESS) throw std::runtime_error("execute failed"); };
  auto argmax = [&] { return (int64_t)(std::max_element(yout.begin(), yout.end()) - yout.begin()); };

  for (int i = 0; i < 20; i++) c.prep(0, xin.data()), exec();
  volatile int64_t sink = 0;
  if (argc == 4)
    return power_loop(n, std::atof(argv[3]), [&](size_t i) { c.prep(i, xin.data()), exec(), sink += argmax(); });
  std::vector<int64_t> pred(n), again(n);
  std::vector<double> e2e(n), run(n);
  for (size_t i = 0; i < n; i++) {
    double t0 = now_ms();
    c.prep(i, xin.data());  // PS pre-processing
    double t1 = now_ms();
    exec();  // includes the runner's ARM-side quantize + layout, as in run_npu.py
    double t2 = now_ms();
    pred[i] = argmax();
    e2e[i] = now_ms() - t0, run[i] = t2 - t1;
  }
  double t0 = now_ms();
  for (size_t i = 0; i < n; i++) c.prep(i, xin.data()), exec(), again[i] = argmax();
  double pass = now_ms() - t0;
  return report("npu_cpp", pred, c.y, e2e, run, pass, c.checks(pred, again));
}
