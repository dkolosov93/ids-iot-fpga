// RUNS ON THE KV260. Throughput of the one-flow step with 1..4 host threads on one accelerator (DPU or NPU), batch 1.
// Same step as run_dpu.cpp / run_npu.cpp (pre-processing + accelerator call + argmax); each thread has its own runner.
//   ./run_mt MODEL CELL/c THREADS SECS PRED_OUT [accel]    accel: inputs prepared beforehand, accelerator call only
#include <atomic>
#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#ifdef DPU
#include <vart/runner.hpp>
#include <vart/runner_helper.hpp>
#include <xir/graph/graph.hpp>
#else
#include <vart_ml_runner/vart_runner_factory.hpp>
#endif
#include "npy.hpp"

struct Acc {  // set(xs): host-side input; exec(): accelerator call; argmax()
  size_t d, k;
#ifdef DPU
  std::unique_ptr<vart::Runner> r;
  std::vector<std::unique_ptr<vart::TensorBuffer>> ib, ob;
  std::vector<vart::TensorBuffer*> in, out;
  int8_t *xi, *yo;
  float scale;
  explicit Acc(const xir::Subgraph* s) : r(vart::Runner::create_runner(s, "run")) {
    auto it = r->get_input_tensors()[0], ot = r->get_output_tensors()[0];
    scale = std::exp2f(it->get_attr<int>("fix_point"));
    ib = vart::alloc_cpu_flat_tensor_buffers({it}), ob = vart::alloc_cpu_flat_tensor_buffers({ot});
    in = {ib[0].get()}, out = {ob[0].get()};
    auto o = [](const xir::Tensor* t) { return std::vector<int>(t->get_shape().size(), 0); };
    xi = reinterpret_cast<int8_t*>(ib[0]->data(o(it)).first), yo = reinterpret_cast<int8_t*>(ob[0]->data(o(ot)).first);
    d = it->get_element_num(), k = ot->get_element_num();
    if (it->get_shape()[0] != 1) throw std::runtime_error("batch is not 1");
  }
  void set(const float* x) { for (size_t j = 0; j < d; j++) xi[j] = (int8_t)std::fmax(-128.f, std::fmin(127.f, std::nearbyintf(x[j] * scale))); }
  void exec() { auto j = r->execute_async(in, out); if (j.second != 0 || r->wait(j.first, -1) != 0) throw std::runtime_error("dpu"); }
#else
  std::shared_ptr<vart::Runner> r;
  std::vector<float> xi, yo;
  std::vector<std::vector<vart::NpuTensor>> in, out;
  explicit Acc(const char* snap) : r(vart::RunnerFactory::create_runner(vart::RunnerType::VAIML, snap, {{"npu_only", false}})) {
    auto ii = r->get_tensors_info(vart::TensorDirection::INPUT, vart::TensorType::CPU), oi = r->get_tensors_info(vart::TensorDirection::OUTPUT, vart::TensorType::CPU);
    d = ii[0].size, k = oi[0].size, xi.resize(d), yo.resize(k);
    in = {{vart::NpuTensor(ii[0], xi.data(), vart::MemoryType::USER_POINTER_NON_CMA)}};
    out = {{vart::NpuTensor(oi[0], yo.data(), vart::MemoryType::USER_POINTER_NON_CMA)}};
  }
  void set(const float* x) { std::memcpy(xi.data(), x, d * sizeof(float)); }
  void exec() { if (r->execute(in, out) != vart::StatusCode::SUCCESS) throw std::runtime_error("npu"); }
#endif
  int32_t argmax() { return std::max_element(&yo[0], &yo[0] + k) - &yo[0]; }
};

int main(int argc, char** argv) {
  if (argc < 6) return 2;
  const int T = std::atoi(argv[3]);
  const double secs = std::atof(argv[4]);
  const bool accel = argc > 6;
#ifdef DPU
  auto g = xir::Graph::deserialize(argv[1]);
  const xir::Subgraph* sg = nullptr;
  for (auto s : g->get_root_subgraph()->children_topological_sort())
    if (s->has_attr("device") && s->get_attr<std::string>("device") == "DPU") sg = s;
  auto make = [&] { return std::make_unique<Acc>(sg); };
#else
  auto make = [&] { return std::make_unique<Acc>(argv[1]); };
#endif
  std::vector<std::unique_ptr<Acc>> acc;
  for (int t = 0; t < T; t++) acc.push_back(make());
  std::vector<int32_t> pred;
  std::vector<int64_t> y;
  { Cell c(argv[2]); y = c.y; pred.assign(c.n, -1); }
  std::atomic<int> ready{0}; std::atomic<bool> go{false}, stop{false};
  std::atomic<long> bad{0};
  std::vector<long> cnt(T);
  std::vector<std::thread> th;
  for (int t = 0; t < T; t++) th.emplace_back([&, t] {
    Cell c(argv[2]);  // per thread: ps_c.c's state is thread-local in this build
    Acc& a = *acc[t];
    const size_t n = c.n;
    std::vector<float> xs(a.d + 64), all;
    if (accel) { all.assign(n * a.d, 0); for (size_t i = t; i < n; i += T) c.prep(i, xs.data()), std::memcpy(&all[i * a.d], xs.data(), c.d * 4); }
    auto step = [&](size_t i) { if (accel) a.set(&all[i * a.d]); else c.prep(i, xs.data()), a.set(xs.data()); a.exec(); return a.argmax(); };
    for (int i = 0; i < 20; i++) step(t);
    ready++; while (!go) std::this_thread::yield();
    long k = 0;
    for (size_t i = t; !stop; i = i + T < n ? i + T : t, k++) { int32_t p = step(i); if (pred[i] < 0) pred[i] = p; else if (pred[i] != p) bad++; }
    cnt[t] = k;
  });
  while (ready < T) std::this_thread::yield();
  double t0 = now_ms(); go = true;
  std::this_thread::sleep_for(std::chrono::duration<double>(secs));
  stop = true; for (auto& x : th) x.join();
  double el = (now_ms() - t0) / 1e3;
  long tot = 0, hit = 0, seen = 0;
  for (long c : cnt) tot += c;
  for (size_t i = 0; i < y.size(); i++) seen += pred[i] >= 0, hit += pred[i] == y[i];
  std::ofstream(argv[5], std::ios::binary).write((char*)pred.data(), pred.size() * 4);
  std::printf("{\"threads\": %d, \"mode\": \"%s\", \"rows_per_s\": %.1f, \"rows\": %ld, \"covered\": %ld, \"accuracy\": %.6f, \"unstable\": %ld}\n",
              T, accel ? "accel" : "e2e", tot / el, tot, seen, (double)hit / y.size(), bad.load());
}
