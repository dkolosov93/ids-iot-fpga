// RUNS ON THE KV260 (overlay dpu_b4096, HP 300 MHz). C++ counterpart of run_dpu.py: same quantization, no
// interpreter in the loop, and the PS pre-processing (ps_c.c, -DPS_C_LIB) on each raw row inside the timed step.
// Headers: a Vitis AI 3.5 inc/ directory on the board (DPU_INC in bench.sh / power.sh).
//
//   gcc -O3 -mcpu=cortex-a53 -ffp-contract=off -DPS_C_LIB -c ps_c_eval.c -o ps_c_lib.o
//   g++ -O3 -mcpu=cortex-a53 -std=c++17 -I$DPU_INC -o run_dpu run_dpu.cpp ps_c_lib.o \
//       -lvitis_ai_library-runner_helper -lvart-runner -lxir -lglog -lm
//   ./run_dpu cnn.xmodel CELL/c > dpu_cpp.json
//   ./run_dpu cnn.xmodel CELL/c SECS     (power.sh: the e2e step looped, see power_loop)
#include <cmath>
#include <vart/runner.hpp>
#include <vart/runner_helper.hpp>
#include <xir/graph/graph.hpp>

#include "npy.hpp"

int main(int argc, char** argv) {
  if (argc != 3 && argc != 4) return std::fprintf(stderr, "usage: %s cnn.xmodel CELL/c [loop_secs]\n", argv[0]), 2;
  auto g = xir::Graph::deserialize(argv[1]);
  std::vector<const xir::Subgraph*> dpu;
  for (auto s : g->get_root_subgraph()->children_topological_sort())
    if (s->has_attr("device") && s->get_attr<std::string>("device") == "DPU") dpu.push_back(s);
  if (dpu.size() != 1) return std::fprintf(stderr, "expected 1 DPU subgraph, got %zu\n", dpu.size()), 1;
  auto r = vart::Runner::create_runner(dpu[0], "run");
  auto it = r->get_input_tensors()[0], ot = r->get_output_tensors()[0];
  const float scale = std::exp2f(it->get_attr<int>("fix_point"));
  auto ib = vart::alloc_cpu_flat_tensor_buffers({it}), ob = vart::alloc_cpu_flat_tensor_buffers({ot});
  std::vector<vart::TensorBuffer*> in{ib[0].get()}, out{ob[0].get()};
  auto origin = [](const xir::Tensor* t) { return std::vector<int>(t->get_shape().size(), 0); };
  auto* xi = reinterpret_cast<int8_t*>(ib[0]->data(origin(it)).first);
  auto* yo = reinterpret_cast<int8_t*>(ob[0]->data(origin(ot)).first);
  const size_t d = it->get_element_num(), k = ot->get_element_num();

  const Cell c(argv[2]);
  if (c.d != d) return std::fprintf(stderr, "pre-processing gives %zu features, DPU wants %zu\n", c.d, d), 1;
  const size_t n = c.n;
  std::vector<float> xs(d);

  // NHWC (1,1,d,1) == NCHW (1,1,1,d) in memory because C = 1; round half to even, like np.round
  auto quant = [&](size_t i) {
    c.prep(i, xs.data());
    for (size_t j = 0; j < d; j++) xi[j] = (int8_t)std::fmax(-128.f, std::fmin(127.f, std::nearbyintf(xs[j] * scale)));
  };
  auto argmax = [&] { return (int64_t)(std::max_element(yo, yo + k) - yo); };  // int8 logits share one scale
  auto exec = [&] {  // a failed job would leave the previous row's logits in yo
    auto job = r->execute_async(in, out);
    if (job.second != 0 || r->wait(job.first, -1) != 0) throw std::runtime_error("dpu execute failed");
  };

  for (int i = 0; i < 20; i++) quant(0), exec();
  volatile int64_t sink = 0;
  if (argc == 4) return power_loop(n, std::atof(argv[3]), [&](size_t i) { quant(i), exec(), sink += argmax(); });
  std::vector<int64_t> pred(n), again(n);
  std::vector<double> e2e(n), run(n);
  for (size_t i = 0; i < n; i++) {
    double t0 = now_ms();
    quant(i);  // PS pre-processing + INT8 quantisation
    double t1 = now_ms();
    exec();  // run_ms = DPU call only; on the NPU the runner's own ARM quantize sits inside run_ms
    double t2 = now_ms();
    pred[i] = argmax();
    e2e[i] = now_ms() - t0, run[i] = t2 - t1;
  }
  double t0 = now_ms();
  for (size_t i = 0; i < n; i++) quant(i), exec(), again[i] = argmax();
  double pass = now_ms() - t0;
  return report("dpu_cpp", pred, c.y, e2e, run, pass, c.checks(pred, again));
}
