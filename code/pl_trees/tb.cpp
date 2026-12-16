// C simulation: load a cell's image (export_pl_trees.py), classify its first N bin-encoded test rows, compare with
// the exporter's integer predictions. argv: image.u64 bins.u16 pred.i32 n_feat [N]. Exit 1 on any mismatch.
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "pl_trees.h"

template <class T>
static std::vector<T> slurp(const char *p) {
  FILE *f = fopen(p, "rb");
  if (!f) { perror(p); exit(2); }
  fseek(f, 0, SEEK_END);
  long n = ftell(f) / sizeof(T);
  fseek(f, 0, SEEK_SET);
  std::vector<T> v(n);
  if (fread(v.data(), sizeof(T), n, f) != (size_t)n) exit(2);
  fclose(f);
  return v;
}

int main(int argc, char **argv) {
  if (argc < 5) { fprintf(stderr, "usage: tb image.u64 bins.u16 pred.i32 n_feat [N]\n"); return 2; }
  auto img = slurp<unsigned long long>(argv[1]);
  auto bins = slurp<unsigned short>(argv[2]);
  auto pred = slurp<int>(argv[3]);
  int d = atoi(argv[4]), n = (int)pred.size();
  if (argc > 5 && atoi(argv[5]) < n) n = atoi(argv[5]);
  std::vector<word_t> in(img.begin(), img.end());
  std::vector<int> out(n);
  pl_trees(in.data(), out.data(), 0, (int)in.size(), 0);
  std::vector<word_t> rows((size_t)n * ROW_WORDS, 0);
  for (int r = 0; r < n; r++)
    for (int f = 0; f < d; f++) rows[(size_t)r * ROW_WORDS + f / 4](16 * (f % 4) + 15, 16 * (f % 4)) = bins[(size_t)r * d + f];
  pl_trees(rows.data(), out.data(), 1, 0, n);
  int bad = 0;
  for (int r = 0; r < n; r++) bad += out[r] != pred[r];
  printf("{\"rows\": %d, \"mismatch\": %d}\n", n, bad);
  return bad != 0;
}
