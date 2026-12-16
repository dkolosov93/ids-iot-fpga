// See pl_trees.h for the image format. Vitis HLS 2025.2, xck26.
#include "pl_trees.h"

static word_t mem[ENGINES][DEPTH];
static ap_uint<19> roots[ENGINES][MAX_ROOTS];  // [17:0] address, [18] the root is a leaf row
static ap_uint<10> n_roots[ENGINES];
static ap_int<32> base[KP];
static ap_uint<6> K_reg;        // classes (1 = binary boosting margin)
static ap_uint<1> lane16_reg;   // forest leaf lanes: 0 = 8 x u8, 1 = 4 x u16
static ap_uint<20> steps_reg;   // walk iterations per row: the worst engine's bound (exporter)

static void load(const word_t *in, int n_words) {
  word_t h = in[0];
  K_reg = h(21, 16);
  lane16_reg = h[24];
  steps_reg = in[1](19, 0);
  int p = 2;
  for (int c = 0; c < KP; c++) base[c] = (ap_int<32>)in[p++](31, 0);
  for (int e = 0; e < ENGINES; e++) {
    n_roots[e] = in[p++](9, 0);
    for (int i = 0; i < MAX_ROOTS; i++) roots[e][i] = in[p++](18, 0);
    for (int a = 0; a < DEPTH; a++) {
#pragma HLS PIPELINE II = 1
      mem[e][a] = in[p++];
    }
  }
}

static int infer_row(const word_t *row) {
  ap_uint<16> x[NF];
#pragma HLS ARRAY_PARTITION variable = x complete
  for (int w = 0; w < ROW_WORDS; w++) {
#pragma HLS PIPELINE II = 1
    word_t v = row[w];
    for (int l = 0; l < 4; l++) x[w * 4 + l] = v(16 * l + 15, 16 * l);
  }
  const ap_uint<6> K = K_reg;
  const ap_uint<3> lanes_m1 = lane16_reg ? 3 : 7;

  // per engine: node address, tree slot, leaf-row mode (class counter c, lane ln), accumulators (registers, one
  // dynamic-index add per cycle per engine)
  ap_uint<18> addr[ENGINES];
  ap_uint<10> slot[ENGINES];
  bool mode[ENGINES], done[ENGINES];
  ap_uint<6> c[ENGINES];
  ap_uint<3> ln[ENGINES];
  ap_int<32> acc[ENGINES][KP];
#pragma HLS ARRAY_PARTITION variable = addr complete
#pragma HLS ARRAY_PARTITION variable = slot complete
#pragma HLS ARRAY_PARTITION variable = mode complete
#pragma HLS ARRAY_PARTITION variable = done complete
#pragma HLS ARRAY_PARTITION variable = c complete
#pragma HLS ARRAY_PARTITION variable = ln complete
#pragma HLS ARRAY_PARTITION variable = acc complete dim = 0
  for (int e = 0; e < ENGINES; e++) {
#pragma HLS UNROLL
    slot[e] = 0;
    c[e] = 0;
    ln[e] = 0;
    done[e] = n_roots[e] == 0;
    addr[e] = roots[e][0](17, 0);
    mode[e] = roots[e][0][18];
    for (int k = 0; k < KP; k++) acc[e][k] = 0;
  }

  // fixed trip count: a data-dependent exit would put the whole step on the loop-carried path
walk:
  for (ap_uint<20> it = 0; it < steps_reg; it++) {
#pragma HLS PIPELINE
    for (int e = 0; e < ENGINES; e++) {
#pragma HLS UNROLL
      if (done[e]) continue;
      word_t w = mem[e][addr[e]];
      bool next_tree = false, add = false;
      ap_uint<6> k = 0;
      ap_int<32> v = 0;
      if (mode[e]) {  // forest leaf row: one class per cycle
        ap_uint<6> sh = lane16_reg ? (ap_uint<6>)(ln[e] * 16) : (ap_uint<6>)(ln[e] * 8);
        word_t lanew = w >> sh;
        v = lane16_reg ? (int)lanew(15, 0) : (int)lanew(7, 0);
        k = c[e];
        add = true;
        c[e]++;
        if (c[e] == K) {
          next_tree = true;
          mode[e] = false;
        } else if (ln[e] == lanes_m1) {
          ln[e] = 0;
          addr[e]++;
        } else {
          ln[e]++;
        }
      } else if (!w[63]) {
        ap_uint<6> f = w(62, 57);
        ap_uint<16> t = w(56, 41);
        bool go_left = x[f] <= t;
        addr[e] = go_left ? (ap_uint<18>)w(40, 23) : (ap_uint<18>)w(22, 5);
        mode[e] = go_left ? w[4] : w[3];  // child is a forest leaf row
        c[e] = 0;
        ln[e] = 0;
      } else {
        k = w(61, 56);
        v = (ap_int<24>)w(23, 0);
        add = true;
        next_tree = true;
      }
      if (add) acc[e][k] += v;
      if (next_tree) {
        slot[e]++;
        if (slot[e] == n_roots[e]) {
          done[e] = true;
        } else {
          addr[e] = roots[e][slot[e]](17, 0);
          mode[e] = roots[e][slot[e]][18];
          c[e] = 0;
          ln[e] = 0;
        }
      }
    }
  }

  int best = 0;
  ap_int<32> best_s = 0;
reduce:
  for (int k = 0; k < KP; k++) {
#pragma HLS PIPELINE II = 1
    ap_int<32> s = base[k];
    for (int e = 0; e < ENGINES; e++) s += acc[e][k];
    if (k < K && (k == 0 || s > best_s)) {
      best = k;
      best_s = s;
    }
  }
  return K == 1 ? (int)(best_s > 0) : best;
}

void pl_trees(const word_t *in, int *out, int mode, int n_words, int n_rows) {
#pragma HLS INTERFACE m_axi port = in offset = slave bundle = gmem0 depth = 2048
#pragma HLS INTERFACE m_axi port = out offset = slave bundle = gmem1 depth = 2048
#pragma HLS INTERFACE s_axilite port = in
#pragma HLS INTERFACE s_axilite port = out
#pragma HLS INTERFACE s_axilite port = mode
#pragma HLS INTERFACE s_axilite port = n_words
#pragma HLS INTERFACE s_axilite port = n_rows
#pragma HLS INTERFACE s_axilite port = return
#pragma HLS ARRAY_PARTITION variable = mem complete dim = 1
#ifdef MEM_LAT3  // single build: 64 URAMs behind one address, register the read mux (II 3 -> more, dt walks <= 113 steps)
#pragma HLS BIND_STORAGE variable = mem type = ram_2p impl = uram latency = 3
#else
#pragma HLS BIND_STORAGE variable = mem type = ram_2p impl = uram
#endif
#pragma HLS ARRAY_PARTITION variable = roots complete dim = 1
#pragma HLS ARRAY_PARTITION variable = n_roots complete
#pragma HLS ARRAY_PARTITION variable = base complete
  if (mode == 0) {
    load(in, n_words);
    return;
  }
rows:
  for (int r = 0; r < n_rows; r++) out[r] = infer_row(in + r * ROW_WORDS);
}
