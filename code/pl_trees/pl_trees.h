// KV260 PL tree engine: ENGINES lock-step tree walkers, each with its own node memory
// (URAM), run-time loaded with an image from code/export_pl_trees.py. One source, two builds:
//   multi:  ENGINES=32, DEPTH=8192   (boosting + rf_pl / et_pl: every tree <= 2047 words; 2 URAM each)
//   single: ENGINES=1,  DEPTH=262144 (the unchanged dt cells: one tree of up to 189k nodes)
//
// Image (64-bit little-endian words), mode 0 (load):
//   w[0]  = magic 0x7EE5 | K << 16 | lane16 << 24 | n_feat << 32 | ENGINES << 40 (checked) | DEPTH log2 << 52
//   w[1]          = walk steps per row (upper bound over engines: sum over its trees of depth + 1 (+ K for forests))
//   w[2 .. KP+1]  = base[c] (int32 in the low bits; boosting init score, 0 for forests)
//   per engine e: 1 word n_roots, MAX_ROOTS words root address, DEPTH words of nodes
// Node word:
//   [63] = 0 internal: [62:57] feature, [56:41] threshold index j (go left iff bin <= j), [40:23] left, [22:5] right,
//          [4] / [3] left / right child is a forest probability row (not a node)
//   [63] = 1 leaf (boosting, dt): [61:56] class, [23:0] score (signed, ap_fixed<24,10> as an integer; dt: 1)
//   forest probability row: ceil(K / lanes) words, lanes of 8 (u8) or 16 (u16) bits, class c in word c / lanes,
//          lane c % lanes; read one class per cycle. Root table entries: [17:0] address, [18] the root is a row.
// Mode 1 (infer): n_rows rows of 10 words (40 x u16 bins, feature f in word f / 4, bits 16 (f % 4)); out[r] = class.
//   K = 1 (binary boosting): class = margin > 0. Otherwise argmax, lowest class wins ties.
#pragma once
#include <ap_int.h>

#ifndef ENGINES
#define ENGINES 32
#endif
#ifndef DEPTH
#define DEPTH 8192
#endif
#ifndef MAX_ROOTS
#define MAX_ROOTS 512
#endif
#define NF 40     // features, padded (CICIoT2023: 39)
#define KP 40     // classes, padded to 5 words of 8 lanes (task 34: 34)
#define ROW_WORDS (NF / 4)

typedef ap_uint<64> word_t;

void pl_trees(const word_t *in, int *out, int mode, int n_words, int n_rows);
