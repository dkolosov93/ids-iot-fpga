"""Exported board cells (models/board/task*/<cell>/, export_board.py + export_c.py) -> integer images for the KV260 PL
tree engine. Run on the training server after export_c.py:

    PYTHONPATH=code .venv/bin/python code/export_pl_trees.py                     # every PL cell
    PYTHONPATH=code .venv/bin/python code/export_pl_trees.py models/board/task8/none__xgb ...

Input encoding (exact): per used feature f the sorted unique thresholds t_f[0..m_f-1]; the PS sends
b_f = #{t <= x_f} (XGBoost, x < t) or #{t < x_f} (LightGBM / sklearn, x <= t), so every node "x ? t_f[j]" becomes the
integer test b_f <= j, bit-identical to the float walk. Leaves: boosting scores in ap_fixed<SCORE_W, SCORE_I>
(round half even), forest class probabilities as uint (2^LEAF_BITS - 1) * p, both summed as integers.

Per cell writes models/pl_trees/task{t}/<cell>/:
  model.npz   thr_off[d+1], thr[...] (f64, per feature, sorted; the PS bin tables), feat_used[d] (bool), cmp,
              node_feat / node_thr (j) / node_left / node_right (i32, -1 = leaf), node_val (i64: boost score or
              forest leaf row), node_cls (leaf class: boosting tree class, dt argmax), roots, base (i64[K]),
              leaf_prob (u8/u16 [n_leaves][K])
  image_{multi|single}.u64  the engine image (code/pl_trees/pl_trees.h), mode-0 load of the PL kernel
  thr.bin     the PS bin tables for code/board/run_pltree.cpp: i32 n_sel, cmp, thr_off[n_sel + 1]; f64 thr[thr_off[-1]]
  bins.u16    test split bin-encoded (n, d), what the PS sends the PL         (row-major, little endian)
  pred.i32    the integer model's predictions on it (the board must reproduce exactly these)
  meta.json   widths, sizes, worst-case on-chip words, accuracy of float vs integer model
"""
import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
from export_c import NODE, lgbm_trees, preprocess, xgb_trees

log = logging.getLogger(__name__)
FORESTS = {"rf", "et", "rf_small", "et_small", "dt", "rf_pl", "et_pl"}
SCORE_W, SCORE_I = 24, 10               # boosting leaves: the engine's 24-bit field; 18 bits flipped 0.5 % of task8 lgbm rows
WORD = 64                               # engine memory word (one node; forest leaves take ceil(K * bits / 64))
# the cells of the plan: the 10 that fit unchanged + the PL-sized twins (best FS, as exported by export_board.py)
CELLS = ["task2/lgbm_gain__xgb_hw", "task2/none__dt", "task2/none__lgbm", "task2/none__xgb",
         "task8/lgbm_gain__xgb_hw", "task8/none__dt", "task8/none__lgbm", "task8/none__xgb",
         "task34/lgbm_gain__xgb_hw", "task34/none__dt"]
PL_MODELS = {"rf_pl", "et_pl", "lgbm_pl", "xgb_pl"}


def leaf_bits(task: int) -> int:
    """Forest leaf probability width: 8 bits at tasks 8 / 34. (dt leaves store a class.)"""
    return 16 if task == 2 else 8


def float_nodes(clf, model: str):
    """(node array as export_c, roots, cmp, K, leaf_prob or None)."""
    if model in FORESTS:
        parts, probs, roots, off, loff = [], [], [], 0, 0
        for e in getattr(clf, "estimators_", [clf]):
            t = e.tree_
            leaf = t.children_left == -1
            v = t.value[leaf, 0, :].astype(np.float64)
            probs.append(v / v.sum(1, keepdims=True))
            n = np.zeros(t.node_count, NODE)
            n["val"] = np.where(leaf, np.cumsum(leaf) - 1 + loff, t.threshold)  # leaf: row of leaf_prob
            n["feat"] = np.where(leaf, -1, t.feature)
            n["left"] = np.where(leaf, -1, t.children_left + off)
            n["right"] = np.where(leaf, -1, t.children_right + off)
            parts.append(n)
            roots.append(off)
            off, loff = off + t.node_count, loff + int(leaf.sum())
        return np.concatenate(parts), np.asarray(roots, np.int32), 0, len(clf.classes_), np.concatenate(probs)
    lg = type(clf).__name__.startswith("LGBM")
    (nodes, roots), K = lgbm_trees(clf) if lg else xgb_trees(clf)
    node = np.zeros(len(nodes), NODE)
    node["val"], node["feat"], node["left"], node["right"] = zip(*nodes)
    return node, np.asarray(roots, np.int32), 0 if lg else 1, K, None


def walk(xb: np.ndarray, feat, thr, left, right, roots) -> np.ndarray:
    """Leaf node index per (row, tree) of the integer model: go left iff b[feat] <= thr."""
    rows, out = np.arange(len(xb)), np.empty((len(xb), len(roots)), np.int64)
    for i, r in enumerate(roots):
        idx = np.full(len(xb), r)
        while (feat[idx] >= 0).any():
            f = feat[idx]
            nxt = np.where(xb[rows, np.maximum(f, 0)] <= thr[idx], left[idx], right[idx])
            idx = np.where(f >= 0, nxt, idx)
        out[:, i] = idx
    return out


def export_cell(cell: Path, out_root: Path = Path("models/pl_trees")) -> dict:
    meta = json.loads((cell / "meta.json").read_text())
    pipe, X, y = joblib.load(cell / "pipeline.joblib"), np.load(cell / "X_test.npy"), np.load(cell / "y_test.npy")
    *_, Xp = preprocess(pipe, X)
    x = Xp.astype(np.float64)
    clf, model, task = pipe[-1], meta["model"], int(meta["task"])
    node, roots, cmp, K, prob = float_nodes(clf, model)
    split, d = node["feat"] >= 0, x.shape[1]
    # bin tables + integer thresholds
    thr_j, xb, tables, used = np.full(len(node), -1, np.int32), np.zeros(x.shape, np.int64), [], np.zeros(d, bool)
    for f in range(d):
        m = split & (node["feat"] == f)
        u = np.unique(node["val"][m])
        tables.append(u)
        if not len(u):
            continue
        used[f] = True
        thr_j[m] = np.searchsorted(u, node["val"][m])
        xb[:, f] = np.searchsorted(u, x[:, f], side="right" if cmp == 1 else "left")
    in_bits = int(np.ceil(np.log2(max(len(u) for u in tables) + 1)))
    assert in_bits <= 16, f"{cell}: {in_bits}-bit bins do not fit the uint16 input"
    L = walk(xb, node["feat"], thr_j, node["left"], node["right"], roots)
    ref = np.fromfile(cell / "c" / "pred.i32", "<i4")  # the A53 C runner's predictions (= the pipeline's)
    n_tr, Kc = len(roots), max(K, 1)
    tree_of = np.repeat(np.arange(n_tr), np.diff(np.r_[roots, len(node)]))  # trees are contiguous node ranges
    if prob is None:  # boosting: tree i adds to class i % K; base from the library's margin
        true = clf.predict(Xp, raw_score=True) if cmp == 0 else clf.predict(Xp, output_margin=True)
        Mf = np.zeros((len(x), Kc))
        for i in range(n_tr):
            Mf[:, i % Kc] += node["val"][L[:, i]]
        base_f = (true.reshape(len(x), Kc) - Mf).mean(0)
        q = lambda a: np.clip(np.round(np.asarray(a) * 2 ** (SCORE_W - SCORE_I)),
                              -2 ** (SCORE_W - 1), 2 ** (SCORE_W - 1) - 1).astype(np.int64)
        val, base = np.where(split, 0, q(np.where(split, 0, node["val"]))), q(base_f)
        node_cls, leaf_prob, lane16 = (tree_of % Kc).astype(np.int32), np.zeros((0, Kc), np.uint8), 0
        pf = Mf + base_f
        pf = (pf[:, 0] > 0).astype(int) if K == 1 else pf.argmax(1)
        score = f"ap_fixed<{SCORE_W},{SCORE_I}>"
    elif model == "dt":  # one tree: predict = argmax of its leaf, so the leaf stores that class (exact, 1 word)
        lc = prob.argmax(1)
        node_cls = np.where(split, 0, lc[np.where(split, 0, node["val"]).astype(np.int64)]).astype(np.int32)
        val, base, leaf_prob, lane16 = np.where(split, 0, 1).astype(np.int64), np.zeros(K, np.int64), np.zeros((0, K), np.uint8), 0
        pf = lc[node["val"][L[:, 0]].astype(np.int64)]
        score = "leaf class (argmax)"
    else:  # forest: per-leaf class probabilities as B-bit ints, summed over trees
        B = leaf_bits(task)
        leaf_prob = np.round(prob * (2 ** B - 1)).astype(np.uint8 if B == 8 else np.uint16)
        val, base, lane16 = np.where(split, 0, node["val"]).astype(np.int64), np.zeros(K, np.int64), int(B == 16)
        node_cls = np.zeros(len(node), np.int32)
        pf = prob[node["val"][L].astype(np.int64)].sum(1).argmax(1)
        score = f"u{B} leaf probs"
    # the integer model, exactly as the engine computes it (pl_trees.cpp)
    if leaf_prob.size:
        S = leaf_prob[val[L]].astype(np.int64).sum(1)
    else:
        S = np.tile(base, (len(x), 1))
        rows = np.arange(len(x))
        for i in range(n_tr):
            np.add.at(S, (rows, node_cls[L[:, i]]), val[L[:, i]])
    pred = (S[:, 0] > 0).astype(int) if K == 1 else S.argmax(1)  # argmax: first max (lowest class) wins
    assert (pf == ref).mean() > 0.999, f"{cell}: float re-walk agrees with c/pred.i32 on {(pf == ref).mean():.5f} only"
    assert d <= 40, d
    build = "single" if model == "dt" else "multi"
    img, pk = pack_image(node["feat"], thr_j, node["left"], node["right"], val, roots, node_cls, base, leaf_prob,
                         K, lane16, d, build)
    out = out_root / cell.parent.name / cell.name
    out.mkdir(parents=True, exist_ok=True)
    off = np.r_[0, np.cumsum([len(u) for u in tables])].astype(np.int32)
    np.savez(out / "model.npz", thr_off=off, thr=np.concatenate(tables), feat_used=used, cmp=cmp,
             node_feat=node["feat"].astype(np.int32), node_thr=thr_j, node_left=node["left"].astype(np.int32),
             node_right=node["right"].astype(np.int32), node_val=val, node_cls=node_cls, roots=roots, base=base,
             leaf_prob=leaf_prob)
    img.astype("<u8").tofile(out / f"image_{build}.u64")
    write_thr_bin(out / "thr.bin", cmp, off, np.concatenate(tables))
    xb.astype("<u2").tofile(out / "bins.u16")
    pred.astype("<i4").tofile(out / "pred.i32")
    info = dict(task=task, cell=cell.name, model=model, K=len(meta["classes"]), trees=n_tr, nodes=int(len(node)),
                max_depth=int(max(_depth(node, r) for r in roots)), n_feat=d, in_bits=in_bits,
                thresholds=int(off[-1]), cmp=cmp, score=score, **pk, acc_float=float((pf == y).mean()),
                acc_int=float((pred == y).mean()), agree_int_vs_float=float((pred == pf).mean()),
                agree_int_vs_c=float((pred == ref).mean()))
    (out / "meta.json").write_text(json.dumps(info, indent=1))
    log.info("%s", info)
    return info


BUILDS = {"multi": (32, 8192, 512), "single": (1, 262144, 2)}  # (ENGINES, DEPTH, MAX_ROOTS), code/pl_trees/pl_trees.h
KP, MAGIC = 40, 0x7EE5


def pack_image(feat, thr, left, right, val, roots, node_cls, base, leaf_prob, K: int, lane16: int, n_feat: int,
               build: str) -> tuple[np.ndarray, dict]:
    """Engine image (pl_trees.h). Trees are contiguous node ranges [roots[i], roots[i+1]); each goes whole to one
    engine (greedy: most cycles first, onto the engine with the fewest cycles that still has room). Boosting / dt:
    nodes in their original order, leaves are words. Forests: internal nodes, then the leaves' probability rows."""
    E, D, R = BUILDS[build]
    lanes = 4 if lane16 else 8
    lw = -(-K // lanes) if leaf_prob.size else 0
    ends = np.r_[roots[1:], len(feat)]
    trees = []
    for i, (a, b) in enumerate(zip(roots, ends)):
        leaf = feat[a:b] < 0
        # forests: no leaf words, the parent's child pointer goes straight to the probability row (flag bits 4 / 3)
        words = int((~leaf).sum()) + int(leaf.sum()) * lw if lw else (b - a)
        trees.append((i, a, b, words, _depth_range(feat, left, right, a) + 1 + (K if lw else 0)))  # row: 1 class / cycle
    load, cyc, eng = np.zeros(E, int), np.zeros(E, int), [[] for _ in range(E)]
    for i, a, b, words, c in sorted(trees, key=lambda t: -t[4]):
        ok = [e for e in range(E) if load[e] + words <= D and len(eng[e]) < R]
        assert ok, f"tree {i} ({words} words) does not fit any engine of {build}"
        e = min(ok, key=lambda e: (cyc[e], load[e]))
        eng[e].append((i, a, b, load[e]))
        load[e] += words
        cyc[e] += c
    img = np.zeros(2 + KP + E * (1 + R + D), np.uint64)
    img[0] = np.uint64(MAGIC | K << 16 | lane16 << 24 | n_feat << 32 | E << 40 | int(np.log2(D)) << 52)
    img[1] = int(cyc.max())  # the kernel's fixed walk trip count
    img[2:2 + K] = np.asarray(base, np.int64).astype(np.int32).astype(np.uint32)
    shift = 16 if lane16 else 8
    for e in range(E):
        o = 2 + KP + e * (1 + R + D)
        img[o] = len(eng[e])
        m = img[o + 1 + R: o + 1 + R + D]
        for s, (i, a, b, off) in enumerate(eng[e]):
            g_all = np.arange(a, b)
            is_leaf = feat[a:b] < 0
            addr = np.empty(b - a, np.int64)
            if lw:  # internal nodes first, then one lw-word row per leaf
                n_int = int((~is_leaf).sum())
                addr[~is_leaf] = off + np.arange(n_int)
                addr[is_leaf] = off + n_int + lw * np.arange(int(is_leaf.sum()))
            else:
                addr[:] = off + np.arange(b - a)
            loc = lambda g: int(addr[g - a])
            leafbit = lambda g: int(lw > 0 and feat[g] < 0)
            img[o + 1 + s] = np.uint64(loc(a) | leafbit(a) << 18)  # root entry: bit 18 = the root is a leaf row
            for g in g_all:
                if feat[g] >= 0:
                    w = (int(feat[g]) << 57) | (int(thr[g]) << 41) | (loc(left[g]) << 23) | (loc(right[g]) << 5) \
                        | (leafbit(left[g]) << 4) | (leafbit(right[g]) << 3)
                    m[loc(g)] = np.uint64(w)
                elif lw == 0:
                    m[loc(g)] = np.uint64((1 << 63) | (int(node_cls[g]) << 56) | (int(val[g]) & 0xFFFFFF))
                else:
                    p = leaf_prob[int(val[g])]
                    for k in range(lw):
                        m[loc(g) + k] = np.uint64(sum(int(v) << (k2 * shift)
                                                      for k2, v in enumerate(p[k * lanes:(k + 1) * lanes])))
    assert lw or np.abs(np.asarray(val)[feat < 0]).max() < 2 ** 23, "leaf score overflows 24 bits"
    return img, dict(build=build, engines_used=int((load > 0).sum()), words_max=int(load.max()),
                     words_total=int(load.sum()), cycles_max=int(cyc.max()), cycles_mean=float(cyc[load > 0].mean()))


def write_thr_bin(path: Path, cmp: int, thr_off: np.ndarray, thr: np.ndarray) -> None:
    n_sel = len(thr_off) - 1
    path.write_bytes(np.array([n_sel, cmp], "<i4").tobytes() + np.asarray(thr_off, "<i4").tobytes()
                     + np.asarray(thr, "<f8").tobytes())


def _depth_range(feat, left, right, r: int) -> int:
    best, stack = 0, [(r, 0)]
    while stack:
        i, dd = stack.pop()
        if feat[i] < 0:
            best = max(best, dd)
        else:
            stack += [(left[i], dd + 1), (right[i], dd + 1)]
    return best


def _depth(node, r: int) -> int:
    best, stack = 0, [(r, 0)]
    while stack:
        i, dd = stack.pop()
        if node["feat"][i] < 0:
            best = max(best, dd)
        else:
            stack += [(node["left"][i], dd + 1), (node["right"][i], dd + 1)]
    return best


def main(*cells: Path) -> None:
    logging.basicConfig(level=logging.INFO)
    todo = cells or [Path("models/board") / c for c in CELLS] + sorted(
        c for c in Path("models/board").glob("task*/*") if c.name.split("__")[-1] in PL_MODELS)
    rows = [export_cell(c) for c in todo]
    Path("models/pl_trees").mkdir(parents=True, exist_ok=True)
    Path("models/pl_trees/cells.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
