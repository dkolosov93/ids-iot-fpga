"""Exported board cells -> flat binaries for the C PS runner (board/ps_c.c). Run after export_board.py:

    PYTHONPATH=code .venv/bin/python code/export_c.py            # every models/board/task*/*/ cell

Per cell writes c/{model.bin, X.f32, y.i32, pred.i32 (the pipeline), ref.i32 (this reference)}: scaler + feature selection + either the tree ensemble
(LightGBM / XGBoost, every tree flattened into one node array), a sklearn forest / decision tree (leaves point at
rows of class fractions) or the cnn (BatchNorm folded into the convs).
A numpy re-implementation of exactly what ps_c.c computes must reproduce the pipeline's predictions here, so the
board only has to match this file, not the Python libraries.

model.bin, little-endian:
  i32[8]  magic, kind (0 trees, 1 cnn, 2 forest, 3 linear, 4 gnb, 5 svc, 6 knn, 7 dense; | 0x100 = signed log1p,
          sign(x) log1p(|x|), on the raw features before the scaler: the nets' "log1p" step), d_raw, n_sel, n_classes, cmp (0: x <= thr LightGBM, 1: x < thr XGBoost), n_proj, proj64
  f32 mean[d_raw], f32 scale[d_raw], i32 sel[n_sel]
  n_proj dense layers (PCA: 1, autoencoder encoder: 2, ReLU between), same layout as the dense kind:
         per layer i32 in, out, f32 W[in][out] (transposed), b[out]; the classifier reads the last layer's output
         (proj64 = 1, autoencoder or ExactPCA: W and b in f64, run in double, output rounded to f32)
  trees: i32 n_trees, n_nodes, K; i32 root[n_trees], cls[n_trees]; NODE[n_nodes]; f64 base[K]
         NODE = {f64 val (threshold, or leaf value); i32 feat (-1 = leaf), left, right, pad}
  forest: i32 n_trees, n_nodes, n_leaves, K; i32 root[n_trees]; NODE[n_nodes]; f64 prob[n_leaves][K]
         (x <= thr; a leaf has feat -1 and left = its prob row; predict = argmax of the mean prob over trees)
  linear: i32 R (1 = binary: class = score > 0), d; f64 W[R][d], b[R]          (LogisticRegression, LinearSVC)
  gnb:   i32 K, d; f64 theta[K][d], var[K][d], logprior[K]                      (GaussianNB)
  svc:   i32 kernel (1 poly, 2 rbf), degree, K, n_sv, d; f64 gamma, coef0; i32 n_support[K];
         f64 sv[n_sv][d], dual[K-1][n_sv], intercept[K(K-1)/2]  (libsvm one-vs-one votes, first max wins)
  knn:   i32 k, K, n, d; f32 X[d][n] (feature-major); i32 y[n]          (brute-force squared distance, majority vote, ties -> lowest)
  dense: i32 n_layers; per layer i32 in, out, f32 W[in][out] (transposed), b[out]; ReLU between layers   (MLP / DNN)
  cnn:   i32 n_layers, k; per layer i32 ci, co, f32 w[co][ci][k], f32 b[co]; i32 n_in, n_out, f32 W[n_out][n_in], b[n_out]
"""
import json
import logging
import re
import sys
from pathlib import Path

import joblib
import numpy as np
from libs.fs import ExactPCA
from sklearn.decomposition import PCA

log = logging.getLogger(__name__)
MAGIC = 0x1D5C
NODE = np.dtype([("val", "<f8"), ("feat", "<i4"), ("left", "<i4"), ("right", "<i4"), ("pad", "<i4")])


FORESTS = {"rf", "et", "rf_small", "et_small", "dt", "rf_pl", "et_pl"}
KINDS = {"lr": 3, "svm_linear": 3, "nb": 4, "svm_poly": 5, "svm_rbf": 5, "knn": 6, "mlp": 7, "dnn": 7}
C_MODELS = {"lgbm", "xgb", "xgb_hw", "lgbm_pl", "xgb_pl", "cnn"} | FORESTS | set(KINDS)
MAX_BIN = 1.5e9  # model.bin is read whole into the board's 3.4 GB RAM


def preprocess(pipe, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, bytes, int, int, np.ndarray]:
    """(mean, scale, sel, projection bytes, n_proj, proj64, X preprocessed). Selection FS: exactly as sklearn (float32
    subtract, divide, gather). PCA: one float32 dense layer after the scaler (BLAS summation order, so equal to the
    board's values within float rounding). Autoencoder (proj64 = 1): float64 layers in AESelector.transform's order,
    which ps_c.c repeats op for op, so the features are bit-identical."""
    sc, fs = pipe.named_steps["scale"], pipe.named_steps["fs"]
    # the nets' "log1p" step, as its own function, so the features stay bit-identical; X stays raw for pipe checks
    Xl = np.sign(X) * np.log1p(np.abs(X)) if "log1p" in pipe.named_steps else X
    mean, scale = sc.mean_.astype(np.float32), sc.scale_.astype(np.float32)
    if isinstance(fs, ExactPCA):  # float64 layer, the op order ExactPCA.transform and ps_c.c (proj64) share
        layers = [fs.layer()]
    elif isinstance(fs, PCA):
        assert not fs.whiten
        C = fs.components_.astype(np.float32)
        layers = [(C.T, (-fs.mean_.astype(np.float32) @ C.T).astype(np.float32))]  # (x - m) C^T = x C^T - m C^T
    elif type(fs).__name__ == "AESelector":
        layers = [(m.weight.detach().double().numpy().T, m.bias.detach().double().numpy())
                  for m in fs.enc_ if type(m).__name__ == "Linear"]
    else:
        layers = []
    sel = np.arange(X.shape[1]) if fs == "passthrough" or layers else fs.get_support(indices=True)
    Xp = ((Xl - mean) / scale)[:, sel]
    proj64 = int(type(fs).__name__ in ("AESelector", "ExactPCA"))
    if not layers:
        assert np.array_equal(Xp, pipe[:-1].transform(X)), "scaler + FS not reproduced"
    body = b""
    for li, (Wt, b) in enumerate(layers):
        Xp = Xp @ Wt + b
        if li < len(layers) - 1:
            Xp = np.maximum(Xp, 0)
        body += i32(*Wt.shape) + np.ascontiguousarray(Wt).tobytes() + b.tobytes()
    if proj64:  # the pipeline's own values: AESelector / ExactPCA.transform is the exact op order ps_c.c runs
        Xp = pipe[:-1].transform(X)
    if layers:
        ref = pipe[:-1].transform(X)
        assert np.allclose(Xp, ref, rtol=1e-4, atol=1e-4), f"projection off by {np.abs(Xp - ref).max()}"
    return mean, scale, sel.astype(np.int32), body, len(layers), proj64, Xp.astype(np.float32)


def lgbm_trees(clf) -> tuple[list, int]:
    dump = clf.booster_.dump_model()
    trees, nodes = [], []

    def walk(n: dict) -> int:
        i = len(nodes)
        nodes.append(None)
        if "leaf_value" in n:
            nodes[i] = (n["leaf_value"], -1, -1, -1)
        else:
            # numerical splits only, no NaN in the data, so default_left never fires
            assert n["decision_type"] == "<=" and n["missing_type"] == "None", n
            left, right = walk(n["left_child"]), walk(n["right_child"])
            nodes[i] = (n["threshold"], n["split_feature"], left, right)
        return i

    for t in dump["tree_info"]:
        trees.append(walk(t["tree_structure"]))
    return [nodes, trees], dump["num_tree_per_iteration"]


def xgb_trees(clf) -> tuple[list, int]:
    m = json.loads(clf.get_booster().save_raw("json"))["learner"]["gradient_booster"]["model"]
    trees, nodes = [], []
    for t in m["trees"]:
        off, L, R = len(nodes), t["left_children"], t["right_children"]
        trees.append(off)
        for j, (lc, rc) in enumerate(zip(L, R)):
            leaf = lc == -1  # leaves keep their value in split_conditions
            # JSON prints the float32 shortest-repr; back through float32 or a tie x == thr flips
            nodes.append((float(np.float32(t["split_conditions"][j])), -1 if leaf else t["split_indices"][j],
                          -1 if leaf else off + lc, -1 if leaf else off + rc))
    K = max(m["tree_info"]) + 1
    assert all(c == i % K for i, c in enumerate(m["tree_info"])), "trees not class-interleaved"
    return [nodes, trees], K


def tree_margins(Xp: np.ndarray, node: np.ndarray, roots: np.ndarray, K: int, cmp: int) -> np.ndarray:
    """What ps_c.c computes: per tree, walk to a leaf; tree i adds to class i % K."""
    x, rows, M = Xp.astype(np.float64), np.arange(len(Xp)), np.zeros((len(Xp), K))
    for i, r in enumerate(roots):
        idx = np.full(len(Xp), r)
        while (node["feat"][idx] >= 0).any():
            f = node["feat"][idx]
            xv, thr = x[rows, np.maximum(f, 0)], node["val"][idx]
            nxt = np.where(xv <= thr if cmp == 0 else xv < thr, node["left"][idx], node["right"][idx])
            idx = np.where(f >= 0, nxt, idx)
        M[:, i % K] += node["val"][idx]
    return M


def export_trees(clf, Xp: np.ndarray) -> tuple[bytes, int, np.ndarray]:
    lgbm = type(clf).__name__.startswith("LGBM")
    (nodes, roots), K = lgbm_trees(clf) if lgbm else xgb_trees(clf)
    cmp = 0 if lgbm else 1
    node = np.zeros(len(nodes), NODE)
    node["val"], node["feat"], node["left"], node["right"] = zip(*nodes)
    roots = np.asarray(roots, np.int32)
    M = tree_margins(Xp, node, roots, K, cmp)
    true = clf.predict(Xp, raw_score=True) if lgbm else clf.predict(Xp, output_margin=True)
    diff = true.reshape(len(Xp), K) - M
    base = diff.mean(0)  # init score / base_score, whatever form the library keeps it in
    assert np.abs(diff - base).max() < 1e-3, f"tree walk differs from the library: {np.abs(diff - base).max()}"
    M += base
    pred = (M[:, 0] > 0).astype(np.int64) if K == 1 else M.argmax(1)
    body = (np.array([len(roots), len(node), K], np.int32).tobytes() + roots.tobytes()
            + (np.arange(len(roots)) % K).astype(np.int32).tobytes() + node.tobytes() + base.astype("<f8").tobytes())
    return body, cmp, pred


def export_forest(clf, Xp: np.ndarray) -> tuple[bytes, np.ndarray]:
    """sklearn RandomForest / ExtraTrees / DecisionTree, as predict_proba: per tree the leaf's class counts divided by
    their sum, summed over trees in order, divided by the tree count; argmax, first max wins (as numpy)."""
    ests = getattr(clf, "estimators_", [clf])
    assert np.array_equal(clf.classes_, np.arange(len(clf.classes_))), "classes are not 0..K-1"
    parts, probs, roots, off, loff = [], [], [], 0, 0
    for e in ests:
        t = e.tree_
        leaf = t.children_left == -1
        v = t.value[leaf, 0, :].astype(np.float64)
        probs.append(v / v.sum(1, keepdims=True))
        node = np.zeros(t.node_count, NODE)
        node["val"] = np.where(leaf, 0.0, t.threshold)
        node["feat"] = np.where(leaf, -1, t.feature)
        node["left"] = np.where(leaf, np.cumsum(leaf) - 1 + loff, t.children_left + off)
        node["right"] = np.where(leaf, -1, t.children_right + off)
        parts.append(node)
        roots.append(off)
        off, loff = off + t.node_count, loff + int(leaf.sum())
    node, prob, roots = np.concatenate(parts), np.concatenate(probs), np.asarray(roots, np.int32)
    x, rows, P = Xp.astype(np.float64), np.arange(len(Xp)), np.zeros((len(Xp), prob.shape[1]))
    for r in roots:  # what ps_c.c computes
        idx = np.full(len(Xp), r)
        while (node["feat"][idx] >= 0).any():
            f = node["feat"][idx]
            nxt = np.where(x[rows, np.maximum(f, 0)] <= node["val"][idx], node["left"][idx], node["right"][idx])
            idx = np.where(f >= 0, nxt, idx)
        P += prob[node["left"][idx]]
    pred = (P / len(roots)).argmax(1)
    body = (np.array([len(roots), len(node), len(prob), prob.shape[1]], np.int32).tobytes() + roots.tobytes()
            + node.tobytes() + prob.astype("<f8").tobytes())
    return body, pred


def i32(*v) -> bytes:
    return np.array(v, np.int32).tobytes()


def f64(a) -> bytes:
    return np.ascontiguousarray(a, "<f8").tobytes()


def export_linear(clf, Xp: np.ndarray) -> tuple[bytes, np.ndarray]:
    W, b = clf.coef_.astype(np.float64), np.atleast_1d(clf.intercept_).astype(np.float64)
    x, S = Xp.astype(np.float64), np.zeros((len(Xp), len(W)))
    for j in range(W.shape[1]):  # ps_c.c linear() op for op: products in feature order, bias last (no BLAS reordering)
        S += x[:, j:j + 1] * W[:, j]
    S += b
    pred = (S[:, 0] > 0).astype(np.int64) if len(W) == 1 else S.argmax(1)
    return i32(*W.shape) + f64(W) + f64(b), pred


def export_gnb(clf, Xp: np.ndarray) -> tuple[bytes, np.ndarray]:
    th, var, lp = clf.theta_, clf.var_, np.log(clf.class_prior_)
    x = Xp.astype(np.float64)
    J = lp - 0.5 * np.log(2 * np.pi * var).sum(1) - 0.5 * (((x[:, None, :] - th) ** 2) / var).sum(2)
    return i32(*th.shape) + f64(th) + f64(var) + f64(lp), J.argmax(1)


def export_svc(clf, Xp: np.ndarray) -> tuple[bytes, np.ndarray]:
    """libsvm's own arrays (sklearn negates the public dual_coef_ / intercept_ for 2 classes)."""
    sv, dual, icpt, ns = clf.support_vectors_, clf._dual_coef_, clf._intercept_, clf.n_support_
    kern = {"poly": 1, "rbf": 2}[clf.kernel]
    g, c0, deg, K = float(clf._gamma), float(clf.coef0), int(clf.degree), len(ns)
    x = Xp.astype(np.float64)
    G = (g * x @ sv.T + c0) ** deg if kern == 1 else np.exp(-g * ((x[:, None, :] - sv) ** 2).sum(2))
    start, votes, p = np.r_[0, np.cumsum(ns)], np.zeros((len(x), K), int), 0
    for i in range(K):
        for j in range(i + 1, K):
            si, sj = slice(start[i], start[i + 1]), slice(start[j], start[j + 1])
            d = G[:, si] @ dual[j - 1, si] + G[:, sj] @ dual[i, sj] + icpt[p]
            votes[np.arange(len(x)), np.where(d > 0, i, j)] += 1
            p += 1
    body = i32(kern, deg, K, len(sv), sv.shape[1]) + f64([g, c0]) + i32(*ns) + f64(sv) + f64(dual) + f64(icpt)
    return body, votes.argmax(1)


def export_knn(clf, Xp: np.ndarray) -> tuple[bytes, np.ndarray]:
    Xf, yf, k = clf._fit_X.astype(np.float32), clf._y.astype(np.int32), clf.n_neighbors
    assert type(clf).__name__ == "ExactKNN", "k-NN cells must be refit with libs.models.ExactKNN"
    # ExactKNN is already the C arithmetic (float64, features in order, lowest-index ties); ps_c is checked against it
    return i32(k, len(clf.classes_), *Xf.shape) + np.ascontiguousarray(Xf.T).tobytes() + yf.tobytes(), clf.predict(Xp)


def export_dense(clf, Xp: np.ndarray) -> tuple[bytes, np.ndarray]:
    lin = [m for m in clf.net_ if type(m).__name__ == "Linear"]
    h, body = Xp.astype(np.float32), i32(len(lin))
    for li, m in enumerate(lin):
        W, b = m.weight.detach().numpy().astype(np.float32), m.bias.detach().numpy().astype(np.float32)
        h = h @ W.T + b
        if li < len(lin) - 1:
            h = np.maximum(h, 0)
        body += i32(W.shape[1], W.shape[0]) + np.ascontiguousarray(W.T).tobytes() + b.tobytes()
    return body, h.argmax(1)


def export_cnn(clf, Xp: np.ndarray) -> tuple[bytes, np.ndarray]:
    mods, layers = list(clf.net_.features), []
    for conv, bn in zip(mods[0::3], mods[1::3]):
        g = (bn.weight / (bn.running_var + bn.eps).sqrt()).detach().numpy()
        w = conv.weight.detach().numpy()[:, :, 0, :] * g[:, None, None]  # (co, ci, k)
        b = (conv.bias.detach().numpy() - bn.running_mean.numpy()) * g + bn.bias.detach().numpy()
        layers.append((w.astype(np.float32), b.astype(np.float32)))
    W, hb = clf.net_.head.weight.detach().numpy(), clf.net_.head.bias.detach().numpy()
    k = layers[0][0].shape[2]
    h = Xp.astype(np.float32)[:, None, :]  # (n, c, d)
    for w, b in layers:
        hp = np.pad(h, ((0, 0), (0, 0), (k // 2, k // 2)))
        h = np.maximum(sum(np.einsum("ncd,oc->nod", hp[:, :, t:t + h.shape[2]], w[:, :, t]) for t in range(k))
                       + b[None, :, None], 0)
    pred = (h.reshape(len(h), -1) @ W.T + hb).argmax(1)
    body = np.array([len(layers), k], np.int32).tobytes()
    for w, b in layers:
        body += np.array(w.shape[1::-1], np.int32).tobytes() + w.tobytes() + b.tobytes()
    body += np.array([W.shape[1], W.shape[0]], np.int32).tobytes() + W.astype(np.float32).tobytes()
    return body + hb.astype(np.float32).tobytes(), pred


def export_cell(cell: Path) -> None:
    pipe, X, y = joblib.load(cell / "pipeline.joblib"), np.load(cell / "X_test.npy"), np.load(cell / "y_test.npy")
    mean, scale, sel, proj, n_proj, proj64, Xp = preprocess(pipe, X)
    clf, py = pipe[-1], pipe.predict(X)
    meta = json.loads((cell / "meta.json").read_text())
    if meta["model"] == "cnn":
        kind, cmp, (body, pred) = 1, 0, export_cnn(clf, Xp)
    elif meta["model"] in FORESTS:
        kind, cmp, (body, pred) = 2, 0, export_forest(clf, Xp)
    elif meta["model"] in KINDS:
        kind, cmp = KINDS[meta["model"]], 0
        assert np.array_equal(clf.classes_, np.arange(len(clf.classes_))), "classes are not 0..K-1"
        fn = {3: export_linear, 4: export_gnb, 5: export_svc, 6: export_knn, 7: export_dense}[kind]
        body, pred = fn(clf, Xp)
    else:
        kind, (body, cmp, pred) = 0, export_trees(clf, Xp)
    agree = float((pred == py).mean())
    # boosted trees must match exactly; the rest may flip a near-tie (float summation order, BLAS, sklearn forests
    # summing trees from several threads, k-NN distance ties)
    # (with a PCA projection the features themselves differ from sklearn's in the last float bits); the AE projection
    # and k-NN are exact by construction (AESelector.transform, ExactKNN), so they must match exactly
    # forests: sklearn sums tree probabilities over threads, near-ties flip; linear: the reference sums in C order, sklearn via BLAS
    exact = kind == 6 or (proj64 and kind not in (2, 3))
    assert agree == 1.0 or (not exact and (kind != 0 or n_proj) and agree > 0.999), \
        f"{cell}: reference agrees on {agree:.5f} only"
    log1p = int("log1p" in pipe.named_steps) << 8
    head = np.array([MAGIC, kind | log1p, X.shape[1], len(sel), len(meta["classes"]), cmp, n_proj, proj64], np.int32)
    if len(body) > MAX_BIN:
        log.warning("%s: model.bin would be %.2f GB, over the board limit: skipped", cell, len(body) / 1e9)
        return
    out = cell / "c"
    out.mkdir(exist_ok=True)
    (out / "model.bin").write_bytes(head.tobytes() + mean.tobytes() + scale.tobytes() + sel.tobytes() + proj + body)
    X.astype("<f4").tofile(out / "X.f32")
    y.astype("<i4").tofile(out / "y.i32")
    py.astype("<i4").tofile(out / "pred.i32")
    np.asarray(pred).astype("<i4").tofile(out / "ref.i32")  # this reference: ps_c must match it exactly for exact kinds
    log.info("%s: %s, reference agrees with the pipeline on %.5f, model.bin %.1f KB", cell,
             ("trees", "cnn", "forest", "linear", "gnb", "svc", "knn", "dense")[kind], agree, (out / "model.bin").stat().st_size / 1024)


FINN_ROOT = Path("models/finn")  # export_finn.py's output root


def finn_source(cell: Path) -> Path:
    """models/board/task8/relieff__mlp_finn300 -> models/finn/task8_relieff_mlp_finn (cnn: models/finn/task8_relieff).
    The suffix is the overlay clock in MHz (_finn300, _finn250)."""
    fs, m = re.sub(r"_finn\d+$", "", cell.name).split("__")
    return FINN_ROOT / (f"{cell.parent.name}_{fs}" + ("" if m == "cnn" else f"_{m}_finn"))


def export_prep(cell: Path) -> None:
    """FINN cell -> c/{model.bin (kind 8: pre-processing only), X.f32, y.i32, input_scale.f32}: run_finn runs the
    PS pre-processing (signed log1p + scaler + FS) on the raw rows inside its timed step, then quantises to INT8."""
    src = finn_source(cell)
    prep, X, y = joblib.load(src / "preprocess.joblib"), np.load(src / "X_test.npy"), np.load(src / "y_test.npy")
    pipe = type(prep)(list(prep.steps) + [("clf", "passthrough")])
    mean, scale, sel, proj, n_proj, proj64, Xp = preprocess(pipe, X)
    meta = json.loads((cell / "meta.json").read_text())
    s = np.float32(meta["input_scale"])
    q = lambda a: np.clip(np.round(a / s), -128, 127)
    same = float((q(Xp) == q(np.load(cell / "test_pre.npy").reshape(Xp.shape))).all(1).mean())
    assert same > 0.999, f"{cell}: INT8 codes of the C pre-processing match test_pre.npy on {same:.5f} of rows only"
    log1p = int("log1p" in prep.named_steps) << 8
    head = np.array([MAGIC, 8 | log1p, X.shape[1], len(sel), len(meta["classes"]), 0, n_proj, proj64], np.int32)
    out = cell / "c"
    out.mkdir(exist_ok=True)
    (out / "model.bin").write_bytes(head.tobytes() + mean.tobytes() + scale.tobytes() + sel.tobytes() + proj)
    X.astype("<f4").tofile(out / "X.f32")
    y.astype("<i4").tofile(out / "y.i32")
    s.tofile(out / "input_scale.f32")
    log.info("%s: pre-processing only (from %s), INT8 rows equal to test_pre.npy: %.5f", cell, src, same)


def needs_export(cell: Path, meta: dict) -> bool:
    """No c/model.bin, or one older than meta.json (cell re-exported). Raises on a model.bin built for another
    raw feature width (e.g. a 39-feature export left in a 36-feature cell)."""
    mb = cell / "c" / "model.bin"
    if not mb.exists():
        return True
    d_raw = int(np.fromfile(mb, "<i4", count=3)[2])
    if d_raw != len(meta["raw_features"]):
        raise ValueError(f"{cell}: c/model.bin has d_raw {d_raw}, meta.json {len(meta['raw_features'])} features: "
                         "stale cell, archive or re-export it")
    return (cell / "meta.json").stat().st_mtime > mb.stat().st_mtime


def main(*cells: Path) -> None:
    """No arguments: every models/board/task*/*/ cell without an up-to-date c/model.bin. Else just these cell dirs.
    --finn: the FINN cells (models/board/task*/*_finn<MHz>), pre-processing only."""
    logging.basicConfig(level=logging.INFO)
    if cells and str(cells[0]) == "--finn":
        for cell in sorted(Path("models/board").glob("task*/*_finn[0-9]*/")):
            export_prep(cell)
        return
    for cell in cells or sorted(Path("models/board").glob("task*/*/")):
        meta = json.loads((cell / "meta.json").read_text())
        if meta["model"] in C_MODELS and (cell / "pipeline.joblib").exists() and (needs_export(cell, meta) or cells):
            export_cell(cell)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
