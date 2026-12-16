"""results/report/{cv,board}.csv and results/shap -> results/report/NAME.tex (one per table) and results/figs/ (figures)
(figures: make_figs.py).

Rerun after code/report_data.py refreshes the CSVs:  python3 code/paper/make_tables.py
Every table body is written to results/report/NAME.tex. If PAPER_TEX names a LaTeX file, the body is also replaced in
place between its "% <auto:NAME>" and "% </auto:NAME>" markers. In-text numbers: results/report/numbers.tex (\newcommand macros).
Cells not measured yet print as "WIP". Best cell per back-end: CV macro-F1 (best_key), never the board test fold.
Board rows that fail their runner's checks (board.csv ok = 0) are left out
of the best-cell, Pareto, rate and platform numbers and carry a dagger in the all-cells table; rows whose power
windows fail protocol v2 (power_ok = 0) print no power or energy.
"""
import csv
import math
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEX = ROOT / os.environ["PAPER_TEX"] if os.environ.get("PAPER_TEX") else None
FIGS = ROOT / "results" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)
TASKS = ["2", "8", "34"]
FS = ["none", "relieff", "lasso", "mrmr", "pca", "ae"]
FS_MAIN = ["none", "lasso", "ae"]  # main-text rows of Table "best model per FS"; all six in Table S1
FS_TEX = {"none": "None", "relieff": "ReliefF", "lasso": "LASSO", "mrmr": "mRMR", "pca": "PCA", "ae": "AE",
          "lgbm_gain": "Gain"}
MODELS = ["lr", "nb", "knn", "svm_linear", "svm_poly", "svm_rbf", "dt", "rf", "et", "xgb", "lgbm",
          "mlp", "dnn", "cnn", "mlp_finn", "dnn_finn", "cnn_finn"]
MODELS_MAIN = [m for m in MODELS if m not in ("nb", "knn", "svm_linear", "svm_poly", "svm_rbf")]  # rest: Table S1
MODEL_TEX = {"lr": "LR", "nb": "NB", "knn": "$k$-NN", "svm_linear": "SVM-lin", "svm_poly": "SVM-poly",
             "svm_rbf": "SVM-rbf", "dt": "DT", "rf": "RF", "et": "ET", "xgb": "XGBoost", "lgbm": "LightGBM",
             "mlp": "MLP", "dnn": "DNN", "cnn": "1-D CNN", "mlp_finn": "MLP-W4A4", "dnn_finn": "DNN-W4A4",
             "cnn_finn": "CNN-W4A4", "rf_small": "RF-small", "et_small": "ET-small", "xgb_hw": "XGBoost-small",
             "rf_pl": "RF-PL", "et_pl": "ET-PL", "lgbm_pl": "LightGBM-PL", "xgb_pl": "XGBoost-PL"}
# pre-declared comparison cell per task (speed / energy ratios between back-ends): the CV-best (macro-F1) FS of this
# model, chosen on the CV folds, never on the board test split
COMPARE_MODEL = "lgbm"
DROP = {"xgb_hw", "rf_small", "et_small"}  # measured, but not in the paper (RF-PL / ET-PL replace them)
RATE_F = (100, 3000)  # Table rate: target rates (rows/s) for Equation (1)
DEV = ["arm", "arm_c", "dpu", "npu", "finn", "pltree"]
# Table platform: what the back-end is (static); clock: FINN / PL trees from the board readback (board.csv clock_mhz)
PLATFORM = {"arm": ("4$\\times$ Cortex-A53 (PS)", "1.33 GHz", "float", "Python 3.12"),
            "arm_c": ("4$\\times$ Cortex-A53 (PS)", "1.33 GHz", "float", "GCC 13.4"),
            "dpu": ("B4096 DPU (PL)", "300 MHz", "INT8", "Vitis AI 3.5"),
            "npu": ("ZU\\_NPU\\_IP\\_1104 (PL)", "--", "INT8", "Vitis AI 6.2"),
            "finn": ("dataflow (PL)", None, "W4A4", "FINN v1.0.0-alpha"),
            "pltree": ("tree engine (PL)", None, "integer", "Vitis HLS 2025.2")}
TASK_WORD = {"2": "Two", "8": "Eight", "34": "ThirtyFour"}  # LaTeX macro names take no digits
DEV_WORD = {"arm": "Py", "arm_c": "C", "dpu": "Dpu", "npu": "Npu", "finn": "Finn", "pltree": "Pl"}
TARGET = {d: "PS" if d in ("arm", "arm_c") else "PL" for d in ("arm", "arm_c", "dpu", "npu", "finn", "pltree")}
DEV_TEX = {"arm": "A53 (Python)", "arm_c": "A53 (C)", "dpu": "DPU (INT8)", "npu": "NPU (INT8)", "finn": "FINN (W4A4)", "pltree": "PL trees (fixed-point)"}


def mhz(r: dict) -> str:
    """The read-back PL clock of a FINN cell, for its label (214.286 -> 214.3)."""
    c = r.get("clock_mhz")
    return f"{round(c, 1):g}" if c else ""


def base_model(m: str) -> str:
    """FINN board cells carry their build clock (mlp_finn250 -> mlp_finn, the CV model name)."""
    return re.sub(r"(_finn)\d+$", r"\1", m)


def model_tex(m: str, mhz: str = "") -> str:
    """FINN cells (model *_finn<MHz>) may carry the clock their overlay runs at (report_data.py clock_mhz)."""
    base = base_model(m)
    return MODEL_TEX.get(base, base) + (f" ({mhz} MHz)" if base != m and mhz else "")


def num(x: str) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def sig(v: float | None, n: int = 3) -> str:
    """n significant figures, no scientific notation."""
    if v is None:
        return "WIP"
    if v == 0:
        return "0"
    d = max(n - 1 - int(math.floor(math.log10(abs(v)))), 0)
    return f"{v:,.{d}f}".replace(",", "{,}")


def bold(s: str, on: bool) -> str:
    return f"\\textbf{{{s}}}" if on else s


def inject(name: str, body: str) -> None:
    """Write the body to results/report/NAME.tex and, with PAPER_TEX, replace it between the auto markers there."""
    (ROOT / "results" / "report" / f"{name}.tex").write_text(body.rstrip("\n") + "\n")
    if TEX is None:
        return
    t = TEX.read_text()
    a, b = f"% <auto:{name}>\n", f"% </auto:{name}>"
    if a not in t:  # table not in the paper (e.g., full grids moved to the supplementary)
        return
    i, j = t.index(a) + len(a), t.index(b)
    TEX.write_text(t[:i] + body.rstrip("\n") + "\n" + t[j:])


def load(name: str) -> list[dict]:
    return list(csv.DictReader(open(ROOT / "results" / "report" / name)))


def cv_tables(cv: list[dict]) -> None:
    by = {(r["task"], r["fs"], r["model"]): r for r in cv if r["status"] == "done"}
    # main text: best model per FS, per task (no FS, the best selector, the projection where the nets win; the other
    # three FS methods are in Table S1)
    rows = []
    for fs in FS_MAIN:
        cells = []
        for t in TASKS:
            c = [r for (tt, f, _), r in by.items() if tt == t and f == fs and r["model"] in MODELS]
            if not c:
                cells += ["WIP", "WIP"]
                continue
            b = max(c, key=lambda r: float(r["macro_f1"]))
            best_t = max(float(r["macro_f1"]) for (tt, f, m), r in by.items() if tt == t and f in FS and m in MODELS)
            f1 = f"{100 * float(b['macro_f1']):.2f} $\\pm$ {100 * float(b['macro_f1_std']):.2f}"
            cells += [model_tex(b["model"]), bold(f1, float(b["macro_f1"]) == best_t)]
        rows.append(f"{FS_TEX[fs]} & " + " & ".join(cells) + r" \\")
    inject("tab_cv_best", "\n".join(rows) + "\n")

    # main text: best FS per model, per task (the model dimension of the grid; NB, k-NN and the SVMs in Table S1)
    rows = []
    for m in MODELS:  # all 14 classifiers (k-NN and SVMs: CV on a subsample, Table settings)
        if m in ("mlp", "mlp_finn"):  # rule between classical, float-network and 4-bit groups
            rows.append(r"\midrule")
        cells = []
        for t in TASKS:
            c = [r for (tt, f, mm), r in by.items() if tt == t and mm == m and f in FS]
            if not c:
                cells += ["WIP", "--"]
                continue
            b = max(c, key=lambda r: float(r["macro_f1"]))
            top = max(float(r["macro_f1"]) for (tt, f, mm), r in by.items() if tt == t and f in FS and mm in MODELS)
            cells += [bold(f"{100 * float(b['macro_f1']):.1f}", float(b["macro_f1"]) == top), FS_TEX[b["fs"]]]
        rows.append(f"{MODEL_TEX[m]} & " + " & ".join(cells) + r" \\")
    inject("tab_cv_models", "\n".join(rows) + "\n")

    # main text (simple paper): per model and task, macro-F1 without FS and with its best FS method
    rows = []
    for m in MODELS:  # all 14 classifiers (k-NN and SVMs: CV on a subsample, Table settings)
        if m in ("mlp", "mlp_finn"):
            rows.append(r"\midrule")
        cells = []
        for t in TASKS:
            top = max(float(r["macro_f1"]) for (tt, f, mm), r in by.items() if tt == t and f in FS and mm in MODELS)
            r0 = by.get((t, "none", m))
            c = [r for (tt, f, mm), r in by.items() if tt == t and mm == m and f in FS and f != "none"]
            b = max(c, key=lambda r: float(r["macro_f1"])) if c else None
            cells.append(bold(f"{100 * float(r0['macro_f1']):.1f}", float(r0["macro_f1"]) == top) if r0 else "WIP")
            cells.append(f"{100 * float(b['macro_f1']):.1f} ({FS_TEX[b['fs']]})" if b else "WIP")
        prec = "W4A4 (FINN)" if m.endswith("_finn") else "Float"  # one model name per network, precision in its own column
        rows.append(f"{MODEL_TEX[m.removesuffix('_finn')]} & {prec} & " + " & ".join(cells) + r" \\")
    # PL versions of the tree ensembles (no FS; RF-PL / ET-PL on every task, the boosting PL versions on 34 classes)
    rows.append(r"\midrule")
    for m in ("rf_pl", "et_pl", "xgb_pl", "lgbm_pl"):
        cells = []
        for t in TASKS:
            r0 = by.get((t, "none", m))
            v = f"{100 * float(r0['macro_f1']):.1f}" if r0 else None
            if v is None and (rf := by.get((t, "none", m.removesuffix("_pl")))):  # full model fits the PL: it is the PL model
                v = f"{100 * float(rf['macro_f1']):.1f}$^\\dagger$"
            cells += [v, f"{v} (None)"] if v else ["--", "--"]  # PL versions: no FS only, so None is also the best FS
        rows.append(f"{MODEL_TEX[m]} & Float & " + " & ".join(cells) + r" \\")
    inject("tab_cv", "\n".join(rows) + "\n")

    # appendix: full grid, macro-F1 (%), one block per task
    for t in TASKS:
        lines = []
        col_best = {fs: max((float(by[(t, fs, m)]["macro_f1"]) for m in MODELS if (t, fs, m) in by), default=-1)
                    for fs in FS}
        for m in MODELS:
            vals = []
            for fs in FS:
                r = by.get((t, fs, m))
                vals.append(bold(f"{100 * float(r['macro_f1']):.1f}", float(r["macro_f1"]) == col_best[fs])
                            if r else "WIP")
            lines.append(f"{MODEL_TEX[m]} & " + " & ".join(vals) + r" \\")
        inject(f"tab_cv_grid_t{t}", "\n".join(lines) + "\n")


POWER = ("power_w", "idle_w", "dyn_w", "fps_power", "mj_per_inf", "mj_dyn_per_inf")


def board_rows(board: list[dict], cv: list[dict]) -> list[dict]:
    """Numeric board rows; cv_f1 = the cell's CV macro-F1 (summary, FINN *_finn300 -> *_finn), which picks the best
    cell per back-end (best_cells), never the board test fold."""
    f1 = {(r["task"], r["fs"], r["model"]): num(r["macro_f1"]) for r in cv if r["status"] == "done"}
    out = []
    for r in board:
        if r["model"] in DROP:
            continue
        r = dict(r)
        r["cv_f1"] = f1.get((r["task"], r["fs"], base_model(r["model"])))
        for k in ("accuracy", "macro_f1", "benign_recall", "majority", "lat_ms", "lat_p99_ms", "fps_stream", "fps_peak",
                  "clock_mhz") + POWER:
            r[k] = num(r.get(k))
        if r.get("power_ok") != "1":  # protocol v2 rejected the power windows (too few, or idle drift): no energy
            for k in POWER:
                r[k] = None
        r["ok"] = r.get("ok") == "1"
        r["fps"] = r["fps_power"]  # one row at a time in the power window, as the energy; no fallback to another rate
        out.append(r)
    # one rule on every back-end: each model with its best-CV FS method. FINN was built for all six FS methods;
    # keep only the build of the best FS per (task, network), as the A53 / DPU / NPU exports do
    best_fs = {}
    for r in out:
        if r["device"] == "finn" and r["cv_f1"] is not None:
            k = (r["task"], base_model(r["model"]))
            if k not in best_fs or r["cv_f1"] > best_fs[k][1]:
                best_fs[k] = (r["fs"], r["cv_f1"])
    return [r for r in out if r["device"] != "finn" or best_fs.get((r["task"], base_model(r["model"])), (None,))[0] == r["fs"]]


def good(r: dict) -> bool:
    """A row the main numbers may use: passed its runner's checks and has a macro-F1 from its predictions."""
    return r["ok"] and r["macro_f1"] is not None


DEV_SHORT = {"arm": "Python", "arm_c": "C", "dpu": "DPU", "npu": "NPU", "finn": "FINN", "pltree": "PL trees"}
FS_SHORT = {"none": "None", "relieff": "ReliefF", "lasso": "LASSO", "mrmr": "mRMR", "pca": "PCA", "ae": "AE"}


def kfmt(v: float | None) -> str:
    """Throughput, compact: 943386 -> 943k, 3240 -> 3.24k, 118 -> 118 (3 significant figures)."""
    if v is None:
        return "WIP"
    return f"{v / 1e3:.3g}k" if v >= 1e3 else sig(v)


def board_tables(board: list[dict]) -> None:
    # main text, side by side per task and device: the most accurate cell (CV macro-F1, best_cells) | the fastest cell
    # (lowest latency, then higher macro-F1) among the rows that passed; bold = best per task, group and column
    lines = []
    best_all, fastest_all = best_cells(board), fastest_cells(board)
    for t in TASKS:
        acc = {d: best_all[(t, d)] for d in DEV}
        fast = {d: fastest_all[(t, d)] for d in DEV}

        def group(pick: dict) -> dict:
            got = [b for b in pick.values() if b]
            hi = {k: (max if k in ("macro_f1", "fps") else min)((b[k] for b in got if b[k] is not None), default=None)
                  for k in ("macro_f1", "lat_ms", "fps", "mj_per_inf")}
            out = {}
            for d, b in pick.items():
                if not b:
                    out[d] = " & ".join(["WIP"] * 5)
                    continue
                fs = FS_SHORT.get(b["fs"], b["fs"])
                out[d] = " & ".join([model_tex(b["model"]).replace("-W4A4", "").replace("LightGBM", "LGBM") + f" ({fs})",
                                     bold(f"{100 * b['macro_f1']:.2f}", round(b["macro_f1"], 4) == round(hi["macro_f1"], 4)),
                                     bold(sig(b["lat_ms"] * 1e3 if b["lat_ms"] else None), b["lat_ms"] == hi["lat_ms"]),
                                     bold(kfmt(b["fps"]), b["fps"] == hi["fps"]),
                                     bold(sig(b["mj_per_inf"]), b["mj_per_inf"] == hi["mj_per_inf"])])
            return out

        ga, gf = group(acc), group(fast)
        for i, d in enumerate(DEV):
            head = f"\\multirow{{{len(DEV)}}}{{*}}{{{t}}}" if i == 0 else ""
            lines.append(f"{head} & {DEV_SHORT[d]} & {ga[d]} & {gf[d]} \\\\")
        lines.append(r"\midrule")
    inject("tab_board_best", "\n".join(lines[:-1]) + "\n")

    # appendix: every measured cell, grouped by task then device
    lines = []
    for t in TASKS:
        lines.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{t}-class task}}}} \\\\")
        for d in DEV:
            for r in sorted((r for r in board if r["task"] == t and r["device"] == d),
                            key=lambda r: -(r["macro_f1"] or 0)):
                flag = "" if r["ok"] else "$^\\dagger$"  # failed its agreement / repeat check (board.csv ok = 0)
                lines.append(" & ".join([DEV_TEX[d], FS_TEX.get(r["fs"], r["fs"]), model_tex(r["model"], mhz(r)),
                                         f"{100 * r['macro_f1']:.2f}{flag}" if r["macro_f1"] is not None else "WIP",
                                         sig(r["lat_ms"] * 1e3 if r["lat_ms"] else None), sig(r["fps"]),
                                         sig(r["power_w"]), sig(r["mj_per_inf"])]) + r" \\")
        if t != TASKS[-1]:
            lines.append(r"\midrule")
    inject("tab_board_all", "\n".join(lines) + "\n")


def rng(v: list[float], n: int = 3) -> str:
    """min--max of values (one value if they agree at n significant figures); WIP when none."""
    v = [x for x in v if x is not None]
    if not v:
        return "WIP"
    lo, hi = sig(min(v), n), sig(max(v), n)
    return lo if lo == hi else f"{lo}--{hi}"


def platform_table(board: list[dict]) -> None:
    """Table platform: static description, PL clock read back on the board (FINN, PL trees), idle range per back-end
    (the idles bracketing each ok cell, protocol v2)."""
    lines = []
    for d in DEV:
        unit, clock, prec, tool = PLATFORM[d]
        rs = [r for r in board if r["device"] == d and r["ok"]]
        if clock is None:  # distinct read-back clocks, e.g. 214.3/250/300 MHz
            c = sorted({round(r["clock_mhz"], 1) for r in rs if r["clock_mhz"]})
            clock = "/".join(f"{x:g}" for x in c) + " MHz" if c else "WIP"
        lines.append(f"{DEV_TEX[d].split(' (')[0] if d not in ('arm', 'arm_c') else DEV_TEX[d]} & {unit} & {clock} & "
                     f"{prec} & {tool} & {rng([r['idle_w'] for r in rs])} \\\\")
    inject("tab_platform", "\n".join(lines) + "\n")


def eq1(b: dict, f: float) -> float | None:
    """Equation (1): P(f) = P_idle + (P_act - P_idle) f / f_max; None above f_max or without power."""
    if b is None or None in (b["idle_w"], b["power_w"], b["fps"]) or f > b["fps"]:
        return None
    return b["idle_w"] + (b["power_w"] - b["idle_w"]) * f / b["fps"]


def rate_table(board: list[dict], rate: list[dict]) -> str:
    """Table rate: P(f) of the binary best cells of tab_board_best at the rates RATE_F, measured (rate.csv, power.sh
    RATES) when present, else Equation (1), marked $^{e}$. Returns the source for the table note (numbers.tex
    \\rateSource): measured, Equation~(1) or mixed."""
    best = best_cells(board)
    # a paced window counts only if the runner kept up (achieved >= 95 % of the target rate)
    meas = {(r["cell"], r["device"], num(r["pace_hz"])): num(r["power_w"]) for r in rate
            if r["task"] == "2" and (num(r["achieved_hz"]) or 0) >= 0.95 * num(r["pace_hz"])}
    lines, src = [], set()
    for d in DEV:
        b = best[("2", d)]
        cells = [sig(b["idle_w"]) if b else "WIP", sig(b["power_w"]) if b else "WIP", sig(b["fps"]) if b else "WIP"]
        for f in RATE_F:
            p = meas.get((b["cell"], d, float(f))) if b else None
            mark = ""
            if p is None:
                p, mark = eq1(b, f), "$^{e}$"
            if p is not None:
                src.add(mark)
            cells += [sig(p) + mark, sig(p / f * 1e3) + mark] if p is not None else \
                (["--", "--"] if b and b["fps"] else ["WIP", "WIP"])
        lines.append(f"{DEV_TEX[d]} & " + " & ".join(cells) + r" \\")
    inject("tab_rate", "\n".join(lines) + "\n")
    if len(src) != 1:
        return "mixed" if src else "WIP"
    return "measured" if src == {""} else "Equation~(1)"


def compare_cells(cv: list[dict]) -> dict:
    """task -> FS of the pre-declared comparison cell: COMPARE_MODEL's CV-best FS by macro-F1."""
    out = {}
    for t in TASKS:
        c = [r for r in cv if r["task"] == t and r["model"] == COMPARE_MODEL and r["status"] == "done" and r["fs"] in FS]
        out[t] = max(c, key=lambda r: float(r["macro_f1"]))["fs"] if c else None
    return out


def numbers(board: list[dict], cv: list[dict], rate_src: str = "WIP") -> None:
    """results/report/numbers.tex: every in-text board number as a \\newcommand (\\input it in the preamble).
    Ratios use the pre-declared comparison cell (compare_cells), never the board-best cell. rateSource: where Table
    rate's P(f) comes from (rate_table)."""
    m = {"cmpModel": MODEL_TEX[COMPARE_MODEL], "rateSource": rate_src}
    best = best_cells(board)
    cmp_fs = compare_cells(cv)
    pct = lambda v: f"{100 * v:.2f}" if v is not None else "WIP"
    for t in TASKS:
        T = TASK_WORD[t]
        maj = [r["majority"] for r in board if r["task"] == t and r["majority"] is not None]
        m[f"majority{T}"] = pct(maj[0] if maj else None)
        fs = cmp_fs[t]
        m[f"cmpFs{T}"] = FS_TEX.get(fs, "WIP") if fs else "WIP"
        c = {r["device"]: r for r in board if r["task"] == t and r["fs"] == fs and r["model"] == COMPARE_MODEL and good(r)}
        for d in DEV:
            r = c.get(d)
            D = DEV_WORD[d]
            m[f"cmp{D}F{T}"] = pct(r["macro_f1"] if r else None)
            m[f"cmp{D}Lat{T}"] = sig(r["lat_ms"] * 1e3 if r and r["lat_ms"] else None)  # us
            m[f"cmp{D}Energy{T}"] = sig(r["mj_per_inf"] if r else None)  # mJ
            b = best[(t, d)]
            m[f"best{D}F{T}"] = pct(b["macro_f1"] if b else None)
            m[f"best{D}Benign{T}"] = pct(b["benign_recall"] if b else None)
            m[f"best{D}Lat{T}"] = sig(b["lat_ms"] * 1e3 if b and b["lat_ms"] else None)
            m[f"best{D}LatPNinetyNine{T}"] = sig(b["lat_p99_ms"] * 1e3 if b and b["lat_p99_ms"] else None)
            m[f"best{D}Fps{T}"] = sig(b["fps"] if b else None)
            m[f"best{D}Energy{T}"] = sig(b["mj_per_inf"] if b else None)
        m[f"cmpPyBatchFps{T}"] = sig(c["arm"]["fps_peak"] if "arm" in c else None)  # the Python model on the whole split
        for (a, z, key) in (("arm", "arm_c", "PyC"), ("arm_c", "pltree", "CPl")):
            ra, rz = c.get(a), c.get(z)
            for k, col in (("Lat", "lat_ms"), ("Energy", "mj_per_inf")):
                ok = ra and rz and ra[col] and rz[col]
                m[f"ratio{key}{k}{T}"] = sig(ra[col] / rz[col]) if ok else "WIP"
    for d in DEV:
        rs = [r for r in board if r["device"] == d and r["ok"]]
        D = DEV_WORD[d]
        for k, col in (("idle", "idle_w"), ("dyn", "dyn_w")):
            v = [r[col] for r in rs if r[col] is not None]
            m[f"{k}{D}Lo"], m[f"{k}{D}Hi"] = (sig(min(v)), sig(max(v))) if v else ("WIP", "WIP")
    fb = [best[(t, "finn")] for t in TASKS if best[(t, "finn")]]
    for k, col in (("Fps", "fps"), ("Energy", "mj_per_inf")):
        v = [b[col] for b in fb if b[col] is not None]
        m[f"finn{k}Lo"], m[f"finn{k}Hi"] = (sig(min(v)), sig(max(v))) if v else ("WIP", "WIP")
    body = "% generated by code/paper/make_tables.py from results/report/{board,cv}.csv: do not edit\n" + \
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items())
    (ROOT / "results" / "report" / "numbers.tex").write_text(body)


XCK26 = {"lut": 117_120, "ff": 234_240, "bram36": 144, "uram": 64, "dsp": 1_248}  # KV260 SOM device totals


def best_key(r: dict) -> tuple:
    """Pre-declared choice of a back-end's cell: highest CV macro-F1 (as compare_cells), then fastest on the board."""
    return (r["cv_f1"] if r["cv_f1"] is not None else -1.0, r["fps"] or 0)


def best_cells(board: list[dict]) -> dict:
    """(task, device) -> the cell tab_board_best shows (best_key over the ok rows)."""
    out = {}
    for t in TASKS:
        for d in DEV:
            c = [r for r in board if r["task"] == t and r["device"] == d and good(r)]
            out[(t, d)] = max(c, key=best_key) if c else None
    return out


def psload_table(board: list[dict]) -> None:
    """PS (4x A53) load during the power windows: the Table board most accurate cell per task, and the range over all
    measured cells of the back-end (board.csv cpu_pct: busy share of all 4 cores, 25% = one core)."""
    best = best_cells(board)
    lines = []
    for d in DEV:
        per = []
        for t in TASKS:
            b = best[(t, d)]
            v = num(b.get("cpu_pct")) if b else None
            per.append(f"{v:.1f}\\%" if v is not None else "WIP")
        allv = [v for r in board if r["device"] == d and good(r) and (v := num(r.get("cpu_pct"))) is not None]
        rng_ = f"{min(allv):.1f}--{max(allv):.1f}\\% ({len(allv)})" if allv else "WIP"
        lines.append(f"{DEV_TEX[d]} & " + " & ".join(per) + f" & {rng_} \\\\")
    inject("tab_psload", "\n".join(lines) + "\n")


def fastest_cells(board: list[dict]) -> dict:
    """(task, device) -> the cell with the lowest latency (then higher macro-F1) among the rows that passed."""
    return {(t, d): min((r for r in board if r["task"] == t and r["device"] == d and good(r) and r["lat_ms"]),
                        key=lambda r: (r["lat_ms"], -r["macro_f1"]), default=None) for t in TASKS for d in DEV}


def resources_table(board: list[dict]) -> None:
    """Count (% of the XCK26) per design; FINN: each network on each task, its most accurate (CV macro-F1) build."""
    pl = ROOT / "results" / "board" / "pl_resources"
    ov = {r["device"]: r for r in csv.DictReader(open(pl / "overlays.csv"))}
    # FINN builds keyed without the clock suffix: task<t>_<fs>[_<mlp|dnn>_finn] (the cnn builds carry no net name)
    finn = {re.sub(r"_\d+mhz$", "", r["build"]): r for r in csv.DictReader(open(pl / "finn.csv"))}
    rows = [("DPU", "B4096", ov["dpu"]), ("NPU", "ZU\\_NPU\\_IP\\_1104", ov["npu"])]
    # FINN: every network on every task, the build of its cell with the highest CV macro-F1 (best_key)
    for net in ("mlp", "dnn", "cnn"):
        for t in TASKS:
            c = [r for r in board if r["task"] == t and r["device"] == "finn" and good(r)
                 and base_model(r["model"]) == f"{net}_finn"]
            if not c:
                continue
            x = max(c, key=best_key)
            key = f"task{t}_{x['fs']}" + ("" if net == "cnn" else f"_{net}_finn")
            fs = f" ({FS_TEX.get(x['fs'], x['fs'])})"
            rows.append(("FINN", f"{MODEL_TEX[net]}{fs}, {t} classes", finn.get(key)))
    rows += [("PL trees", "32 walkers", ov["pltree"]), ("PL trees", "1 walker", ov["pltree_single"])]

    def fmt(r: dict | None) -> str:
        if r is None:
            return " & ".join(["WIP"] * len(XCK26))
        out = []
        for k in XCK26:  # LUT / FF in thousands, the small counts as they are; % of the XCK26 in brackets
            v = float(r[k])
            n = f"{v / 1e3:.1f}k" if k in ("lut", "ff") else f"{v:g}"
            out.append(f"{n} ({100 * v / XCK26[k]:.0f}\\%)")
        return " & ".join(out)

    inject("tab_resources", "\n".join(f"{a} & {b} & {fmt(r)} \\\\" for a, b, r in rows) + "\n")


if __name__ == "__main__":
    cv = load("cv.csv")
    cv_tables(cv)
    b = board_rows(load("board.csv"), cv)
    board_tables(b)
    platform_table(b)
    src = rate_table(b, load("rate.csv") if (ROOT / "results" / "report" / "rate.csv").exists() else [])
    numbers(b, cv, src)
    resources_table(b)
    psload_table(b)
    from make_figs import confusion8, pareto, shap_bars, shap_beeswarm_grid, shap_float_vs_w4  # make_figs imports this module's helpers
    pareto(b)
    confusion8()
    shap_bars()
    shap_float_vs_w4()
    shap_beeswarm_grid()
    print("tables ->", TEX, "| figures ->", FIGS)
