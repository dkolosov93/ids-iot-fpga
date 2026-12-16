"""Flatten the CV summary and the board JSONs into the CSVs the results dashboard and make_tables.py read.

    python code/report_data.py  -> results/report/{cv,board,rate}.csv  (missing measurements stay blank)
Pure file reading: safe to run on the PC.

Board rows: with KV260_HOST set, only JSONs / power lines stamped with that board_alias are kept (bench.sh / power.sh; Krias
all report hostname petalinux, so hw.sh's "board" cannot tell them apart), so no other board mixes in; unset: every row is kept.
Quality from the runner's per-row predictions (<json stem>_pred.i32) against the cell's labels: macro-F1, balanced
accuracy, benign recall / FPR, plus the majority-class rate. `ok` gates on the runner's own checks (OK_RULE below).
Power: protocol v2 files (power.sh: <cell>_<mode>.jsonl): mean and spread over the valid work windows, dynamic power
against the idle windows bracketing that cell (same session, same overlay); P(f) windows (_rate.jsonl) -> rate.csv.
"""
import csv
import json
import os
import re
from pathlib import Path

import numpy as np

RES = Path("results")
OUT = RES / "report"
PENDING: dict = {}
BOARD = os.environ.get("KV260_HOST")  # set: keep only the rows stamped with this board_alias; unset: keep every row
# agreement with the Python pipeline (pred.i32) a row needs to be ok, per device. DPU / NPU: INT8 against float is
# quantisation loss, not a correctness check (their check is repeat_matches); A53 C exact kinds must also match
# export_c.py's reference on every row (ps_c "exact"); PL trees must match their exporter exactly (agree_export).
TOL = {"arm_c": 0.999, "finn": 0.999}
SAMPLE_HZ = 20.0       # pwr.sh: one sample per >= 50 ms, so n can never exceed T x 20 (+1)
SAMPLE_HZ_MIN = 10.0   # fewer than T x 10 samples: the sampler stalled
N_MIN_HZ = 8.0         # a window needs >= 8 samples per second of its length (not a flat count: idles are short)
SPAN_TOL_S = 0.5       # a work window's sample span must match the runner's loop_s
IDLE_DRIFT_MAX = 0.05  # W: bracketing idles of one cell further apart than this -> power_ok false


def jload(p: Path) -> dict:
    t = p.read_text().strip() if p.exists() else ""
    return json.loads(t) if t else {}  # a failed power.sh run leaves an empty file


def jlines(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def cv_rows() -> list[dict]:
    rows = []
    for r in csv.DictReader(open(RES / "cv" / "summary.csv")):
        rows.append({"id": f"{r['task']}|{r['fs']}|{r['model']}", "task": r["task"], "fs": r["fs"], "model": r["model"],
                     "status": "done", "accuracy": r["accuracy_mean"], "macro_f1": r["macro_f1_mean"],
                     "macro_f1_std": r["macro_f1_std"], "weighted_f1": r["weighted_f1_mean"],
                     "balanced_accuracy": r["balanced_accuracy_mean"], "fit_s": r["fit_s_mean"]})
    done = {r["id"] for r in rows}
    for (t, f, m), st in PENDING.items():
        if f"{t}|{f}|{m}" not in done:
            rows.append({"id": f"{t}|{f}|{m}", "task": t, "fs": f, "model": m, "status": st})
    return rows


def peak_fps(dev: str, name: str) -> str:
    if dev == "dpu":
        m = re.findall(r"FPS= ([\d.]+)", (RES / "board/dpu" / f"{name}_xdputil.txt").read_text()
                       if (RES / "board/dpu" / f"{name}_xdputil.txt").exists() else "")
    else:
        m = re.findall(r'"fps": ([\d.]+)', (RES / "board/npu" / f"{name}_npu_bench.txt").read_text()
                       if (RES / "board/npu" / f"{name}_npu_bench.txt").exists() else "")
    return m[-1] if m else ""


def finn_overlay(d: Path, t: int, cell: str) -> str:
    """The overlay a FINN cell runs on: named in the cell dir (full grid), else the first builds' rule."""
    return (d / "overlay").read_text().strip() if (d / "overlay").exists() else \
        f"finn_ids{t}" + ("_300" if cell.endswith("finn300") else "")


def quality(pred_path: Path, d: Path) -> dict:
    """Metrics from the runner's predictions and the cell's labels; {} when the predictions are missing."""
    if not pred_path.exists():
        return {}
    y = np.fromfile(d / "c" / "y.i32", "<i4") if (d / "c" / "y.i32").exists() else np.load(d / "y_test.npy")
    p = np.fromfile(pred_path, "<i4")
    if len(p) != len(y):
        return {}
    classes = json.loads((d / "meta.json").read_text())["classes"]
    b = next(i for i, c in enumerate(classes) if c.startswith("Benign"))
    f1 = [2 * np.sum((p == k) & (y == k)) / max(np.sum(p == k) + np.sum(y == k), 1) for k in np.union1d(y, p)]
    rec = [np.mean(p[y == k] == k) for k in np.unique(y)]
    br = float(np.mean(p[y == b] == b)) if (y == b).any() else ""
    return {"macro_f1": round(float(np.mean(f1)), 6), "balanced_accuracy": round(float(np.mean(rec)), 6),
            "benign_recall": round(br, 6) if br != "" else "", "benign_fpr": round(1 - br, 6) if br != "" else "",
            "majority": round(float(np.bincount(y).max() / len(y)), 6)}


def ok_rule(dev: str, r: dict) -> bool:
    """The runner's own checks: a row that fails them is dropped / flagged by make_tables.py."""
    if dev == "pltree":
        return r.get("agree_export") == 1 and r.get("batch_matches_rows") is True
    if dev in ("dpu", "npu"):
        return r.get("repeat_matches") is True
    if dev == "finn":
        return r.get("repeat_matches") is True and r.get("batch_matches_rows") is True and \
            r.get("agree_python", 1) >= TOL["finn"]
    if dev == "arm_c":
        return r.get("agree_python", 0) >= TOL["arm_c"] and (not r.get("exact") or r.get("agree_export") == 1)
    return True  # arm: the Python pipeline is the reference


def window_ok(w: dict) -> bool:
    """rc 0, enough samples, and a sample count the sampler can physically produce for the window's length."""
    T = w.get("loop_s") if w.get("kind") != "idle" else w.get("span_s")
    if w.get("rc", 1) != 0 or not T or w.get("n", 0) < N_MIN_HZ * T:
        return False
    if w.get("kind") != "idle" and abs(w.get("span_s", 0) - T) > SPAN_TOL_S:
        return False
    return SAMPLE_HZ_MIN * T <= w["n"] <= SAMPLE_HZ * T * 1.05 + 1


def power(path: Path, ov: str | None) -> tuple[dict, list[dict]]:
    """Protocol v2 file -> (summary over the valid work windows, valid rate windows); the bracketing idles of the
    same file give idle and dynamic power. ov: the overlay every window must have had loaded (None: no check)."""
    ws = [w for w in jlines(path) if window_ok(w) and (not BOARD or w.get("board_alias") == BOARD)
          and (ov is None or f"{ov}_image" in w.get("overlay", ""))]
    idle = [w["power_w_mean"] for w in ws if w["kind"] == "idle"]
    work = [w for w in ws if w["kind"] == "work"]
    if not idle:
        return {}, []
    rate = [dict(w, idle_w=round(float(np.mean(idle)), 4)) for w in ws if w["kind"] == "rate"]
    if not work:
        return {}, rate
    temps = [w["temp_c"] for w in work if w.get("temp_c") is not None]
    pw = [w["power_w_mean"] for w in work]
    iw, fps = float(np.mean(idle)), sum(w["loop_rows"] for w in work) / sum(w["loop_s"] for w in work)
    return {"power_w": round(float(np.mean(pw)), 4), "power_w_sd": round(float(np.std(pw, ddof=1)), 4) if len(pw) > 1 else "",
            "n_windows": len(pw), "idle_w": round(iw, 4), "idle_w_sd": round(float(np.std(idle, ddof=1)), 4) if len(idle) > 1 else "",
            "idle_drift_w": round(max(idle) - min(idle), 4), "dyn_w": round(float(np.mean(pw)) - iw, 4),
            "fps_power": round(fps, 1), "mj_per_inf": round(float(np.mean(pw)) / fps * 1e3, 5),
            "mj_dyn_per_inf": round((float(np.mean(pw)) - iw) / fps * 1e3, 5),
            "cpu_pct": round(float(np.mean([w["cpu_busy_pct"] for w in work])), 1),  # PS busy %, 4 cores
            "sampler_cpu_pct": round(float(np.mean([w["sampler_cpu_pct"] for w in ws if w.get("sampler_cpu_pct") is not None] or [-1])), 2),  # null: lost to a pwr.sh awk bug
            "temp_c": round(float(np.mean(temps)), 1) if temps else "",
            "power_ok": int(len(pw) >= 2 and max(idle) - min(idle) <= IDLE_DRIFT_MAX)}, rate


def board_rows() -> tuple[list[dict], list[dict]]:
    """One row per (exported cell, device): arm = Python pipeline, arm_c = ps_c.c, dpu / npu = the compiled net,
    finn = the FINN 4-bit net on the PL (run_finn.cpp), pltree = the PL tree engine. Also the P(f) rows."""
    rows, rates = [], []
    for d in sorted(Path("models/board").glob("task*/*/")):
        t, cell = int(d.parent.name[4:]), d.name
        name = f"task{t}_{cell}"
        model = cell.split("__")[1]
        devs = [("arm", "ps", RES / "board/ps" / f"{name}_ps.json", None),
                ("arm_c", "psc", RES / "board/psc" / f"{name}_ps_c.json", None),
                ("dpu", "dpu", RES / "board/dpu" / f"{name}_dpu_cpp.json", "dpu_b4096"),
                ("npu", "npu", RES / "board/npu" / f"{name}_npu_cpp.json", "zu_npu_ip_1104"),
                ("finn", "finn", RES / "board/finn" / f"{name}_finn_cpp.json", finn_overlay(d, t, cell)),
                ("pltree", "pltree", RES / "board/pltree" / f"{name}_pltree_cpp.json",
                 "pltrees_single" if model == "dt" else "pltrees_multi")]
        for dev, pmode, f, ov in devs:
            r = jload(f)
            if not r or (BOARD and r.get("board_alias") != BOARD):
                continue
            if ov and f"{ov}_image" not in r.get("overlays", ""):  # bench JSON measured under another overlay
                continue
            q = quality(f.with_name(f.stem + "_pred.i32"), d)
            p, _ = power(RES / "board/power" / f"{name}_{pmode}.jsonl", ov)
            _, rw = power(RES / "board/power" / f"{name}_{pmode}_rate.jsonl", ov)
            if dev == "arm":  # one sample at a time for latency / stream rate, the whole split in one call for peak
                lat, peak = r.get("latency_ms_mean", ""), r.get("throughput_sps", "")
                stream = 1e3 / lat if lat else ""
                pre = "latency_ms"
            else:
                lat, stream, pre = r.get("e2e_ms_mean", ""), r.get("rows_per_s", ""), "e2e_ms"
                peak = {"arm_c": stream, "finn": r.get("batch_rows_per_s", ""), "pltree": r.get("batch_rows_per_s", "")}.get(dev) or peak_fps(dev, name)
            clk = (r.get("pl_clk_hz") or [-1])[0]
            fs = cell.split("__")[0]
            rows.append({"id": f"{t}|{cell}|{dev}", "task": t, "cell": cell, "fs": fs, "model": model, "device": dev,
                         "accuracy": r.get("accuracy", ""), **{k: q.get(k, "") for k in
                         ("macro_f1", "balanced_accuracy", "benign_recall", "benign_fpr", "majority")},
                         "ok": int(ok_rule(dev, r)),
                         "agree_python": r.get("agree_python", ""), "agree_export": r.get("agree_export", ""),
                         "lat_ms": lat, "lat_p50_ms": r.get(f"{pre}_p50", ""), "lat_p95_ms": r.get(f"{pre}_p95", ""),
                         "lat_p99_ms": r.get(f"{pre}_p99", ""), "timer_ms": r.get("timer_ms", ""),
                         "fps_stream": stream, "fps_peak": peak,
                         **{k: p.get(k, "") for k in ("power_w", "power_w_sd", "n_windows", "idle_w", "idle_w_sd",
                                                      "idle_drift_w", "dyn_w", "fps_power", "mj_per_inf",
                                                      "mj_dyn_per_inf", "cpu_pct", "sampler_cpu_pct", "temp_c", "power_ok")},
                         # PL clock read back on the board (hw.sh pl0_ref): the clock FINN / PL-tree overlays run at
                         "clock_mhz": round(clk / 1e6, 3) if dev in ("finn", "pltree") and clk > 0 else "",
                         "pl_clk_hz": " ".join(str(c) for c in r.get("pl_clk_hz", []))})
            for w in rw:
                fr = w["loop_rows"] / w["loop_s"]
                rates.append({"task": t, "cell": cell, "device": dev, "pace_hz": w["pace_hz"], "achieved_hz": round(fr, 1),
                              "power_w": w["power_w_mean"], "power_w_sd": w.get("power_w_sd", ""), "idle_w": w["idle_w"],
                              "mj_per_row": round(w["power_w_mean"] / fr * 1e3, 5), "temp_c": w.get("temp_c", "")})
    return rows, rates


def write(path: Path, rows: list[dict]) -> None:
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    write(OUT / "cv.csv", cv_rows())
    board, rate = board_rows()
    write(OUT / "board.csv", board)
    write(OUT / "rate.csv", rate)
