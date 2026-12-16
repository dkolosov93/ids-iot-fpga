"""Figures of the paper: figs/fig_{pareto,confusion,shap}.png (600 dpi; MDPI takes PNG) (called by make_tables.py; or on their own:
python3 code/paper/make_figs.py after code/report_data.py refreshes the CSVs)."""
import csv
import os
from pathlib import Path

from make_tables import DEV, DEV_TEX, FIGS, ROOT, TASKS, best_key, board_rows, good, load

# Shared figure style: Okabe-Ito hues (colour-blind safe; same hues as the TikZ figures), Arial-metric sans
# (Liberation Sans, metric twin of the Helvetica in the TikZ figures), 8 pt text at the printed size.
OI = {"blue": "#0072B2", "verm": "#D55E00", "green": "#009E73", "purple": "#CC79A7", "orange": "#E69F00",
      "sky": "#56B4E9", "grey": "#6E6E6E"}
CM = 1 / 2.54
FONT_DIR = Path(os.environ.get("PAPER_FONTS", "/usr/share/fonts/truetype/liberation"))


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in sorted(FONT_DIR.glob("LiberationSans-*.ttf")):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4, "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.linewidth": 0.4,
        "grid.color": "#e3e3e3", "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "mathtext.fontset": "custom", "mathtext.it": "Liberation Sans:italic", "mathtext.rm": "Liberation Sans",
        "mathtext.cal": "Liberation Sans:italic", "mathtext.sf": "Liberation Sans",
        "savefig.dpi": 600, "figure.dpi": 150, "pdf.fonttype": 42,
    })
    return plt


def pareto(board: list[dict]) -> None:
    """Macro-F1 vs energy per inference (ok rows), one panel per task; printed at 0.9 \\fulllength (16.6 cm). The y axis spans
    the Pareto front and the best cell of each back-end; cells below it are counted in the panel (all in Table S2)."""
    plt = _plt()
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    style = {"arm": ("o", OI["grey"]), "arm_c": ("s", OI["blue"]), "dpu": ("^", OI["verm"]),
             "npu": ("v", OI["green"]), "finn": ("D", OI["purple"]), "pltree": ("P", OI["orange"])}
    fig, axs = plt.subplots(1, 3, figsize=(16.6 * CM, 6.4 * CM), layout="constrained")
    for k, (ax, t) in enumerate(zip(axs, TASKS)):
        pts = [r for r in board if r["task"] == t and good(r) and r["mj_per_inf"]]
        front, best = [], -1.0  # lower energy and higher macro-F1
        for r in sorted(pts, key=lambda r: r["mj_per_inf"]):
            if r["macro_f1"] > best:
                front.append(r)
                best = r["macro_f1"]
        ax.step([r["mj_per_inf"] for r in front], [100 * r["macro_f1"] for r in front], where="post",
                color="black", lw=0.9, ls=(0, (4, 2)), zorder=1)
        tops = []
        for d in DEV:
            p = [r for r in pts if r["device"] == d]
            if not p:
                continue
            m, c = style[d]
            top = max(p, key=best_key)  # the cell Table "board best" reports
            tops.append(top)
            ax.scatter([r["mj_per_inf"] for r in p], [100 * r["macro_f1"] for r in p], s=13, marker=m,
                       facecolors="white", edgecolors=c, linewidths=0.7, alpha=0.75, zorder=2)
            ax.scatter([top["mj_per_inf"]], [100 * top["macro_f1"]], s=30, marker=m, facecolors=c,
                       edgecolors="white", linewidths=0.5, zorder=3)
        if not pts:
            continue
        acc = [100 * r["macro_f1"] for r in front + tops]
        lo, hi = min(acc), max(acc)
        lo -= max(0.25 * (hi - lo), 0.5)
        ax.set_ylim(lo, hi + 0.08 * (hi - lo))
        below = sum(100 * r["macro_f1"] < lo for r in pts)
        print(f"pareto task {t}: {below} models below the y range")  # stated in the caption
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.set_xscale("log")
        ax.set_title(f"({'abc'[k]}) {t} classes")
        ax.grid(True, which="major")
        ax.tick_params(which="both", direction="out")
    axs[0].set_ylabel("Macro-F1 (%)")
    fig.supxlabel("Energy per inference (mJ, log scale)", fontsize=8)
    h = [Line2D([], [], ls="none", marker=style[d][0], mfc="white", mec=style[d][1], mew=0.8, ms=4.5,
                label=DEV_TEX[d]) for d in DEV]
    keys = [Line2D([], [], color="black", lw=0.9, ls=(0, (4, 2)), label="Pareto front"),
            Line2D([], [], ls="none", marker="o", mfc="#444444", mec="white", ms=5.5,
                   label="Most accurate model (CV macro-F1)")]
    # keys sit in the top legend: no panel has an empty corner once all A53 cells are plotted
    fig.legend(handles=h + keys, loc="outside upper center", ncol=4, frameon=False, handletextpad=0.4,
               columnspacing=1.8)
    fig.savefig(FIGS / "fig_pareto.png")
    plt.close(fig)


def confusion8(cell: str = "none__lgbm", out: str = "fig_confusion.png",
               names: tuple = ("Benign", "Brute-force", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web-based")) -> None:
    """Row-normalised confusion matrix of task8/<cell> (8-class LightGBM, all features), summed over all test
    folds; printed at 8.6 cm. names: load_task order (np.unique of the groups)."""
    import numpy as np
    plt = _plt()
    cm = np.load(ROOT / "results" / "cv" / "task8" / cell / "confusion.npy").sum(0)  # (fold or run, true, pred)
    r = 100 * cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8.6 * CM, 7.6 * CM), layout="constrained")
    ax.imshow(r, cmap="Blues", vmin=0, vmax=100)
    for i in range(len(names)):
        for j in range(len(names)):
            if r[i, j] >= 0.05:
                ax.text(j, i, f"{r[i, j]:.1f}", ha="center", va="center", fontsize=6.5,
                        color="white" if r[i, j] > 55 else "#202020")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted family")
    ax.set_ylabel("True family")
    ax.grid(False)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.savefig(FIGS / out)
    plt.close(fig)


# the 11 size and timing features the evasion attacker may change: mirror of code/evasion_space.py CHANGEABLE
# (PRIMITIVES + DERIVED; Number is fixed); mirrored, not imported, because evasion_space imports torch
CHANGEABLE = {"Header_Length", "Time_To_Live", "Min", "Max", "AVG", "Std", "IAT", "Tot size", "Tot sum", "Variance", "Rate"}


def shap_bars(top: int = 10) -> None:
    """Share of the total mean |SHAP| of the 10 most important features of LightGBM per task, coloured by whether the
    evasion attacker can change the feature; printed at \\fulllength (18.5 cm)."""
    plt = _plt()
    from matplotlib.patches import Patch
    col = {True: OI["blue"], False: "#A6A6A6"}
    fig, axs = plt.subplots(1, 3, figsize=(18.0 * CM, 5.6 * CM), layout="constrained")
    for k, (ax, t) in enumerate(zip(axs, TASKS)):
        rows = list(csv.DictReader(open(ROOT / "results" / "shap" / f"task{t}" / "mean_abs_shap.csv")))
        v = {r[""]: float(r["0"]) for r in rows}
        tot = sum(v.values())
        share = sorted(((100 * x / tot, f) for f, x in v.items()), reverse=True)[:top][::-1]
        ax.barh(range(len(share)), [x for x, _ in share], height=0.7, color=[col[f in CHANGEABLE] for _, f in share])
        ax.set_yticks(range(len(share)), [f for _, f in share])
        ax.tick_params(axis="y", length=0)
        ax.grid(False, axis="y")
        ax.set_title(f"({'abc'[k]}) {t} classes")
        ch = 100 * sum(x for f, x in v.items() if f in CHANGEABLE) / tot
        ax.set_xlim(0, 1.75 * share[-1][0])  # room at the lower right, beside the shortest bars, for the total
        ax.text(0.98, 0.02, f"Changeable: {ch:.1f}%", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7, color="#404040")
    fig.supxlabel("Share of the total mean |SHAP| value (%)", fontsize=8)
    fig.legend(handles=[Patch(color=col[True], label="Changeable by the attacker (size and timing)"),
                        Patch(color=col[False], label="Fixed (protocol, flags and others)")],
               loc="outside upper center", ncol=2, frameon=False)
    fig.savefig(FIGS / "fig_shap.png")
    plt.close(fig)


def shap_float_vs_w4(top: int = 10) -> None:
    """Float DNN vs the deployed 4-bit FINN DNN: share of the total mean |SHAP| (KernelSHAP, results/shap_w4, code/
    shap_w4.py and shap_float_dnn.py) of the float model's 10 most important features, paired bars per task."""
    import numpy as np
    plt = _plt()
    from matplotlib.patches import Patch
    fig, axs = plt.subplots(1, 3, figsize=(18.0 * CM, 6.0 * CM), layout="constrained")
    for k, (ax, t) in enumerate(zip(axs, TASKS)):
        sh = {}
        for v in ("float", "w4"):
            z = np.load(ROOT / "results" / "shap_w4" / f"task{t}_{v}.npz")
            a = np.abs(z["sv"]).mean(-1).mean(0)
            sh[v], feats = 100 * a / a.sum(), list(z["feats"])
        idx = list(np.argsort(sh["float"])[::-1][:top][::-1])
        y = np.arange(len(idx))
        ax.barh(y + 0.2, [sh["float"][i] for i in idx], height=0.38, color=OI["blue"])
        ax.barh(y - 0.2, [sh["w4"][i] for i in idx], height=0.38, color=OI["orange"])
        ax.set_yticks(y, [feats[i] for i in idx])
        ax.tick_params(axis="y", length=0)
        ax.grid(False, axis="y")
        ax.set_title(f"({'abc'[k]}) {t} classes")
    fig.supxlabel("Share of the total mean |SHAP| value (%)", fontsize=8)
    fig.legend(handles=[Patch(color=OI["blue"], label="Float DNN"), Patch(color=OI["orange"], label="W4A4 DNN deployed on FINN")],
               loc="outside upper center", ncol=2, frameon=False)
    fig.savefig(FIGS / "fig_shap_w4.png")
    plt.close(fig)


if __name__ == "__main__":
    pareto(board_rows(load("board.csv"), load("cv.csv")))
    confusion8()
    shap_bars()


FAMILY_ORDER = ["DDoS", "DoS", "Mirai", "Recon", "Benign", "Brute-force", "Spoofing", "Web-based"]


def _family(label: str) -> str:
    """34-class label -> its 8-class family (CICIoT2023 naming)."""
    for pre, fam in (("DDoS", "DDoS"), ("DoS", "DoS"), ("Mirai", "Mirai"), ("Recon", "Recon"), ("VulnerabilityScan", "Recon"),
                     ("BenignTraffic", "Benign"), ("DictionaryBruteForce", "Brute-force"), ("DNS_Spoofing", "Spoofing"),
                     ("MITM", "Spoofing")):
        if label.startswith(pre):
            return fam
    return "Web-based"


def _nice(label: str) -> str:
    """Readable panel title: 'DDoS-SYN_Flood' -> 'DDoS: SYN flood', 'XSS' -> 'Web-based: XSS'."""
    fixed = {"BenignTraffic": "Benign", "BruteForce": "Brute-force", "Web": "Web-based", "DictionaryBruteForce": "Dictionary brute force",
             "VulnerabilityScan": "Vulnerability scan", "DNS_Spoofing": "DNS spoofing", "MITM-ArpSpoofing": "MITM ARP spoofing",
             "BrowserHijacking": "Browser hijacking", "CommandInjection": "Command injection", "SqlInjection": "SQL injection",
             "Uploading_Attack": "Uploading attack", "Backdoor_Malware": "Backdoor malware", "XSS": "XSS", "Attack": "Attack"}
    if label in fixed:
        return fixed[label]
    if "-" not in label:  # 8-class families: Benign, DDoS, DoS, Mirai, Recon, Spoofing
        return label
    head, _, rest = label.partition("-")
    rest = rest.replace("_", " ").replace("Flood", "flood").replace("Fragmentation", "fragmentation")
    rest = {"SynonymousIP flood": "synonymous-IP flood", "RSTFINFlood": "RST-FIN flood", "SlowLoris": "Slowloris",
            "greeth flood": "GREETH flood", "greip flood": "GREIP flood", "udpplain": "UDP plain", "HostDiscovery": "host discovery",
            "OSScan": "OS scan", "PingSweep": "ping sweep", "PortScan": "port scan"}.get(rest, rest)
    return f"{head}: {rest}"


def _shap_panels(task: str, rows: int) -> list:
    """(values, data, feats, raw label) per output of results/shap/task<t>/beeswarm_fold0.npz; binary: the Attack output."""
    import numpy as np
    z = np.load(ROOT / "results" / "shap" / f"task{task}" / "beeswarm_fold0.npz", allow_pickle=False)
    v, x, feats, classes = z["values"], z["data"], list(z["feats"]), list(z["classes"])
    idx = np.random.default_rng(42).choice(len(x), min(rows, len(x)), replace=False)  # readable density
    outs = [(v.shape[-1] - 1, "Attack")] if task == "2" else list(enumerate(classes))
    return [(v[idx, :, j], x[idx], feats, c) for j, c in outs]


def _shap_page(panels: list, out: str, ncol: int = 2, top: int = 8) -> None:
    """Full-width page of beeswarm panels (ncol per row, panel = (values, data, feats, title)), one shared colour bar below the grid."""
    import math
    import numpy as np
    plt = _plt()
    nrow = math.ceil(len(panels) / ncol)
    fig = plt.figure(figsize=(18.5 * CM, 3.25 * CM * nrow + 1.2 * CM), layout="constrained")  # 18.5 cm = \fulllength: printed at 100%
    gs = fig.add_gridspec(nrow, ncol)
    axes = [fig.add_subplot(gs[i // ncol, i % ncol]) for i in range(len(panels))]
    cmap = plt.get_cmap("coolwarm")
    for i, (ax, (sv, x, feats, name)) in enumerate(zip(axes, panels)):
        order = np.argsort(np.abs(sv).mean(0))[::-1][:top][::-1]  # most important at the top
        for r, f in enumerate(order):
            lo, hi = np.percentile(x[:, f], [5, 95])
            c = np.clip((x[:, f] - lo) / (hi - lo), 0, 1) if hi > lo else np.full(len(x), 0.5)
            ax.scatter(sv[:, f], r + np.random.default_rng(r).normal(0, 0.08, len(x)), c=c, cmap=cmap, s=0.8,
                       linewidths=0, rasterized=True)
        ax.set_yticks(range(len(order)), [feats[f].replace("_", " ") for f in order], fontsize=6.5)
        ax.axvline(0, color="#999999", lw=0.5)
        ax.set_title(name, fontsize=7.5)
        ax.tick_params(axis="x", labelsize=6.5, pad=1)
        ax.tick_params(axis="y", pad=1)
        if i + ncol >= len(panels):  # x label only where no panel sits below
            ax.set_xlabel("SHAP value", fontsize=6.5, labelpad=1)
        ax.grid(False)
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap), ax=axes, location="bottom", shrink=0.4, aspect=40, pad=0.01)
    cb.set_ticks([0, 1], labels=["low", "high"])
    cb.set_label("Feature value", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    fig.savefig(FIGS / out)
    plt.close(fig)


def shap_beeswarm_grid(rows: int = 1500) -> None:
    """Appendix B: (1) binary Attack output + the 8 families -> fig_shap_app_main.png; (2) the 34 types grouped by family
    -> fig_shap_app_34_{1,2,3}.png (DDoS | DoS, Mirai, Recon | Benign, Brute-force, Spoofing, Web-based). 2 panels per row.
    Reads results/shap/task{2,8,34}/beeswarm_fold0.npz (explain.py)."""
    two = [(sv, x, f, "Binary: attack") for sv, x, f, _ in _shap_panels("2", rows)]
    eight = sorted(_shap_panels("8", rows), key=lambda p: FAMILY_ORDER.index(_nice(p[3])))
    _shap_page(two + [(sv, x, f, _nice(c)) for sv, x, f, c in eight], "fig_shap_app_main.png")
    p34 = sorted(_shap_panels("34", rows), key=lambda p: (FAMILY_ORDER.index(_family(p[3])), _nice(p[3])))
    groups = [["DDoS"], ["DoS", "Mirai", "Recon"], ["Benign", "Brute-force", "Spoofing", "Web-based"]]
    for k, fams in enumerate(groups, 1):
        page = [(sv, x, f, _nice(c) if "-" in c else f"{_family(c)}: {_nice(c)[0].lower() + _nice(c)[1:]}")
                for sv, x, f, c in p34 if _family(c) in fams]
        _shap_page(page, f"fig_shap_app_34_{k}.png")
