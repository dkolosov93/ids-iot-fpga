"""Raw CICIoT2023 CSVs -> one ~data.n_rows-row sample with the natural class mix.   python code/prepare_data.py

Label c gets max(n_rows * share_c, min(n_c, data.min_per_class)) rows: the natural mix, as in the literature,
with a floor so rare labels survive 10-fold CV. The 2- and 8-class tasks are relabelings of the same rows.
Two passes: count labels, then keep each row with probability target_c / n_c.
data.window = 10 keeps only rows of that extractor window (Number == 10: every benign row and the non-flood attacks; the
100-packet rows are flood captures, trivially separable) and drops labels with fewer
than data.min_label_rows such rows in the full download, so stratified 10-fold CV stays valid.
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from libs.data import LABEL_TO_8
from libs.utils import sha256_prefix
from omegaconf import OmegaConf

log = logging.getLogger(__name__)


# the 2024 UNB MERGED_CSV release spells labels in upper case and benign as BENIGN
CANONICAL = {**{lab.upper(): lab for lab in LABEL_TO_8}, "BENIGN": "BenignTraffic"}


def read(f: Path, usecols: list[str] | None = None) -> pd.DataFrame:
    df = pd.read_csv(f, usecols=usecols).rename(columns={"Label": "label"})
    if df["label"].isna().any():
        log.warning("%s: dropping %d rows with no label", f.name, df["label"].isna().sum())
        df = df.dropna(subset=["label"])
    df["label"] = df["label"].map(lambda s: CANONICAL.get(s.upper(), s))  # unknowns caught by load_task
    return df


def targets(counts: pd.Series, n_rows: int, floor: int) -> pd.Series:
    return np.maximum(np.round(n_rows * counts / counts.sum()), np.minimum(counts, floor)).astype(int)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    cfg = OmegaConf.load(Path(__file__).parent / "conf" / "config.yaml")
    files = sorted(Path(cfg.data.raw_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no CSVs in {cfg.data.raw_dir}")
    seed = cfg.seed
    win = cfg.data.get("window")
    cols = ["Label"] + (["Number"] if win else [])
    lab = pd.concat(read(f, usecols=cols) for f in files)
    if win:
        lab = lab[lab["Number"] == win]
    counts = lab["label"].value_counts()
    dropped = {}
    if win:
        dropped = counts[counts < cfg.data.min_label_rows].astype(int).to_dict()
        counts = counts[counts >= cfg.data.min_label_rows]
        log.info("window %d: %d rows, labels dropped (< %d rows): %s", win, counts.sum(), cfg.data.min_label_rows, dropped)
    keep_p = targets(counts, cfg.data.n_rows, cfg.data.min_per_class) / counts
    rng = np.random.default_rng(seed)
    parts = []
    for f in files:  # one file at a time, so the full dataset never sits in memory
        df = read(f)
        if win:
            df = df[df["Number"] == win]
        parts.append(df[rng.random(len(df)) < df["label"].map(keep_p).fillna(0).to_numpy()])
    df = pd.concat(parts)
    n_raw = len(df)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    missing = set(counts.index) - set(df["label"])
    if missing:
        raise ValueError(f"labels missing after sampling: {sorted(missing)}")
    out = Path(cfg.data.path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.reset_index(drop=True).to_parquet(out)
    meta = {"files": len(files), "rows": len(df), "dropped_inf_nan": n_raw - len(df), "n_rows_target": cfg.data.n_rows,
            "min_per_class": cfg.data.min_per_class, "full_counts": counts.astype(int).to_dict(),
            "window": win, "labels_dropped": dropped, "seed": seed, "sha256": sha256_prefix(str(out)), "class_counts": df["label"].value_counts().to_dict()}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    log.info("wrote %s: %d rows, sha256 %s", out, len(df), meta["sha256"])


if __name__ == "__main__":
    main()
