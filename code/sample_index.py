"""Source rows and CV folds of the training sample, for readers who want the exact rows without re-running everything.

    PYTHONPATH=code python code/sample_index.py        # -> data/sample_index.csv.gz, data/sample_files.txt

Replays the draw of prepare_data.py (same files, same order, same seed) and records, for every row of
dataset/processed/ciciot2023.parquet, the CSV file it came from and its 0-based data row in that file. The replay is
checked row by row against the parquet. Fold columns: the test fold (0-9) of each row in repeat r of the stratified
10-fold CV of run_cv.py (seed + r) for the 2-, 8- and 34-class tasks.
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.model_selection import StratifiedKFold

from libs.data import load_task
from prepare_data import read, targets

log = logging.getLogger(__name__)
OUT = Path("data")


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    cfg = OmegaConf.load(Path(__file__).parent / "conf" / "config.yaml")
    if cfg.data.get("window"):
        raise ValueError("written for the full-window sample (data.window: null)")
    files = sorted(Path(cfg.data.raw_dir).glob("*.csv"))
    lab = pd.concat(read(f, usecols=["Label"]) for f in files)
    counts = lab["label"].value_counts()
    keep_p = targets(counts, cfg.data.n_rows, cfg.data.min_per_class) / counts
    rng = np.random.default_rng(cfg.seed)
    parts = []
    for i, f in enumerate(files):  # same draw as prepare_data.main
        df = read(f)
        df = df[rng.random(len(df)) < df["label"].map(keep_p).fillna(0).to_numpy()]
        parts.append(df.assign(source_file=i, source_row=df.index))
    df = pd.concat(parts).replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

    sample = pd.read_parquet(cfg.data.path)
    feats = [c for c in sample.columns if c != "label"]
    if len(df) != len(sample) or not (df["label"].to_numpy() == sample["label"].to_numpy()).all() \
            or not np.allclose(df[feats].to_numpy(np.float64), sample[feats].to_numpy(np.float64), equal_nan=True):
        raise RuntimeError("the replayed draw does not match the sample: different raw files or package versions")

    out = df[["source_file", "source_row", "label"]].copy()
    for task in (2, 8, 34):
        _, y, _, _ = load_task(cfg.data.path, task)
        for rep in range(3):
            fold = np.empty(len(y), np.int8)
            for k, (_, te) in enumerate(StratifiedKFold(cfg.cv.folds, shuffle=True, random_state=cfg.seed + rep)
                                        .split(np.zeros(len(y)), y)):
                fold[te] = k
            out[f"fold_t{task}_r{rep}"] = fold
    OUT.mkdir(exist_ok=True)
    out.to_csv(OUT / "sample_index.csv.gz", index_label="sample_row")
    (OUT / "sample_files.txt").write_text("\n".join(f.name for f in files) + "\n")
    log.info("wrote %s: %d rows from %d files", OUT / "sample_index.csv.gz", len(out), len(files))


if __name__ == "__main__":
    main()
