"""All finished cells -> results/cv/summary.csv (one row per task x fs x model, mean and std).

Only summaries of the current protocol are kept: a cell_hash (pre-hash cells are older code) and n_features equal to
the run's width (N_FEATURES, default 36; 39 for results/cv_39). Skipped cells are logged.
"""
import json
import logging
import os
import sys
from pathlib import Path

import pandas as pd


log = logging.getLogger(__name__)


def main(root: Path = Path("results/cv"), n_features: int = int(os.environ.get("N_FEATURES", 36))) -> pd.DataFrame:
    logging.basicConfig(level=logging.INFO)
    rows = []
    for p in sorted(root.glob("task*/*/summary.json")):
        r = json.loads(p.read_text())
        if "cell_hash" in r and r.get("n_features") == n_features:
            rows.append(r)
        else:
            log.warning("skipped %s: cell_hash %s, n_features %s (expected %d)", p.parent, r.get("cell_hash"),
                        r.get("n_features"), n_features)
    if not rows:
        raise FileNotFoundError(f"no summary.json under {root}")
    df = pd.DataFrame(rows).drop(columns="classes").sort_values(["task", "macro_f1_mean"], ascending=[True, False])
    df.to_csv(root / "summary.csv", index=False)
    print(df.groupby("task").head(5)[["task", "fs", "model", "macro_f1_mean", "macro_f1_std", "accuracy_mean"]])
    return df


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:2]))  # optional root, e.g. results/cv_39 (with N_FEATURES=39)
