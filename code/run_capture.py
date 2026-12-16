"""Capture-file check: run_cv.py with all rows of one source capture file (CICIoT2023 per-attack CSV) in one fold.

Kept outside run_cv.py and libs/ so the code hash, and with it every finished grid cell, stays valid. The group ids come
from dataset/processed/capture_group.npy (one id per parquet row, -1 = row found in no per-attack CSV).
    python code/run_capture.py task=2 fs=none model=lgbm cv.folds=4 +capture_grouped=true \
        +capture_groups=dataset/processed/capture_group.npy hydra.run.dir=...      (see code/run_capture.sh)
"""
import os
import sys

import hydra
import numpy as np
import pandas as pd
import run_cv
from sklearn.model_selection import StratifiedGroupKFold

_splits = run_cv.splits


def splits(cfg, X, y, seed):
    if not cfg.get("capture_grouped", False):
        return _splits(cfg, X, y, seed)
    g = np.load(cfg.capture_groups).astype(np.int64)
    assert len(g) == len(y), "capture_groups must align with the parquet rows"
    miss = g < 0  # rows found in no per-attack CSV (0.3%): one group per distinct feature row
    h = pd.util.hash_pandas_object(pd.DataFrame(X[miss]), index=False).to_numpy()
    g[miss] = g.max() + 1 + np.unique(h, return_inverse=True)[1]
    run_cv.log.info("CAPTURE-GROUPED run: %d rows in %d groups (%d unmatched rows)", len(y), len(np.unique(g)), miss.sum())
    return StratifiedGroupKFold(cfg.cv.folds, shuffle=True, random_state=seed).split(X, y, g)


run_cv.splits = splits  # main() looks splits up in run_cv's globals

if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": "0"})
    # re-wrap: hydra resolves config_path="conf" against the calling module, which is no longer run_cv as __main__
    hydra.main(config_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "conf"), config_name="config",
               version_base=None)(run_cv.main.__wrapped__)()
