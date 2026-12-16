"""Capture file of every sample row, for the capture-grouped CV check (run_capture.sh).

    PYTHONPATH=code python code/build_capture_groups.py   # -> dataset/processed/capture_group.npy, capture_files.json

The merged CSV release has no capture id, but the per-attack CSV release (one CSV per capture file, folders named
after the attack) has. Each sample row is matched to the per-attack CSVs by a hash of its feature values. A row found
in several files takes a file of its own label (else the first candidate); a row found in none gets -1.
"""
import glob
import json
import logging
import os

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from pandas.util import hash_pandas_object

log = logging.getLogger(__name__)
PER_ATTACK = "dataset/raw/CICIoT2023_perattack"   # the extracted CSV folder of the per-attack release
OUT = "dataset/processed"


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    cfg = OmegaConf.load(os.path.join(os.path.dirname(__file__), "conf", "config.yaml"))
    s = pd.read_parquet(cfg.data.path)
    files = sorted(glob.glob(f"{PER_ATTACK}/*/*.csv"))
    if not files:
        raise FileNotFoundError(f"no per-attack CSVs under {PER_ATTACK}/<attack>/")
    feat = list(pd.read_csv(files[0], nrows=2).columns)
    sh = hash_pandas_object(s[feat].astype("float64"), index=False).values
    folder = [os.path.basename(os.path.dirname(f)).replace("Benign_Final", "BenignTraffic") for f in files]
    hit: dict[int, set[int]] = {}
    for i, f in enumerate(files):
        h = hash_pandas_object(pd.read_csv(f)[feat].astype("float64"), index=False).values
        for x in np.unique(h[np.isin(h, sh)]):
            hit.setdefault(int(x), set()).add(i)
    lab = s["label"].astype(str).to_numpy()
    g = np.full(len(s), -1)
    for r, x in enumerate(sh):
        c = sorted(hit.get(int(x), ()))
        if c:
            same = [i for i in c if folder[i] == lab[r]]
            g[r] = (same or c)[0]
    log.info("rows matched: %.1f%%, capture files used: %d", 100 * (g >= 0).mean(), len(set(g[g >= 0])))
    os.makedirs(OUT, exist_ok=True)
    np.save(f"{OUT}/capture_group.npy", g)
    with open(f"{OUT}/capture_files.json", "w") as fh:
        json.dump([os.path.relpath(f, PER_ATTACK) for f in files], fh)


if __name__ == "__main__":
    main()
