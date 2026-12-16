"""Merge the per-fold evasion CSVs (EVASION_TAG=_f<k>) into task<t><sfx>.csv + _summary.csv."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, "code")
from evasion import summarise
d = Path("results/evasion")
for t, sfx in (("2", ""), ("8", ""), ("34", ""), ("2", "_val")):
    parts = sorted(d.glob(f"task{t}{sfx}_f[0-9].csv"))
    if not parts:
        continue
    df = pd.concat([pd.read_csv(p) for p in parts])
    df.to_csv(d / f"task{t}{sfx}.csv", index=False)
    summarise(df.to_dict("records"), ["model", "attack", "eps", "family"]).to_csv(d / f"task{t}{sfx}_summary.csv")
    print(t, sfx, [p.name for p in parts], len(df))
