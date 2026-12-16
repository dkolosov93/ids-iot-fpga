"""Seeding and the per-run environment record."""
import hashlib
import json
import os
import platform
import random
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf


def seed_everything(seed: int) -> None:
    # only reaches child processes (str hashing is fixed at interpreter start; run_cv re-execs with it set)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256_prefix(path: str, n: int = 12) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:n]


CODE = Path(__file__).resolve().parents[1]


def code_hash() -> str:
    """sha256 prefix over what one CV cell executes: run_cv.py and libs/*.py (not the board/paper code)."""
    h = hashlib.sha256()
    for p in [CODE / "run_cv.py", *sorted((CODE / "libs").glob("*.py"))]:
        h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()[:12]


def cell_hash(cfg: DictConfig) -> dict:
    """Hashes that decide whether a finished cell is still current: the resolved config cut to this cell (other
    models' / FS' params, the explain block and the top-level nn_train recipe, which only reaches a cell merged into
    its own model_params, do not invalidate it), the code, and the data file."""
    c = OmegaConf.to_container(cfg, resolve=True)
    for k in ("explain", "save_model", "nn_train"):
        c.pop(k, None)
    for k, key in (("model_params", cfg.model), ("fs_params", cfg.fs), ("subsample", cfg.model)):
        c[k] = (c.get(k) or {}).get(key)
    conf = hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:12]
    code, data = code_hash(), sha256_prefix(cfg.data.path)
    return {"config_sha256": conf, "code_sha256": code, "data_sha256": data,
            "cell_hash": hashlib.sha256(f"{conf}{code}{data}".encode()).hexdigest()[:12]}


def write_env(out: Path, data_path: str) -> None:
    env = {
        "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "host": platform.node(), "data_sha256": sha256_prefix(data_path), "code_sha256": code_hash(),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "packages": sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions()),
    }
    (out / "env.json").write_text(json.dumps(env, indent=1))
