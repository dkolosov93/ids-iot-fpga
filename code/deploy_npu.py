"""Exported float cnn cell -> ZU NPU snapshot (Vitis AI 6.2 vaisw, ZU_NPU_IP_1104). Runs INSIDE the vaisw container:

    code/sif.sh npu python3 code/deploy_npu.py models/board/task8/mrmr__cnn    # -> <cell>/npu/snapshot/

There is no quantize call and no compiler CLI: vaisw's sitecustomize hook turns ordinary forwards into a
calibrate-and-compile pass, configured by VAISW_* variables it reads once at interpreter start (hence the
re-exec). The calibration set is whatever goes through the net, so only training rows (calib.npy) do.
Too few forwards exit 0 with an empty snapshot, so the gate is snapshot.dump.infos for the right IP.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from libs.nets import load_float

N_CALIB = 200  # below ~16 the frontend writes nothing


def pad_input(net: torch.nn.Module, calib: torch.Tensor) -> tuple:
    """A Linear-first net whose input count is a multiple of 4 gets one zero input column (zero weights: same function).
    vaisw puts an ARM-side CHANNEL_PAD before the NPU only when the count is not a multiple of 4; without it the NPU
    read unstable input on the board (20-input MLP / DNN: two runs of one row disagreed by up to the full INT8 range).
    The board runners zero-pad each row to the snapshot's input size."""
    first = net[0] if isinstance(net, torch.nn.Sequential) else None
    if not isinstance(first, torch.nn.Linear) or first.in_features % 4:
        return net, calib
    pad = torch.nn.Linear(first.in_features + 1, first.out_features)
    with torch.no_grad():
        pad.weight.zero_()
        pad.weight[:, :first.in_features] = first.weight
        pad.bias.copy_(first.bias)
    net[0] = pad
    return net, torch.nn.functional.pad(calib, (0, 1))


def main() -> None:
    cell = Path(sys.argv[1]).resolve()
    snap = cell / "npu" / "snapshot"
    env = {"VAISW_SNAPSHOT_DIRECTORY": str(snap), "VAISW_QUANTIZATION_OUTPUTTYPE": "classification"}
    if any(os.environ.get(k) != v for k, v in env.items()):
        os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, **env})
    net, calib = pad_input(load_float(cell / "net.pt"), torch.from_numpy(np.load(cell / "calib.npy")[:N_CALIB]))
    with torch.no_grad():
        for i in range(len(calib)):  # batch 1: the snapshot's batch is the calibration batch
            net(calib[i:i + 1])
    infos = list((snap / "embedded_export").rglob("snapshot.dump.infos"))
    if not infos:
        sys.exit(f"no snapshot.dump.infos under {snap}: empty snapshot")
    board = json.loads(infos[0].read_text()).get("boardname")
    if board != os.environ["NPU_IP"]:
        sys.exit(f"snapshot built for {board}, not {os.environ['NPU_IP']}")
    print(json.dumps({"snapshot": str(snap), "ip": board, "calib": len(calib), "npu_inputs": calib.shape[-1]}))


if __name__ == "__main__":
    main()
