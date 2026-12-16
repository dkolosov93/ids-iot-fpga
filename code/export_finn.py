"""Fold-0 4-bit model (cnn_finn, mlp_finn or dnn_finn) -> QONNX for FINN, plus what the PS side and FINN's verify step need.

    .venv-finn/bin/python code/export_finn.py task=8 fs=mrmr                 # -> models/finn/task8_mrmr/
    .venv-finn/bin/python code/export_finn.py task=8 fs=none model=mlp_finn  # -> models/finn/task8_none_mlp_finn/

Reads the cell's saved config (results/cv/task{t}/{fs}__{model}/.hydra/config.yaml), refits it on
fold 0 and writes:
  model.onnx            QONNX (Brevitas Quant nodes), INT8 input: q = clip(round(x / input_scale), -128, 127) of the
                        preprocessed features x (round half to even), quantised on the PS; the net's 8-bit input
                        quantizer becomes a Mul(input_scale) that FINN streamlines into the first layer.
                        (1, 1, 1, d) for the cnn, (1, d) for the mlp / dnn
  preprocess.joblib     signed log1p + scaler + FS, run on the PS in front of the PL accelerator
  verify_input.npy      one test sample as INT8 values (float32 array), model.onnx input shape } FINN DataflowBuildConfig
  verify_output.npy     the Brevitas model's logits for it            } verify_* files
  X_test.npy y_test.npy raw fold-0 test split, for on-board accuracy
  test_pre.npy          that split preprocessed, float32 (n, d): run_finn quantises it with meta.json input_scale
  meta.json
"""
import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from brevitas.export import export_qonnx
from libs.models import fit_fold0
from libs.nets import infer
from omegaconf import OmegaConf

log = logging.getLogger(__name__)


class Int8In(torch.nn.Module):
    """Stands in for the input QuantIdentity once the PS sends its integer codes: q * scale is its exact output."""

    def __init__(self, scale: torch.Tensor):
        super().__init__()
        self.register_buffer("scale", scale.detach().reshape(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = OmegaConf.from_cli(sys.argv[1:])
    model = args.get("model", "cnn_finn")
    cell = Path("results/cv") / f"task{args.task}" / f"{args.fs}__{model}"
    cfg = OmegaConf.load(cell / ".hydra" / "config.yaml")
    pipe, X, y, _, te, classes, feats = fit_fold0(cfg)
    prep, net = pipe[:-1], pipe[-1].net_  # SMOTE is a no-op at transform time
    Xp = np.asarray(prep.transform(X[te]), np.float32)
    seq = net.features if model == "cnn_finn" else net
    scale = seq[0].act_quant.scale()
    s = float(scale)
    to_int8 = lambda a: np.clip(np.round(a / np.float32(s)), -128, 127).astype(np.float32)  # np.round: half to even
    x4 = Xp[:1].reshape(1, 1, 1, -1) if model == "cnn_finn" else Xp[:1]
    q4, ref, logits = to_int8(x4), infer(net, x4), infer(net, Xp)
    seq[0] = Int8In(scale)
    assert np.array_equal(infer(net, to_int8(Xp)), logits), "INT8 input does not reproduce the 8-bit input quantizer"

    out = Path("models/finn") / (f"task{args.task}_{args.fs}" + ("" if model == "cnn_finn" else f"_{model}"))
    out.mkdir(parents=True, exist_ok=True)
    export_qonnx(net, torch.from_numpy(q4), str(out / "model.onnx"))
    joblib.dump(prep, out / "preprocess.joblib")
    np.save(out / "verify_input.npy", q4)
    np.save(out / "verify_output.npy", ref)
    np.save(out / "X_test.npy", X[te])
    np.save(out / "y_test.npy", y[te])
    np.save(out / "test_pre.npy", np.ascontiguousarray(Xp))  # run_finn reads C-order only; FS column masks give F-order
    acc = float((logits.argmax(1) == y[te]).mean())
    (out / "meta.json").write_text(json.dumps({
        "task": cfg.task, "fs": cfg.fs, "model": model, "classes": classes, "d_in": Xp.shape[1], "fold0_brevitas_accuracy": acc,
        "input_scale": s, "input_datatype": "INT8",
        "bits": {k: cfg.model_params[model][k] for k in ("input_bits", "weight_bits", "act_bits", "edge_weight_bits")},
        "raw_features": feats}, indent=1))
    log.info("wrote %s (fold-0 accuracy %.4f)", out, acc)


if __name__ == "__main__":
    main()
