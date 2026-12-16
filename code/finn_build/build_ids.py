"""FINN build of one IDS model for the KV260 (run inside FINN's docker, see README.md).

    ./finn/run-docker.sh python $PWD/build_ids.py models/task8_none        (from code/finn_build, after source env.sh)
      -> builds/task8_none/  (bitfile, driver, deploy/, reports: resources, timing, throughput estimate)
    ./finn/run-docker.sh python $PWD/build_ids.py models/task8_none 300 builds/task8_none
      -> builds/task8_none_300mhz/: same model at 300 MHz, reusing that build's per-layer folding, so only the
         clock differs (FIFO depths are re-sized for the new clock)

Input: the folder export_finn.py writes on the training server (model.onnx = Brevitas QONNX, verify_input/output.npy, meta.json;
INT8 input codes when meta.json says input_datatype INT8).
The head gets a TopK(1), so the accelerator returns the class index, not 34 float logits.
"""
import json
import sys
from pathlib import Path

import finn.builder.build_dataflow as build
import finn.builder.build_dataflow_config as cfg
import numpy as np
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.general import GiveReadableTensorNames, GiveUniqueNodeNames
from qonnx.transformation.insert_topk import InsertTopK

ROOT = Path(__file__).resolve().parent


def step_add_topk(model: ModelWrapper, _cfg) -> ModelWrapper:
    model = model.transform(InsertTopK(k=1))
    return model.transform(GiveUniqueNodeNames()).transform(GiveReadableTensorNames())


def step_int8_input(model: ModelWrapper, _cfg) -> ModelWrapper:
    """The PS sends INT8 codes (export_finn.py, meta input_datatype): the graph input starts with Mul(input_scale),
    which streamlining moves into the first layer's thresholds, and the driver packs 1 byte per feature."""
    model.set_tensor_datatype(model.graph.input[0].name, DataType["INT8"])
    return model


def main(src: str, mhz: int = 100, fold_from: str = "") -> None:
    src = (ROOT / src).resolve()
    out = ROOT / "builds" / (src.name if mhz == 100 else f"{src.name}_{mhz}mhz")
    fold = str(ROOT / fold_from / "auto_folding_config.json") if fold_from else None
    # FINN 1.0 default = phases; phase_prepare_model is these two steps, then our TopK
    int8 = json.loads((src / "meta.json").read_text()).get("input_datatype") == "INT8"  # older exports: float input
    steps = (["step_qonnx_to_finn", "step_tidy_up"] + [step_int8_input] * int8 + [step_add_topk]
             + cfg.default_build_dataflow_steps[1:])
    # with TopK the graph outputs the class index, so verify against argmax of the Brevitas logits
    top1 = np.load(src / "verify_output.npy").argmax(-1).reshape(1, 1)
    np.save(src / "verify_top1.npy", top1)
    conf = cfg.DataflowBuildConfig(
        output_dir=str(out),
        steps=steps,
        board="KV260_SOM",
        shell_flow_type=cfg.ShellFlowType.VIVADO_ZYNQ,
        synth_clk_period_ns=1000.0 / mhz,  # fabric clock; the overlay must set the same rate (mk_overlay.sh)
        # folding: FINN unrolls layers until its estimate meets target_fps, or reuses another build's choice.
        # 1 M flows/s at 100 MHz = 100 cycles per flow; scaled with the clock so every build gets the same folding
        # budget (a 300 MHz build aims at 3 M/s, as the 300 MHz rebuilds of the 100 MHz folding did)
        target_fps=None if fold else 1_000_000 * mhz // 100,
        folding_config_file=fold,
        # only checks after step_add_topk: earlier ones would compare logits with the top-1 index
        verify_steps=[cfg.VerificationStepType.STREAMLINED_PYTHON, cfg.VerificationStepType.FOLDED_HLS_CPPSIM],
        verify_input_npy=str(src / "verify_input.npy"),
        verify_expected_output_npy=str(src / "verify_top1.npy"),
        generate_outputs=[cfg.DataflowOutputType.ESTIMATE_REPORTS, cfg.DataflowOutputType.STITCHED_IP,
                          cfg.DataflowOutputType.BITFILE, cfg.DataflowOutputType.PYNQ_DRIVER,
                          cfg.DataflowOutputType.DEPLOYMENT_PACKAGE],
        save_intermediate_models=True,
    )
    build.build_dataflow_cfg(str(src / "model.onnx"), conf)


if __name__ == "__main__":
    main(sys.argv[1], *(int(a) if i == 0 else a for i, a in enumerate(sys.argv[2:])))
