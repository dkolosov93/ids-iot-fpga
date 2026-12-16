"""Exported float cnn cell -> DPU xmodel (DPUCZDX8G B4096 on the KV260). Runs INSIDE the Vitis AI 3.5 container:

    code/sif.sh dpu python code/deploy_dpu.py models/board/task8/mrmr__cnn     # -> <cell>/dpu/

Post-training quantization with vai_q_pytorch (calibrate on calib.npy = training rows; test mode on the first
N_EVAL test rows at batch 1, since nndct only exports batch-1 graphs), then vai_c_xir. Writes
<cell>/dpu/{cnn.xmodel, compile.log, quant.json}. Fails unless the xmodel is exactly one DPU subgraph:
more means an op fell back to the ARM mid-graph.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from pytorch_nndct.apis import torch_quantizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from libs.nets import load_float

ARCH = Path(__file__).resolve().parent / "board" / "dpu_b4096.json"
N_EVAL = 2000  # CPU int8 simulation, batch 1; the full split is scored on the board


def main() -> None:
    cell = Path(sys.argv[1])
    out, work = cell / "dpu", cell / "dpu" / "work"
    net = load_float(cell / "net.pt")
    calib = torch.from_numpy(np.load(cell / "calib.npy"))
    X, y = torch.from_numpy(np.load(cell / "test_pre.npy")[:N_EVAL]), np.load(cell / "y_test.npy")[:N_EVAL]
    dummy = calib[:1]
    with torch.no_grad():
        float_acc = float((net(X).argmax(1).numpy() == y).mean())
        for mode in ("calib", "test"):
            q = torch_quantizer(mode, net, (dummy,), output_dir=str(work), device=torch.device("cpu"))
            qm = q.quant_model.eval()
            if mode == "calib":
                for i in range(0, len(calib), 8):
                    qm(calib[i:i + 8])
                q.export_quant_config()
            else:
                int8_acc = float((np.array([qm(X[i:i + 1]).argmax(1).item() for i in range(len(X))]) == y).mean())
                qm(dummy)  # the export traces the last forward: keep it batch 1
                q.export_xmodel(output_dir=str(work), deploy_check=False)

    xm = next(work.glob("*_int.xmodel"))
    r = subprocess.run(["vai_c_xir", "-x", str(xm), "-a", str(ARCH), "-o", str(out), "-n", "cnn"],
                       capture_output=True, text=True, check=False)
    log = r.stdout + r.stderr
    (out / "compile.log").write_text(log)
    m = re.search(r"DPU subgraph number\s+(\d+)", log)
    n_sg = int(m.group(1)) if m else -1
    if r.returncode or n_sg != 1:
        sys.exit(f"vai_c_xir rc {r.returncode}, {n_sg} DPU subgraphs (need 1): see {out / 'compile.log'}")
    res = {"float_acc": float_acc, "int8_acc_cpu_sim": int8_acc, "n_eval": len(y), "dpu_subgraphs": n_sg,
           "xmodel_kb": round((out / "cnn.xmodel").stat().st_size / 1024, 1)}
    (out / "quant.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
