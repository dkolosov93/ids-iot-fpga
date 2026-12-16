# FINN builds

4-bit MLP, DNN and CNN for the KV260. Needs [FINN](https://github.com/Xilinx/finn) v1.0.0-alpha (clone it here as `finn/`) and Vivado/Vitis 2025.2. Run everything from this folder.

- `env.sh`: source before `./finn/run-docker.sh`; sets `FINN_XILINX_PATH` and `FINN_XILINX_VERSION` (default `/opt/AMD`, 2025.2)
- `build_all.sh`: builds every model in `models/` at 250 MHz and packages each as an overlay
- `build_ids.py`: one build
- `mk_overlay.sh`: turns a build into a Kria overlay; uses `KRIA_DPU_DIR` (default `../dpu`)
- `collect_resources.py`: post-synthesis resources of all builds to CSV
- `models/`: QONNX files from `code/export_finn.py`
- `builds/`, `xsa/`, `overlays/`, `tmp/`: outputs. Keep `tmp/` until the overlays are packaged.

Build everything:

```
./build_all.sh > build_all.log 2>&1
```

On the board, `code/board/run_finn.cpp` drives the accelerator with the same register sequence as FINN's PYNQ driver. `code/board/bench.sh finn` and `power.sh finn` run it.
