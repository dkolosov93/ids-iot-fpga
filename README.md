# ids-iot-fpga

Code for *Explainable Artificial Intelligence for IoT Device Intrusion Detection with FPGA Implementation*: intrusion detection on CICIoT2023 with SHAP explanations, run on a Kria KV260 (Arm cores, DPU, NPU, FINN and a tree engine on the FPGA).

## Data

CICIoT2023 is not included. Download it from the [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/iotdataset-2023.html) and put the files here:

- merged CSV files in `dataset/raw/CICIoT2023/`
- per-attack CSV files in `dataset/raw/CICIoT2023_perattack/<attack>/` (only for the capture-file check)
- `BenignTraffic.pcap`, `DDoS-ICMP_Flood.pcap` and the `pcap2csv` extractor anywhere, set `PCAP_DIR` and `PCAP2CSV` (only for the feature-extraction timing)

`data/sample_index.csv.gz` lists the 310,886 sampled rows: source file (`data/sample_files.txt`), row, label and test folds.

## Setup

- Python: [uv](https://docs.astral.sh/uv/) and `env/setup_env.sh`, versions in `env/requirements*.txt`
- DPU and NPU models: [Vitis AI](https://github.com/Xilinx/Vitis-AI) 3.5 and 6.2 images, paths in `code/sif.sh`
- FPGA builds: Vivado and Vitis 2025.2, [FINN](https://github.com/Xilinx/finn) v1.0.0-alpha (see `code/finn_build/README.md`) and the Kria DPU reference design (`KRIA_DPU_DIR`)
- Board: KV260 with PetaLinux 2025.2, reached over ssh as `KV260_HOST` (default `root@kv260`). Packages from `env/requirements-board.txt` go in `$KV260_DIR/venv` (default `/home/root/ids`). The board scripts also read `DPU_INC` and `TRAIN_HOST`.

## Run

From the repository root, in this order:

1. `scripts/01_data.sh`: sample and data checks
2. `scripts/02_cv.sh`: cross-validation, checks, operating points, statistics
3. `scripts/03_export.sh`, then `code/finn_build/` and `code/pl_trees/`: board models and overlays
4. `scripts/04_board.sh`: latency, throughput and power on the board
5. `scripts/05_evasion_shap.sh`: evasion attacks, SHAP, masking test
6. `scripts/06_paper.sh`: tables and figures in `results/`

Steps 2 and 5 take days on one GPU server and resume where they stopped.

## License

MIT. CICIoT2023 has its own terms.
