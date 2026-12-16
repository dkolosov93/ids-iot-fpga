#!/usr/bin/env bash
# Run a command inside a Vitis AI container (Singularity / Apptainer), from the repository root.
#   code/sif.sh dpu python code/deploy_dpu.py models/board/task8/mrmr__cnn     Vitis AI 3.5, DPUCZDX8G B4096
#   code/sif.sh npu python3 code/deploy_npu.py models/board/task8/mrmr__cnn    Vitis AI 6.2 vaisw, ZU_NPU_IP_1104
set -eo pipefail  # no -u: the 6.2 settings.sh fails under it
VITIS_AI_DPU_SIF=${VITIS_AI_DPU_SIF:-sif/vitis-ai-pytorch-cpu-3.5.sif}  # Vitis AI 3.5 PyTorch CPU image
VITIS_AI_NPU_SIF=${VITIS_AI_NPU_SIF:-sif/vitis-ai-npu-6.2.sif}          # Vitis AI 6.2 NPU image
VITIS_AI_62_DIR=${VITIS_AI_62_DIR:-vai62/Vitis-AI}                     # Vitis AI 6.2 checkout (npu_ip/settings.sh)
VAISW_HOME=${VAISW_HOME:-.vaisw_home}  # container home: the compiler caches ~20 MB per network in ~/.amd/vaisw
T=${1:?dpu|npu}; shift
case $T in
  dpu) exec singularity exec --bind "$PWD" --pwd "$PWD" --env PYTHONUNBUFFERED=1 "$VITIS_AI_DPU_SIF" \
         bash -lc 'source /opt/vitis_ai/conda/etc/profile.d/conda.sh && conda activate vitis-ai-pytorch && exec "$@"' _ "$@" ;;
  npu) IP=ZU_NPU_IP_1104; VAI62=$(realpath "$VITIS_AI_62_DIR"); mkdir -p "$VAISW_HOME"
       exec singularity exec --nv --bind "$PWD" --bind "$VAI62" --env PYTHONUNBUFFERED=1 --home "$(realpath "$VAISW_HOME")" \
         "$VITIS_AI_NPU_SIF" \
         bash -c "source /usr/cuda_venv/bin/activate && source $VAI62/npu_ip/settings.sh $IP \"\" || exit 1; export NPU_IP=$IP; cd $PWD && $*" ;;
  *) echo "usage: $0 dpu|npu CMD..." >&2; exit 2 ;;
esac
