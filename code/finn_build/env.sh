# source env.sh (from this folder) before ./finn/run-docker.sh
F=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)  # this folder: models/, builds/, tmp/
export FINN_XILINX_PATH=${FINN_XILINX_PATH:-/opt/AMD} FINN_XILINX_VERSION=${FINN_XILINX_VERSION:-2025.2}  # Vivado / Vitis install
export FINN_HOST_BUILD_DIR=$F/tmp      # FINN's scratch (large; mk_overlay.sh needs it, delete only after packaging)
export PLATFORM_REPO_PATHS=/opt/xilinx/platforms          # unused for Zynq builds
export NUM_DEFAULT_WORKERS=8
export FINN_DOCKER_EXTRA="-v $F:$F "   # models/ and builds/ visible in the container
