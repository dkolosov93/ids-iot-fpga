#!/usr/bin/env bash
# Build PC: PL-tree XSA (build_bit.tcl) -> Kria runtime overlay (xmutil loadapp <name>), packaged exactly like the FINN
# overlays (code/finn_build/mk_overlay.sh): the DPU tree's mkoverlay.sh (createdts, AFI 4,5 = HP0 at 128 bit), then the
# PL clock set to the exact divider rate 1500 MHz / N nearest MHZ (createdts writes Vivado's rounded rate, which the clock driver rounds down).
#   ./mk_overlay.sh vivado/pltrees_multi_250_x.xsa pltrees_multi 250  -> overlays/pltrees_multi/
set -eo pipefail  # no -u: AMD settings64.sh reads unset variables
XSA=$(realpath "${1:?xsa}"); NAME=${2:?overlay name}; MHZ=${3:?MHz the XSA was closed at}
F=$(cd "$(dirname "$0")" && pwd)
XILINX_DIR=${FINN_XILINX_PATH:-/opt/AMD}/${FINN_XILINX_VERSION:-2025.2}  # Vivado / Vitis install
D=${KRIA_DPU_DIR:-$F/../dpu}  # Kria DPU reference tree with overlays/mkoverlay.sh (createdts packaging)
export DISPLAY=${DISPLAY:-:1} XAUTHORITY=${XAUTHORITY:-/run/user/$(id -u)/gdm/Xauthority}  # createdts (xsct) needs X
( source "$XILINX_DIR/Vitis/settings64.sh" >/dev/null 2>&1 && cd "$D" && ./overlays/mkoverlay.sh "$NAME" "$XSA" | tail -3 )
mkdir -p "$F/overlays"; rm -rf "$F/overlays/$NAME"; mv "$D/overlays/$NAME" "$F/overlays/"
cd "$F/overlays/$NAME"
# exact achievable rate: the PL clock is the 1500 MHz PLL / an integer N (N nearest 1500 / MHZ: 300 -> /5, 250 -> /6,
# 214 -> /7 = 214.285714 MHz), written rounded UP to the Hz so the driver's round-down lands on PLL / N, not PLL / (N+1)
N=$(( (1500 + MHZ / 2) / MHZ )); HZ=$(( (1500000000 + N - 1) / N ))
sed -i -E "s/assigned-clock-rates = <[0-9]+>;/assigned-clock-rates = <${HZ}>;/" "$NAME.dtsi"
grep -q "<${HZ}>" "$NAME.dtsi" || { echo "clock line not found in $NAME.dtsi"; exit 1; }
( source "$XILINX_DIR/Vitis/settings64.sh" >/dev/null 2>&1 && dtc -@ -O dtb -o "$NAME.dtbo" "$NAME.dtsi" 2>/dev/null )
{ echo "xsa=$XSA"; echo "clock_fix=pl0 ${HZ} (1500 MHz / $N)"; } >> version.txt
echo "overlay ready: $F/overlays/$NAME"; ls
