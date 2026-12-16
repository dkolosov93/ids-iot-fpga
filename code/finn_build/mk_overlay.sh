#!/usr/bin/env bash
# FINN build -> Kria runtime overlay (xmutil loadapp <name>), no PYNQ needed on the board.
#   ./mk_overlay.sh task8_none finn_ids8        -> overlays/finn_ids8/{bit.bin, dtbo, dtsi, shell.json, version.txt}
#   ./mk_overlay.sh task8_none_300mhz finn_ids8_300 300     (MHZ: the build's synth clock, default 100)
# 1. find the build's Vivado project (its impl bitstream has the same md5 as builds/<build>/bitfile/finn-accel.bit)
# 2. export an XSA from it
# 3. package with the DPU tree's mkoverlay.sh (createdts, AFI 4,5 = HP0 at 128 bit, which FINN's IODMA uses too)
# 4. set the PL clock to the exact divider rate nearest MHZ (1500 MHz / N): createdts writes what Vivado reports (99999001 Hz at 100) and the clock
#    driver rounds that DOWN (93.75 MHz); PYNQ would have set the build's clock from the .hwh
set -eo pipefail  # no -u: AMD settings64.sh reads many unset variables
B=${1:?build name, e.g. task8_none}; NAME=${2:?overlay name, e.g. finn_ids8}; MHZ=${3:-100}
F=$(cd "$(dirname "$0")" && pwd)
XILINX_DIR=${FINN_XILINX_PATH:-/opt/AMD}/${FINN_XILINX_VERSION:-2025.2}  # Vivado / Vitis install
KRIA_DPU_DIR=${KRIA_DPU_DIR:-$F/../dpu}  # Kria DPU reference tree with overlays/mkoverlay.sh (createdts packaging)
BIT=$(md5sum "$F/builds/$B/bitfile/finn-accel.bit" | cut -c1-32)
P=""
for d in "$F"/tmp/vivado_zynq_proj_*; do
  b=$(ls "$d"/finn_zynq_link.runs/impl_1/*.bit 2>/dev/null | head -1) || true
  [ -n "$b" ] && [ "$(md5sum "$b" | cut -c1-32)" = "$BIT" ] && P=$d && break
done
[ -n "$P" ] || { echo "no Vivado project in tmp/ matches builds/$B (FINN scratch cleaned?)"; exit 1; }
echo "project: $P"
mkdir -p "$F/xsa" "$F/overlays"
cat > "$F/xsa/$NAME.tcl" <<TCL
open_project $P/finn_zynq_link.xpr
open_run impl_1
write_hw_platform -fixed -include_bit -force $F/xsa/$NAME.xsa
TCL
( source "$XILINX_DIR/Vivado/settings64.sh" && cd "$F/xsa" && vivado -mode batch -nojournal -nolog -source "$NAME.tcl" > "$NAME.log" 2>&1 )
[ -f "$F/xsa/$NAME.xsa" ] || { echo "XSA export failed, see xsa/$NAME.log"; exit 1; }
# createdts (xsct) needs an X display: use the desktop session's
export DISPLAY=${DISPLAY:-:1} XAUTHORITY=${XAUTHORITY:-/run/user/$(id -u)/gdm/Xauthority}
( source "$XILINX_DIR/Vitis/settings64.sh" >/dev/null 2>&1 && cd "$KRIA_DPU_DIR" && ./overlays/mkoverlay.sh "$NAME" "$F/xsa/$NAME.xsa" | tail -3 )
rm -rf "$F/overlays/$NAME"; mv "$KRIA_DPU_DIR/overlays/$NAME" "$F/overlays/"
cd "$F/overlays/$NAME"
# exact achievable rate: the PL clock is the 1500 MHz PLL / an integer N (N nearest 1500 / MHZ: 300 -> /5, 250 -> /6,
# 214 -> /7 = 214.285714 MHz), written rounded UP to the Hz so the driver's round-down lands on PLL / N, not PLL / (N+1)
N=$(( (1500 + MHZ / 2) / MHZ )); HZ=$(( (1500000000 + N - 1) / N ))
sed -i -E "s/assigned-clock-rates = <[0-9]+>;/assigned-clock-rates = <${HZ}>;/" "$NAME.dtsi"
grep -q "<${HZ}>" "$NAME.dtsi" || { echo "clock line not found in $NAME.dtsi"; exit 1; }
( source "$XILINX_DIR/Vitis/settings64.sh" >/dev/null 2>&1 && dtc -@ -O dtb -o "$NAME.dtbo" "$NAME.dtsi" 2>/dev/null )
{ echo "finn_build=$B"; echo "clock_fix=pl0 ${HZ} (1500 MHz / $N) (exact; createdts writes Vivado's rounded rate, which the driver rounds down)"; } >> version.txt
echo "overlay ready: $F/overlays/$NAME"; ls
