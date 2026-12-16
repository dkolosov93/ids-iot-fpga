# RUNS ON THE KV260 (sh). Hardware readback for every result JSON (bench.sh, pwr.sh):
#   sh hw.sh       -> JSON fragment: "board": "<hostname>", "overlays": "...", "pl_clk_hz": [pl0, pl1, pl2, pl3], "temp_c": T, "temps_c": [...]
#   sh hw.sh temp  -> T only (the hottest SoC sensor, deg C; null when none is readable)
# PL clocks: the common clock framework's pl<k>_ref rates (debugfs, mounted here if needed; else clk_summary's rate
# column); -1 when unreadable. Temperatures: every hwmon temp*_input (m deg C) and the xilinx-ams iio channels
# ((raw + offset) * scale, m deg C); temp_c is their maximum.
temps() {
  for t in /sys/class/hwmon/hwmon*/temp*_input; do [ -r "$t" ] && awk '{printf "%.1f\n", $1 / 1000}' "$t"; done
  for d in /sys/bus/iio/devices/iio:device*; do
    [ "$(cat "$d/name" 2>/dev/null)" = xilinx-ams ] || continue
    for r in "$d"/in_temp*_raw; do
      b=${r%_raw}; [ -r "${b}_scale" ] || continue
      echo "$(cat "$r") $(cat "${b}_offset" 2>/dev/null || echo 0) $(cat "${b}_scale")" | awk '{printf "%.1f\n", ($1 + $2) * $3 / 1000}'
    done
  done
}
tmax() { temps | awk 'NR == 1 || $1 > m {m = $1} END {print NR ? m : "null"}'; }
[ "$1" = temp ] && { tmax; exit; }
[ -e /sys/kernel/debug/clk ] || mount -t debugfs none /sys/kernel/debug 2>/dev/null
clk() {
  c=/sys/kernel/debug/clk/$1/clk_rate
  s=/sys/kernel/debug/clk/clk_summary
  if [ -r "$c" ]; then cat "$c"
  elif [ -r "$s" ]; then awk -v c="$1" '$1 == c {r = $5} END {print r ? r : -1}' "$s"
  else echo -1; fi
}
printf '"board": "%s", "overlays": "%s", "pl_clk_hz": [%s, %s, %s, %s], "temp_c": %s, "temps_c": [%s]' \
  "$(hostname)" "$(ls /sys/kernel/config/device-tree/overlays/ 2>/dev/null | tr '\n' ' ')" \
  "$(clk pl0_ref)" "$(clk pl1_ref)" "$(clk pl2_ref)" "$(clk pl3_ref)" "$(tmax)" "$(temps | paste -sd, -)"
