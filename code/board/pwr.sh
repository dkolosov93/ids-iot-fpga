#!/bin/sh
# RUNS ON THE KV260: samples the SOM supply power (INA260 u14 = VCC_SOM, uW) every ~50 ms while CMD runs.
#   pwr.sh CMD...  -> one JSON line on stdout; CMD's own output goes to stderr
#   PWR_MARK=FILE pwr.sh CMD...  samples only while CMD keeps FILE in place (its timed loop, not load or exit)
# Every sample is timestamped (/proc/uptime, 10 ms resolution) and kept: "s_t" (s since the first sample) and "s_mw"
# (mW). The sampler loop uses shell builtins only (one `sleep` fork per sample); its own CPU share of the 4-core PS
# over its lifetime is "sampler_cpu_pct" (inside cpu_busy_pct). hw.sh adds board, overlays, PL clocks, temperature.
H=$(dirname "$0")
D=$(dirname "$(grep -l '^ina260_u14$' /sys/class/hwmon/hwmon*/name)"); P=$D/power1_input
f=$(mktemp)
M=${PWR_MARK:-}; [ -n "$M" ] && rm -f "$M"
sample() { read p < "$P"; read u _ < /proc/uptime; echo "$u $p"; read l < /proc/stat; echo "$l" > "$f.c1"; }
# /proc/stat "cpu" line at window start (c0) and at every sample (c1, last one = window end): PS busy % over 4 cores
read u0 _ < /proc/uptime
if [ -n "$M" ]; then (until [ -e "$M" ]; do sleep 0.01; done; read l < /proc/stat; echo "$l" > "$f.c0"
  while [ -e "$M" ]; do sample; sleep 0.05; done) > "$f" & s=$!
else (read l < /proc/stat; echo "$l" > "$f.c0"; while :; do sample; sleep 0.05; done) > "$f" & s=$!; fi
tc0=$(sh "$H/hw.sh" temp)
"$@" >&2; rc=$?
# sampler CPU: utime + stime + waited children (fields 14-17, clock ticks) over its lifetime
st=$(awk '{print $14 + $15 + $16 + $17}' "/proc/$s/stat" 2>/dev/null); read u1 _ < /proc/uptime
kill $s; wait $s 2>/dev/null
tck=$(getconf CLK_TCK 2>/dev/null || echo 100)
scpu=$(awk -v t="${st:-0}" -v k="$tck" -v a="$u0" -v b="$u1" 'BEGIN{printf "%.2f", (b > a) ? 100 * t / k / (b - a) / 4 : -1}')
ov=$(ls /sys/kernel/config/device-tree/overlays/ | tr '\n' ' ')
ui=$(cat "$D/update_interval" 2>/dev/null || echo -1)
# busy = all jiffies except idle + iowait (fields 5, 6); -1 when the window had no sample
cpu=$(cat "$f.c0" "$f.c1" 2>/dev/null | awk '{t=0; for(i=2;i<=NF;i++) t+=$i; T[NR]=t; I[NR]=$5+$6}
  END{print (NR==2 && T[2]>T[1]) ? sprintf("%.1f", 100*(1-(I[2]-I[1])/(T[2]-T[1]))) : -1}')
pct=$(sort -k2,2n "$f" | awk '{w[NR]=$2/1e6} END{printf "%.4f %.4f", NR ? w[int(NR*0.5)+1] : 0, NR ? w[(int(NR*0.95)>0 ? int(NR*0.95) : 1)] : 0}')
awk -v rc=$rc -v ov="$ov" -v cpu="$cpu" -v scpu="$scpu" -v ui="$ui" -v tc0="$tc0" -v pct="$pct" -v hw="$(sh "$H/hw.sh")" '
  {t[NR]=$1; w[NR]=$2/1e6; s+=w[NR]; q+=w[NR]*w[NR]}
  END{split(pct, p, " "); m = NR ? s/NR : 0; sd = NR > 1 ? sqrt((q - NR*m*m) / (NR-1)) : 0
    st = ""; sm = ""
    for (i = 1; i <= NR; i++) { st = st (i > 1 ? "," : "") sprintf("%.2f", t[i] - t[1]); sm = sm (i > 1 ? "," : "") sprintf("%d", w[i]*1e3) }
    printf "{\"rc\": %d, \"overlay\": \"%s\", \"n\": %d, \"power_w_mean\": %.4f, \"power_w_sd\": %.4f, \"power_w_p50\": %.4f, \"power_w_p95\": %.4f, ",
           rc, ov, NR, m, sd < 0 ? 0 : sd, p[1], p[2]
    printf "\"cpu_busy_pct\": %s, \"sampler_cpu_pct\": %s, \"update_interval_ms\": %s, \"t_first\": %.2f, \"t_last\": %.2f, \"span_s\": %.2f, ",
           cpu, scpu, ui, NR ? t[1] : 0, NR ? t[NR] : 0, NR ? t[NR] - t[1] : 0
    printf "\"temp_c_start\": %s, %s, \"s_t\": [%s], \"s_mw\": [%s]}\n", tc0, hw, st, sm}' "$f"
rm -f "$f" "$f.c0" "$f.c1"
