#!/usr/bin/env bash
# Every 4-bit model in models/ -> one FINN build at a single clock for all models, 250 MHz (PL clock 1500 MHz PLL / 6,
# mk_overlay.sh writes the exact divider rate). A model that misses 250 MHz is reported (NO CLOCK MET), never packaged at another clock. WNS gate: a build is packaged only when its post-route WNS covers
# the clock it will really get, WNS >= 1000/MHZ - 1000*N/1500 ns (0 at 250); anything below is refused, never packaged.
# Overlay finn4_<t>_<fs>_<model>_<mhz>, with overlays/<ov>/wns.txt; overlays/wns.tsv lists every attempt
# (model, overlay, mhz, wns, ok|miss) and overlays/cells.tsv the model -> deployed overlay map (write each board
# cell's models/board/task*/<fs>__<model>_finn250/overlay from it; both deduplicated on resume).
# Resumable; two builds at a time while >= 40 GB RAM is free.
#   cd code/finn_build && ./build_all.sh > build_all.log 2>&1      (FINN checkout in finn/, see README.md)
cd "$(dirname "$0")"; F=$PWD
source env.sh; export NUM_DEFAULT_WORKERS=4
wns() { awk '/WNS\(ns\)/{getline; getline; print $1; exit}' "$1/report/post_route_timing.rpt" 2>/dev/null; }
need() { local n=$(( (1500 + $1 / 2) / $1 )); awk -v m="$1" -v n="$n" 'BEGIN{d = 1000 / m - 1000 * n / 1500; printf "%.4f", d > 0 ? d : 0}'; }
ok() { [ -n "$1" ] && awk -v w="$1" -v r="$2" 'BEGIN{exit !(w >= r)}'; }
name() {  # task8_relieff_mlp_finn 250 -> finn4_8_relieff_mlp_250
  n=$1; t=${n%%_*}; t=${t#task}; rest=${n#task${t}_}; fs=${rest%%_*}
  m=cnn; case $rest in *_mlp_finn) m=mlp ;; *_dnn_finn) m=dnn ;; esac
  echo finn4_${t}_${fs}_${m}_$2
}
one() {  # one model at MHZ (default 250)
  local n=$1 mhz b w ov r fold
  for mhz in ${MHZ:-250}; do
    b=${n}_${mhz}mhz; ov=$(name $n $mhz); r=$(need $mhz)
    [ -f "overlays/$ov/$ov.dtbo" ] && { echo "have $ov"; flock overlays/.lock sh -c "echo '$n	$ov' >> overlays/cells.tsv"; return 0; }
    fold=""  # own folding at this clock
    if [ ! -f "builds/$b/bitfile/finn-accel.bit" ]; then
      exec 7>builds/.start.lock; flock 7
      (cd finn && ./run-docker.sh python $F/build_ids.py models/$n $mhz $fold) > "builds/$b.log" 2>&1 7>&- & p=$!
      until grep -q 'deps/finn-experimental' "builds/$b.log" || ! kill -0 $p 2>/dev/null; do sleep 5; done
      flock -u 7; exec 7>&-
      if ! wait $p; then
        echo "BUILD FAILED $b"
        return 1
      fi
    fi
    w=$(wns builds/$b)
    if ok "$w" "$r"; then
      flock overlays/.lock sh -c "printf '%s\t%s\t%s\t%s\tok\n' $n $ov $mhz '${w:-none}' >> overlays/wns.tsv"
      if flock overlays/.lock ./mk_overlay.sh "$b" "$ov" $mhz > "builds/$b.overlay.log" 2>&1; then
        echo "$w" > "overlays/$ov/wns.txt"
        flock overlays/.lock sh -c "echo '$n	$ov' >> overlays/cells.tsv"
        echo "ok $ov WNS $w (needs >= $r)"
      else echo "OVERLAY FAILED $b"; fi
      return 0
    fi
    flock overlays/.lock sh -c "printf '%s\t%s\t%s\t%s\tmiss\n' $n $ov $mhz '${w:-none}' >> overlays/wns.tsv"
    echo "miss $b WNS ${w:-none} (needs >= $r): not packaged"
  done
  echo "NO CLOCK MET $n"
}
mkdir -p builds overlays
# a resumed run re-appends the lines of finished models: keep each line once
dedupe() { for f in overlays/cells.tsv overlays/wns.tsv; do [ -f $f ] && awk '!seen[$0]++' $f > $f.tmp && mv $f.tmp $f; done; }
dedupe
todo=()
for d in models/task*/; do d=${d%/}; todo+=("$(basename $d)"); done
echo "$(date +%T) ${#todo[@]} models"
i=0
while [ $i -lt ${#todo[@]} ]; do
  k=1; [ "$(free -g | awk '/^Mem:/{print $7}')" -ge 40 ] && k=2
  for ((j = 0; j < k && i < ${#todo[@]}; j++, i++)); do one "${todo[$i]}" & done
  wait
  sleep 20
done
dedupe
echo BUILD_ALL_DONE
