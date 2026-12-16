# board side: prints % CPU busy over 2 s, or 100 if any benchmark runner is alive
pgrep -f '[n]pu_eval|[r]un_dpu|[r]un_npu|[r]un_finn|[r]un_pltree|board/[p]s_c|[b]ench_ps|[p]ython3' >/dev/null && { echo 100; exit; }
a=$(head -1 /proc/stat); sleep 2; b=$(head -1 /proc/stat)
echo $a $b | awk '{t=0; for(k=2;k<=11;k++) t+=$(k+11)-$k; i=$16+$17-$5-$6; print int(100*(t-i)/t+0.5)}'
