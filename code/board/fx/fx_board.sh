#!/usr/bin/env bash
# Feature-extraction cost on the board's A53 (Section 5.3): the official CICIoT2023 extractor (pcap2csv), one process,
# on the first 60,000 packets of BenignTraffic.pcap and DDoS-ICMP_Flood.pcap, with 10- and 100-packet windows.
#   PCAP2CSV=path/to/pcap2csv PCAP_DIR=path/to/pcaps code/board/fx/fx_board.sh     (from the repository root)
# PCAP2CSV: the pcap2csv folder distributed with CICIoT2023, patched with code/board/fx/pcap2csv_window.patch
# (cd <its parent> && patch -p1 < .../pcap2csv_window.patch). Needs tcpdump on this PC, dpkt and scapy on the board
# (env/requirements-board.txt). -> results/board/fx/<slice>_w<window>.json
set -euo pipefail
KV260_HOST=${KV260_HOST:-root@kv260}       # ssh target of the board
KV260_DIR=${KV260_DIR:-/home/root/ids}     # project directory on the board (holds venv/)
: "${PCAP2CSV:?set PCAP2CSV to the patched pcap2csv folder}" "${PCAP_DIR:?set PCAP_DIR to the folder with the CICIoT2023 pcaps}"
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
tcpdump -r "$PCAP_DIR/BenignTraffic.pcap" -w "$W/benign_slice.pcap" -c 60000
tcpdump -r "$PCAP_DIR/DDoS-ICMP_Flood.pcap" -w "$W/icmp_slice.pcap" -c 60000
cp -r "$PCAP2CSV" "$W/pcap2csv"; cp code/board/fx/fx_bench.py "$W/"
R=$KV260_DIR/fx
ssh "$KV260_HOST" "rm -rf $R && mkdir -p $R"
tar cf - -C "$W" pcap2csv fx_bench.py benign_slice.pcap icmp_slice.pcap | ssh "$KV260_HOST" "tar xf - -C $R"
OUT=results/board/fx; mkdir -p "$OUT"
for run in "benign_slice 10" "icmp_slice 100" "benign_slice 100" "icmp_slice 10"; do set -- $run
  ssh "$KV260_HOST" "cd $R && N_ROWS=$2 $KV260_DIR/venv/bin/python3 -I fx_bench.py $R/pcap2csv $1.pcap out_$1_$2 2>/dev/null | tail -1" \
    | tee "$OUT/$1_w$2.json"
done
ssh "$KV260_HOST" "rm -rf $R"
