"""Time the official CICIoT2023 feature extractor (pcap2csv, Feature_extraction.pcap_evaluation) on one pcap slice, one process.

    N_ROWS=10 python fx_bench.py PCAP2CSV_DIR SLICE.pcap OUT_PREFIX   -> one JSON line: packets, rows (windows), seconds,
                                                                         ms per window
N_ROWS (window length in packets) needs pcap2csv_window.patch applied to pcap2csv. Driver: fx_board.sh.
"""
import json, os, sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, sys.argv[1])
from Feature_extraction import Feature_extraction
import pandas as pd
import dpkt
pcap, out = sys.argv[2], sys.argv[3]
with open(pcap, "rb") as f:
    n_pkt = sum(1 for _ in dpkt.pcap.Reader(f))
t = time.perf_counter()
Feature_extraction().pcap_evaluation(pcap, out)
s = time.perf_counter() - t
d = pd.read_csv(out + ".csv")
w = d["Number"].round().value_counts().to_dict() if "Number" in d else {}
print(json.dumps({"pcap": os.path.basename(pcap), "bytes": os.path.getsize(pcap), "packets": n_pkt, "rows": len(d),
                  "window_counts": {str(int(k)): int(v) for k, v in w.items()}, "seconds": s,
                  "ms_per_row": 1000 * s / max(len(d), 1), "us_per_packet": 1e6 * s / max(n_pkt, 1)}))
