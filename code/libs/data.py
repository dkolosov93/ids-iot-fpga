"""CICIoT2023 labels: the 34 raw classes, their 8 groups, and the binary split."""
import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

GROUPS_8 = {
    "DDoS": ["DDoS-RSTFINFlood", "DDoS-PSHACK_Flood", "DDoS-SYN_Flood", "DDoS-UDP_Flood",
             "DDoS-TCP_Flood", "DDoS-ICMP_Flood", "DDoS-SynonymousIP_Flood", "DDoS-ACK_Fragmentation",
             "DDoS-UDP_Fragmentation", "DDoS-ICMP_Fragmentation", "DDoS-SlowLoris", "DDoS-HTTP_Flood"],
    "DoS": ["DoS-UDP_Flood", "DoS-SYN_Flood", "DoS-TCP_Flood", "DoS-HTTP_Flood"],
    "Mirai": ["Mirai-greeth_flood", "Mirai-greip_flood", "Mirai-udpplain"],
    "Recon": ["Recon-PingSweep", "Recon-OSScan", "Recon-PortScan", "VulnerabilityScan", "Recon-HostDiscovery"],
    "Spoofing": ["DNS_Spoofing", "MITM-ArpSpoofing"],
    "Web": ["BrowserHijacking", "Backdoor_Malware", "XSS", "Uploading_Attack", "SqlInjection", "CommandInjection"],
    "BruteForce": ["DictionaryBruteForce"],
    "Benign": ["BenignTraffic"],
}
LABEL_TO_8 = {lab: g for g, labs in GROUPS_8.items() for lab in labs}
assert len(LABEL_TO_8) == 34
# window-size artefact (plan/2026-11-06-review-fixes.md): Number = packets per extractor window (10 benign / non-flood,
# 100 floods), Tot sum = AVG x Number, Tot size == AVG. Dropped by default; drop_window=false keeps all 39 (supplementary)
WINDOW_COLS = ["Number", "Tot sum", "Tot size"]


def load_task(path: str, task: int, drop_window: bool = True) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Return X, integer y, class names and feature names for the 2-, 8- or 34-class task."""
    df = pd.read_parquet(path)
    if drop_window:
        df = df.drop(columns=WINDOW_COLS)  # KeyError if a column is missing: never silently keep the artefact
    unknown = set(df["label"]) - set(LABEL_TO_8)
    if unknown:
        raise ValueError(f"labels not in the CICIoT2023 34-class list: {sorted(unknown)}")
    lab = df.pop("label")
    if task == 2:
        y, classes = (lab != "BenignTraffic").to_numpy(np.int64), ["Benign", "Attack"]
    elif task in (8, 34):
        names, y = np.unique(lab.map(LABEL_TO_8) if task == 8 else lab, return_inverse=True)
        classes = list(names)
    else:
        raise ValueError(f"task must be 2, 8 or 34, got {task}")
    log.info("task %d: %d rows, %d features, %d classes", task, len(df), df.shape[1], len(classes))
    return df.to_numpy(np.float32), y, classes, list(df.columns)
