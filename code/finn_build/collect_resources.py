"""Post-synthesis resources of the FINN builds -> CSV (runs on the build PC, plain python3).

    python3 collect_resources.py <build dir with builds/> > ../../results/board/pl_resources/finn.csv

One row per build in builds/ (build_all.sh, 250 MHz): FINN's post-synthesis report of the whole accelerator.
"""
import json
import sys
from pathlib import Path


def main(root: str) -> None:
    print("build,lut,ff,bram36,uram,dsp")
    for b in sorted(p for p in (Path(root).expanduser() / "builds").iterdir() if p.is_dir()):
        rep = b / "report" / "post_synth_resources.json"
        if not rep.exists():
            continue
        top = json.loads(rep.read_text())["(top)"]
        bram = top["BRAM_36K"] + top.get("BRAM_18K", 0) / 2
        print(f"{b.name},{top['LUT']},{top['FF']},{float(bram)},{top['URAM']},{top['DSP']}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
