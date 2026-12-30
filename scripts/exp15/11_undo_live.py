import sys, glob, json; sys.path.insert(0, "scripts/exp15"); from lib_fm import undo
from tayf.core import sigmf_io as io; import numpy as np
for p in sorted(glob.glob("data/ml/exp15/live_fm/insp_214_i*.sigmf-meta"), key=lambda q: int(q.split("_i")[-1].split("_")[0].split(".")[0])):
    if "_raw" in p: continue
    k = p.split("_")[-1].split(".")[0]; J = json.load(open(f"data/ml/exp15/live_fm/{k}.json")); a = np.fromfile(p.replace("-meta", "-data"), "<c8"); fs = J["fs_channel_hz"]; off = J["f_center_hz"] - J["requested_hz"]
    print(k, round(J["f_center_hz"] / 1e6, 2), "pilot" if "WBFM" in J["modulation"].get("verified", []) else "NO PILOT", *[f"cut {c/1e3:.0f}k: " + " ".join(f"{q} {v:.2f}" if v < 50 else f"{q} {v:.0f}" for q, v in undo(a, fs, off, c).items()) for c in (5e3, 8e3, 15e3)], sep=" | ")
