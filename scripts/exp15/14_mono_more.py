"""The mono check of the app on other days: 100.5 MHz of 28 December second by second, the last Unknown of the older recordings, and the 50 Ohm recording of the FM band."""
import sys, importlib, time; sys.path.insert(0, "scripts/exp15"); import numpy as np, pandas as pd, tayf
from tayf.dsp import fingerprints as fp
b = importlib.import_module("1_blind"); n = [0, 0]
for t0 in (1, 3, 5):
    x, fs, fc = b.load("21-53-04", float(t0), 1.0); t = time.perf_counter(); c = fp.fm_undo(x, fs, 100.5e6 - fc, 100.5e6, 2e5); print("100.5 MHz at", t0, "s:", c["result"], c["value"], f"{time.perf_counter() - t:.2f} s")
R = pd.read_csv("data/ml/feature_eval/real_signals.csv"); O = pd.read_csv("data/ml/exp15/checks_old98.csv").set_index("sid"); N = {}
for q in R.itertuples():
    x = np.load(f"data/ml/feature_eval/real/{q.sid}.npy", mmap_mode="r"); x = np.asarray(x[:int(1.05 * q.fs)]).astype(np.complex64)
    c = fp.fm_undo(x, q.fs, 0., 98.5e6, q.obw); N.setdefault((q.label, O.pilot[q.sid] == "pass", c["result"]), []).append(q.sid)
    if q.sid == "R051": print("R051 (the older Unknown):", c)
print({k: len(v) for k, v in N.items()})
