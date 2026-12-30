"""The user's live inspections of 29 December again, from the kept raw samples, with the app's own path."""
import glob, json, time, numpy as np, tayf
from tayf.dsp.inspect import inspect
from tayf.ml import classify
for p in sorted(glob.glob("data/ml/exp15/live_fm/*_raw.sigmf-meta"), key=lambda q: int(q.split("_i")[-1].split("_")[0])):
    k = "i" + p.split("_i")[-1].split("_")[0]; J = json.load(open(f"data/ml/exp15/live_fm/{k}.json")); M = json.load(open(p)); fs = M["global"]["core:sample_rate"]; fc = M["captures"][0]["core:frequency"]
    x = np.fromfile(p.replace("-meta", "-data"), np.int8).astype(np.float32).view(np.complex64) / 128; x = x - x.mean(); q = inspect(x, fs, J["requested_hz"] - fc, J["requested_bw_hz"], f_tuned_hz=fc)
    if not q.signal_found: print(k, "no signal"); continue
    t = time.perf_counter(); r = classify.classify_capture(x, fs, fc, q.f_center_hz, q.obw_hz, signal_found=True, noise_like=bool(q.noise_like), raw_lo=True, width_hz=J["requested_bw_hz"])
    v = [c["value"] for c in r["checks"] if "undone" in c["check"]][0]; print(k, round(q.f_center_hz / 1e6, 2), "obw", round(q.obw_hz), "|", J["modulation"]["decision"], J["modulation"]["status"], "->", r["decision"], r["status"], r["families"], v, f"{time.perf_counter() - t:.1f}s")
