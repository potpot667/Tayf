"""Notebook 15: what the APP answers on the new day (production model, its own path), without and with the new checks. 1 s of signal, as the Inspect button takes."""
import importlib, sys, time, numpy as np, pandas as pd, tayf; sys.path.insert(0, "scripts/exp15")
from concurrent.futures import ProcessPoolExecutor
from tayf.dsp.inspect import inspect
from tayf.ml import classify
b = importlib.import_module("1_blind")


def one(j):
    true, key, t0, f, bw = j; x, fs, fc = b.load(key, t0, 1.0); q = inspect(x, fs, f - fc, bw, f_tuned_hz=fc); o = dict(true=true, rec=key, t0=t0, f=f, bw=bw, found=q.signal_found, obw=q.obw_hz)
    r = classify.classify_capture(x, fs, fc, q.f_center_hz, q.obw_hz, signal_found=True, noise_like=bool(q.noise_like), raw_lo=True, width_hz=bw) if q.signal_found else dict(decision="-", status="no signal", estimate=dict(decision="-", status="no signal"))
    for n, v in (("before", r["estimate"]), ("after", r)): o |= {n: v["decision"] if v["status"] != "refused" else "refused", n + "_status": v["status"]}      # the older checks never pass on these signals
    return o


if __name__ == "__main__":
    J = [(j[0], j[1], j[2], j[4], j[5]) for j in b.jobs() if j[0] in ("WBFM", "GMSK", "OOK", "Noise")]
    for k, T, n in (("22-32-32", (2, 3, 4, 8.5), "NBFM tone"), ("22-33-15", range(9), "NBFM speech"), ("22-33-30", range(8), "NBFM speech"), ("22-34-26", (1.6, 4.5, 5.5, 6.5, 10.8), "NBFM short"), ("22-31-00", range(8), "silent carrier")): J += [(n, k, float(t), 145.525e6, w) for t in T for w in (25e3, 200e3)]
    J = [j for i, j in enumerate(J) if i % int(sys.argv[2]) == int(sys.argv[1])] if len(sys.argv) > 2 else J
    with ProcessPoolExecutor(8) as ex: D = pd.DataFrame(ex.map(one, J))
    D.to_csv("data/ml/exp15/app_path.csv", index=False); print(D.groupby(["true", "bw", "before"]).size().to_string(), D.groupby(["true", "bw", "after"]).size().to_string(), sep="\n\n")
