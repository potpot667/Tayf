"""Notebook 15: is a faster Inspector still the same Inspector? `ref` stores results and times, `check` compares with them. One signal at a time (times are real)."""
import sys, json, time, glob, pickle, numpy as np, tayf
from pathlib import Path
from tayf.dsp.inspect import inspect
from tayf.ml import classify
OUT = Path("data/ml/exp15"); F = {Path(f).name[:19]: f for f in glob.glob("data/sessions/*/recordings/*.sigmf-data")}; D = "2026-12-28_"
CASES = [("FM 91.3", D + "21-52-27", 2., 1., 91.3e6, 200e3), ("FM 91.3, 20 kHz", D + "21-52-27", 2., .5, 91.3e6, 20e3), ("FM weak 101.7", D + "21-53-04", 2., 1., 101.7e6, 200e3), ("GSM 935.4", D + "22-01-55", 1., 1., 935.4e6, 200e3), ("GSM 931.8 bursts", D + "22-01-55", 1., 1., 931.8e6, 200e3),
         ("3G as the user did", D + "22-01-55", 1., 1., 927.4e6, 4.7e6), ("LTE", D + "22-11-22", 1., .5, 813.5e6, 13.5e6), ("Wi-Fi ch 6", "2026-11-18_01-13-49", 1., .5, 2437e6, 17e6), ("Wi-Fi router", "2026-11-11_00-51-46", 0., .5, 2442.6e6, 16.6e6), ("DSSS", "2026-11-18_01-53-40", 1., .5, 2412e6 + 2e6, 17e6),
         ("BLE ESP32", D + "22-15-30", 1., 1., 2402e6, 1.5e6), ("BLE laptop", D + "22-14-19", 2., 1., 2402e6, 1.5e6), ("fob", D + "22-20-02", .2, 2., 314.3516e6, 100e3), ("walkie speech", D + "22-33-30", 3., 4., 145.525e6, 25e3), ("walkie short", D + "22-34-26", 1., 6., 145.525e6, 25e3), ("noise 1 MHz", D + "21-58-20", 1., 1., 436.6e6, 1e6)]


def run(c):
    n, k, t0, dur, f, w = c; m = json.load(open(F[k].replace("-data", "-meta"), encoding="utf8")); fs, fc = m["global"]["core:sample_rate"], m["captures"][0]["core:frequency"]
    x = np.fromfile(F[k], np.int8, 2 * int(dur * fs), offset=2 * int(t0 * fs)).astype(np.float32).view(np.complex64) / 128; x -= x.mean(); t = time.perf_counter(); q = inspect(x, fs, f - fc, min(w, .9 * fs), f_tuned_hz=fc); a = time.perf_counter() - t; t = time.perf_counter()
    if q.signal_found: r = classify.classify_capture(x, fs, fc, q.f_center_hz, q.obw_hz, signal_found=True, noise_like=bool(q.noise_like), raw_lo=True, width_hz=w)
    else: r = dict(decision=None, status="no signal", ms={})
    d = q.to_dict(); return dict(name=n, inspect_s=a, classify_s=time.perf_counter() - t, answer=r["decision"], status=r["status"], ms=r.get("ms"), d={k: v for k, v in d.items() if k not in ("views", "series", "channel")})


def flat(a, p=""):
    if isinstance(a, dict): return {k: v for i, b in a.items() for k, v in flat(b, f"{p}.{i}").items()}
    if isinstance(a, (list, tuple)): return {k: v for i, b in enumerate(a) for k, v in flat(b, f"{p}[{i}]").items()}
    return {p: a}


if __name__ == "__main__":
    mode = sys.argv[1]; only = sys.argv[2:]; R = []; ref = {r["name"]: r for r in pickle.load(open(OUT / "speed_ref.pkl", "rb"))} if mode == "check" else {}; tot = [0, 0]
    for c in CASES:
        if only and c[0] not in only: continue
        r = run(c); R.append(r); o = ref.get(c[0]); s = f"{c[0]:22s} {c[3]:.1f} s of signal: inspect {r['inspect_s']:5.1f} s, classify {r['classify_s']:4.1f} s, {r['status']} {r['answer']}"
        if o:
            a, b = flat(o["d"]), flat(r["d"]); bad = [f"{k}: {a.get(k)} -> {b.get(k)}" for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k) and not (isinstance(a.get(k), (int, float)) and isinstance(b.get(k), (int, float)) and not isinstance(a[k], bool) and abs(a[k] - b[k]) <= 1e-3 * abs(a[k]) + 1e-6)]
            s += f"  | before {o['inspect_s']:.1f} + {o['classify_s']:.1f}" + ("  SAME" if not bad and r["answer"] == o["answer"] else f"  DIFFERENT {o['answer']} {bad[:6]}")
        print(s, flush=True)
    print("total", round(sum(r["inspect_s"] for r in R), 1), "+", round(sum(r["classify_s"] for r in R), 1), "s"); pickle.dump(R, open(OUT / ("speed_ref.pkl" if mode == "ref" else "speed_new.pkl"), "wb")) if not only else None
