"""Notebook 15, section 7: 'undo the FM' on everything we have. Every signal is tried as if it were in the FM band."""
import sys, importlib; sys.path.insert(0, "scripts/exp15"); import lib_fm as lib; from lib_fm import undo; import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
b = importlib.import_module("1_blind"); g4 = importlib.import_module("4_checks_old")
def row(s, l, obw, x, fs, off=0.):
    o = dict(set=s, label=l, obw=obw, fs=fs)
    for c in (8e3, 15e3): q = undo(x, fs, off, c); o |= {f"{k}{c/1e3:.0f}": v for k, v in (q or {}).items()}
    return o
def sim(a): g, i0 = a; m = pd.read_csv(f"data/ml/exp12/outside/{g}_meta.csv"); X = np.load(f"data/ml/exp12/outside/{g}_x.npy", mmap_mode="r"); return [row(g, m.label[i], m.obw99_hz[i], np.asarray(X[i]), m.sample_rate_hz[i]) for i in range(i0, len(m), 12)]
def old(q): return [row("old98", q["label"], q["obw"], np.load(f"data/ml/feature_eval/real/{q['sid']}.npy").astype(np.complex64), q["fs"])]
def cached(x):                                                                    # one FFT of a recording for all its channels
    from scipy import fft as F; N = F.prev_fast_len(len(x)); X = F.fft(x[:N].astype(np.complex64), workers=2)
    def piece(_, fs, centre, half, rate, max_s): m = F.next_fast_len(int(round(rate * N / fs))); k0, h = int(round(centre * N / fs)), min(int(half * N / fs), m // 2 - 1); Y = np.zeros(m, np.complex64); i = np.arange(-h, h + 1); Y[i % m] = X[(k0 + i) % N]; return F.ifft(Y) * (m / N), m / N * fs
    return piece
def new(J): x, fs, fc = b.load(J[0]["key"], J[0]["t0"], 1.0); lib._piece = cached(x); return [row("new day", j["true"], j["bw"], None, fs, j["f"] - fc) | dict(f=j["f"] / 1e6) for j in J]
def empty(tag):
    x, fs, fc = g4.load(tag, 1.0); lib._piece = cached(x); return [row("whole band", tag, 2e5, None, fs, o) | dict(f=(fc + o) / 1e6) for o in np.arange(-.4, .41, .025) * fs if abs(o) > 2.5e5]
if __name__ == "__main__":
    N = [dict(true=j[0], key=j[1], t0=j[2], f=j[4], bw=j[5]) for j in b.jobs()]
    G = {}; [G.setdefault((j["key"], j["t0"]), []).append(j) for j in N]; what = sys.argv[1]
    with ProcessPoolExecutor(int(sys.argv[2])) as ex:
        F = [ex.map(sim, [(g, i) for g in ("gr", "ts") for i in range(12)]), ex.map(old, pd.read_csv("data/ml/feature_eval/real_signals.csv").to_dict("records"))] if what == "sim" else [ex.map(new, G.values()), ex.map(empty, ["28_21-57-56", "28_21-58-20", "28_22-01-55", "28_22-11-22", "26_11-46-15"])]
        D = pd.DataFrame([r for f in F for q in f for r in q])
    D.to_csv(f"data/ml/exp15/undo_{what}.csv", index=False); pd.set_option("display.width", 250); D["rise15"] = D.after15 - D.before15
    print(D.groupby(["set", "label"]).agg(n=("obw", "size"), obw_med=("obw", "median"), before=("before15", "median"), a8_med=("after8", "median"), a8_max=("after8", "max"), a15_min=("after15", "min"), a15_med=("after15", "median"), a15_max=("after15", "max"), rise_max=("rise15", "max"), swing_med=("swing15", "median")).round(2).to_string())
