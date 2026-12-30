"""Notebook 15: the fingerprint checks on the 98 older real signals, on every GSM channel of the two 900 MHz recordings, and on empty 50 Ohm recordings."""
import glob, json, numpy as np, pandas as pd, tayf
from concurrent.futures import ProcessPoolExecutor
from tayf.dsp import fingerprints as fp


def load(tag, dur=2.0):
    p = [f for f in glob.glob("data/sessions/*/recordings/*.sigmf-data") if tag in f][0]; m = json.load(open(p.replace("-data", "-meta"), encoding="utf8")); fs = m["global"]["core:sample_rate"]
    x = np.fromfile(p, np.int8, 2 * int(dur * fs), offset=2 * int(fs)).astype(np.float32).view(np.complex64) / 128; return x - x.mean(), fs, m["captures"][0]["core:frequency"]


def old(q):
    x = np.load(f"data/ml/feature_eval/real/{q['sid']}.npy").astype(np.complex64); v, g, p = fp.voice_on_carrier(x, q["fs"], 0., q["obw"]), fp.gsm_rate(x, q["fs"], 935.2e6, 935.2e6, max(q["obw"], 80e3)) if q["fs"] > 2.2e5 else None, fp.fm_pilot(x, q["fs"], 0., q["obw"])
    return dict(sid=q["sid"], label=q["label"], voice=v["result"], mod=(v["value"] or {}).get("modulation"), keyed=(v["value"] or {}).get("keyed"), strength=(v["value"] or {}).get("strength"), gsm=g and (g["value"] or {}).get("ratio"), pilot=p["result"], pilot_db=(p["value"] or {}).get("pilot_db"))


def grid(tag):
    x, fs, fc = load(tag); gsm = 9e8 < fc < 9.6e8; out = []; from scipy import fft as F; N = F.prev_fast_len(len(x)); X = F.fft(x[:N], workers=3); del x
    def piece(_, fs, centre, half, rate, max_s):                                  # fp._piece with the one FFT of the recording reused
        m = F.next_fast_len(int(round(rate * N / fs))); k0, h = int(round(centre * N / fs)), int(half * N / fs); Y = np.zeros(m, np.complex64); i = np.arange(-h, h + 1); Y[i % m] = X[(k0 + i) % N]; return F.ifft(Y) * (m / N), m / N * fs
    fp._piece = piece
    for c in np.arange(np.ceil((fc - .45 * fs) / 2e5), (fc + .45 * fs) / 2e5) * 2e5:
        if abs(c - fc) < 2e5: continue
        out.append(dict(rec=tag, f=c / 1e6, **fp.gsm_rate(None, fs, fc if gsm else 935.2e6 - (c - fc), c if gsm else 935.2e6, 200e3)["value"] or {}))
    return [o for o in out if "ratio" in o]


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    with ProcessPoolExecutor(4) as ex: O = pd.DataFrame(ex.map(old, pd.read_csv("data/ml/feature_eval/real_signals.csv").to_dict("records"))); G = pd.DataFrame(sum(ex.map(grid, ["26_11-46-15", "28_22-01-55", "28_21-57-56", "28_21-58-20", "26_11-32-30", "26_11-33-27", "28_22-11-22"]), []))
    O.to_csv("data/ml/exp15/checks_old98.csv", index=False); G.to_csv("data/ml/exp15/checks_gsm_grid.csv", index=False)
    print(O.groupby(["label", "voice"]).size().to_string(), O["mod"].value_counts(dropna=False).to_string(), O[O.label == "OOK"][["keyed", "strength"]].describe().to_string(), O.groupby("label").gsm.max().to_string(), O.groupby(["label", "pilot"]).size().to_string(), sep="\n\n")
    print(G.groupby("rec").ratio.agg(["count", "median", "max", lambda v: (v >= 20).sum()]).to_string()); print(G[(G.ratio >= 20)].to_string())
