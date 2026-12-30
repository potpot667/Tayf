"""Experiment 12.6, isolated: a physical check for chirps (LoRa), like the cyclic-prefix and Barker checks. Test code: production never imports it.

A chirp's frequency climbs at a constant rate k (Hz per second). Multiply the signal by a copy of itself delayed by t: x(n + t) * conj(x(n)). For a chirp
this product is a steady tone at k * t, whatever the data and the frequency offset. Doubling the delay doubles the tone's frequency. Nothing else we receive
does that: a carrier, FSK or AM gives a tone at 0, symbols give lines at the symbol rate that do not move with the delay, and a radio programme gives no steady tone.

    python -m tayf.ml.chirp_eval"""
from __future__ import annotations

import numpy as np
import pandas as pd

DELAYS = np.array([1.5, 2., 3., 4., 6.])                                    # in units of 1 / bandwidth
SEGMENTS = 2 ** np.arange(8, 15)                                            # samples per spectrum: short chirps need short ones, slow chirps long ones
SHARE, AGREE, MIN_DELAYS, BLOCK = .30, .08, 4, 2 ** 17                      # power share of the tone; frequency = k t within 8 %; in at least 4 of the 5 delays


def check(y: np.ndarray, fs: float, obw: float) -> dict:
    """{'found', 'rate_hz_per_s', 'share'} for a channel y (centred, any oversampling) with a signal about obw wide."""
    y = np.asarray(y[:BLOCK], np.complex64); n = len(y); Y = np.fft.fft(y); Y[np.abs(np.fft.fftfreq(n, 1 / fs)) > .65 * obw] = 0; y = np.fft.ifft(Y)
    env = np.abs(y) ** 2; w = 64; e = np.convolve(env, np.ones(w) / w, "same"); y = np.where(e > .25 * np.percentile(e, 95), y / np.sqrt(env + 1e-30), 0)      # only while on; amplitude carries nothing
    best = dict(found=False, rate_hz_per_s=0., share=0., delays=0)
    for m in SEGMENTS[SEGMENTS <= n // 4]:
        win, f = np.hanning(m), np.fft.fftfreq(m, 1 / fs); df = fs / m; S, R = [], []
        for q in DELAYS:
            t = max(1, int(round(q * fs / obw))); p = y[t:] * np.conj(y[:-t]); k = len(p) // (m // 2) - 1
            P = np.mean([np.abs(np.fft.fft(win * p[i * m // 2:i * m // 2 + m])) ** 2 for i in range(k)], 0); tot = P.sum() + 1e-30
            P[np.abs(f) < 2.5 * df] = 0                                      # a tone at 0 is not a chirp
            j = int(np.argmax(P)); z = np.arange(j - 2, j + 3) % m; S.append(P[z].sum() / tot); R.append(float((P[z] * (f[j] + np.arange(-2, 3) * df)).sum() / P[z].sum()) / (t / fs))
        S, R = np.array(S), np.array(R); r0 = float(np.median(R)); tol = np.maximum(AGREE * abs(r0), 1. * df / (DELAYS / obw)) if len(R) else 0
        ok = (np.abs(R - r0) <= np.minimum(tol, .25 * abs(r0))) & (S >= SHARE); score = float(np.median(S))
        if ok.sum() >= MIN_DELAYS and score > best["share"] or (not best["found"] and score > best["share"]):
            best = dict(found=bool(ok.sum() >= MIN_DELAYS), rate_hz_per_s=r0, share=score, delays=int(ok.sum()))
    return best


def _job(j):
    from . import feature_eval as fe
    kind, a = j
    if kind == "real":
        sid, label, fs, obw = a; y = fe.channel(sid); r = check(y, fs, obw); return dict(set="our recordings", id=sid, true=label, snr=np.nan, **r)
    if kind == "outside":
        from . import classify                                              # as compare_v2 does: the width is the Inspector's, never the generator's
        from ..dsp.inspect import inspect
        path, i, label, fs, obw, snr, src = a; x = np.array(np.load(path, mmap_mode="r")[i]).astype(np.complex64); r = np.random.default_rng([12, i]); w = min(obw * 1.4, .8 * fs); q = inspect(x, fs, float(r.uniform(-.1, .1) * obw), w)
        if not q.signal_found or q.obw_hz <= 0: return None
        b = min(q.obw_hz, w); y, fs = classify.channel(x, fs, q.f_center_hz, min(4., fs / b) * b); return dict(set=src, id=f"{src}-{i}", true=label, snr=snr, **check(y, fs, b))
    if kind == "capture":                                                   # the app's own path from the raw capture
        from . import classify, dataset_v2 as d
        from ..dsp.inspect import inspect
        v, l, i = a; c = d.capture(v, l, i); x = (c["raw"][:, 0].astype(np.float32) + 1j * c["raw"][:, 1]) / 128; x = x - x.mean(); q = inspect(x, c["fs"], c["asked_hz"], c["width"])
        if not q.signal_found or q.obw_hz <= 0: return None
        y, fs = classify.channel(x, c["fs"], q.f_center_hz, 4 * min(q.obw_hz, c["width"])); return dict(set=v, id=f"{l}-{i}", true=l, snr=c["receiver"]["snr_db"], **check(y, fs, min(q.obw_hz, c["width"])))
    i, snr, sf, noise_only = a; rng = np.random.default_rng([66, i]); b = 125e3; fs = 5e5; ns = int(2 ** sf / b * fs); n = 2 ** 17     # our own LoRa-type chirps at a set strength
    s = np.repeat(rng.integers(0, 2 ** sf, n // ns + 1) / 2 ** sf, ns)[:n]; u = (s + (np.arange(n) % ns) / ns) % 1
    x = np.exp(2j * np.pi * np.cumsum((u - .5) * b) / fs + 2j * np.pi * rng.uniform(-3e3, 3e3) * np.arange(n) / fs) * (0 if noise_only else 1) + np.sqrt(10 ** (-snr / 10) * fs / b / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return dict(set="sweep", id=str(i), true="noise" if noise_only else f"SF{sf}", snr=snr, **check(x, fs, b))


def main():
    from . import bandwidth_eval as bw, feature_eval as fe
    out = bw.EXP / "chirp"; out.mkdir(parents=True, exist_ok=True); J = [("real", (s.sid, s.label, s.fs, s.obw)) for s in fe.real_signals().itertuples()]
    for g, name in (("gr", "GNU Radio"), ("ts", "TorchSig")):
        m = pd.read_csv(bw.EXP / "outside" / f"{g}_meta.csv"); J += [("outside", (str(bw.EXP / "outside" / f"{g}_x.npy"), i, q.label, q.sample_rate_hz, q.obw99_hz, q.snr_db, name)) for i, q in enumerate(m.itertuples())]
    J += [("sweep", (i, snr, sf, False)) for sf in (7, 9, 11, 12) for snr in (-6, -3, 0, 3, 6, 10, 20) for i in range(15)] + [("sweep", (900 + i, 0, 9, True)) for i in range(300)]
    J += [("capture", (v, l, i)) for v in ("V2b", "V2c") for l in ("AM", "WBFM", "NBFM", "OOK", "2FSK", "GFSK", "GMSK", "BPSK", "QPSK", "16QAM", "OFDM") for i in range(0, 2000, 50)]
    d = pd.DataFrame([r for r in fe.pmap(_job, J, 10, 4) if r]); d.to_csv(out / "answers.csv", index=False)
    print(d[d.set != "sweep"].groupby(["set", "true"]).found.agg(["sum", "size"]).unstack(0).to_string()); print(d[d.set == "sweep"].groupby(["true", "snr"]).found.mean().unstack().round(2).to_string())


if __name__ == "__main__":
    main()
