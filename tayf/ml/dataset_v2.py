"""Datasets V2a, V2b, V2c (experiments 12.2 to 12.4). Test code: production never imports it.

    python -m tayf.ml.dataset_v2 V2a --pilot      # 10 of the 100 groups in data/ml/exp12/pilot_V2a
    python -m tayf.ml.dataset_v2 V2a              # all of it, in data/ml/exp12/V2a; continues where it stopped

Example i of a class is ONE transmission (waveforms_v2.make, same seed) in all three versions, in V0's group and split:
  V2a  a window of it is put through V0's own synth.make_example: V0's strength, offset, receiver settings and noise, replayed draw by draw
  V2b  it becomes a raw 8-bit HackRF capture (2-20 MS/s, tuned beside the signal, white noise, V0's strength and receiver settings). Then the app's own
       steps: DC removal, inspect(), cut at 4 x the measured width, burst_windows, features. One window is drawn from those the app would accept
  V2c  V2b's capture seen through a realistic radio environment (environment())
V2b and V2c also keep every window of the validation captures, so whole signals can be answered as in the app."""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import fft as sfft

from ..dsp.inspect import inspect
from ..paths import ML_DIR
from . import classify, synth, waveforms_v2 as wf
from . import signal_level as sl
from .bandwidth_eval import window_obw
from .dataset import META_COLUMNS, _seed
from .dataset_v1 import V0, V1, _resample
from .features import FEATURE_NAMES, extract
from .spec import SNIPPET_LEN, SYNTH_GROUP_SIZE, split_of

EXP = ML_DIR / "exp12"
CLASSES = ["Noise", "AM", "WBFM", "NBFM", "OOK", "2FSK", "GFSK", "GMSK", "BPSK", "QPSK", "16QAM", "OFDM"]
RATES = (2e6, 4e6, 8e6, 10e6, 20e6)
N_MAX, N_MAX_VAL = 2 ** 20, 2 ** 21                                          # raw samples per capture; validation captures are longer, so narrow signals also give the 3 windows a vote needs
LEVEL_DBFS = -20.                                                           # V2b: a well set gain; V2c draws it
COLUMNS = [*META_COLUMNS, *FEATURE_NAMES]
AS_READ = [*META_COLUMNS, *("airtime.1" if k == "airtime" else k for k in FEATURE_NAMES)]      # the name occurs twice; pandas numbers the second


def group_of(label, i): return f"syn-{label}-{i // SYNTH_GROUP_SIZE:03d}"


def v0_draws(label: str, i: int) -> tuple[dict, dict]:
    """V0's example i again: its strength and its group's receiver settings."""
    imp = synth.group_impairments(np.random.default_rng(_seed(0, group_of(label, i), 0)))
    _, m = synth.make_example(label, np.random.default_rng(_seed(0, label, i)), imp=imp)
    return m, imp


# ------------------------------------------------------------------ V2a: V0's way, new transmission
def window_a(label: str, i: int):
    imp = synth.group_impairments(np.random.default_rng(_seed(0, group_of(label, i), 0))); s = _seed(0, label, i); original = synth.GENERATORS[label]; r = np.random.default_rng([s, 2]); q = wf.make(label, wf.seed_of(label, i))

    def replacement(rng):
        old = original(rng); ratio = 4. if label == "Noise" else float(np.clip(old.fs / synth.obw99(old.x, old.fs), 3.5, 8))
        m = int(len(q["x"]) * ratio * q["obw"] / q["fs"]) // 2 * 2; m = max(m, SNIPPET_LEN + 2); y = _resample(q["x"], m); fs = q["fs"] * m / len(q["x"]); on = q["on"][np.minimum((np.arange(m) * len(q["x"]) / m).astype(int), len(q["x"]) - 1)]
        c = np.r_[0, np.cumsum(on)]
        for _ in range(60):                                                 # a window that holds some of the transmission
            a = int(r.integers(0, m - SNIPPET_LEN))
            if label == "Noise" or c[a + SNIPPET_LEN] - c[a] >= .1 * SNIPPET_LEN: break
        w, o = y[a:a + SNIPPET_LEN], on[a:a + SNIPPET_LEN]
        p = {k: v for k, v in q["params"].items() if v is not None}; p.update(transmission_obw_hz=float(q["obw"]), channel_ratio=ratio, window_start=a)
        if label == "Noise": p["obw_nominal_hz"] = fs / 4; return synth.Clean(w * 2, fs, o, p)      # make_example's floor has power 4 per sample
        p["bursty"] = bool(q["params"]["bursty"] and not o.all()); return synth.Clean(synth._unit(w, o), fs, o, p)

    synth.GENERATORS[label] = replacement
    try: y, m = synth.make_example(label, np.random.default_rng(s), imp=imp)
    finally: synth.GENERATORS[label] = original
    return y, m


# ------------------------------------------------------------------ V2b, V2c: the raw capture
def tuning(rng, obw: float) -> tuple[float, float]:
    """(rate, signal's distance from the tuned frequency): the smallest usual rate whose channel of 4 x the width misses the HackRF's own line and the edges."""
    for fs in RATES:
        lo, hi = 2.3 * obw + .03 * fs, .45 * fs - 2.1 * obw
        if hi > lo: break
        if fs == RATES[-1]: lo, hi = 2.08 * obw + .012 * fs, .45 * fs - 2.01 * obw      # the widest signals just fit
        if hi > lo: break
    else: raise ValueError(f"{obw / 1e6:.2f} MHz does not fit")
    return fs, float(rng.choice([-1, 1]) * rng.uniform(lo, hi))


def _turn(cycles):
    """exp(j 2 pi cycles) in single precision."""
    a = (2 * np.pi * (cycles % 1)).astype(np.float32); return np.cos(a) + 1j * np.sin(a)


def _g(rng, n):
    return rng.standard_normal(2 * n, np.float32).view(np.complex64)


def place(x, fs0, n, fs, f0, on=None):
    """The transmission resampled to n samples at fs around f0 (through its spectrum); its on-mask the same way."""
    m = sfft.prev_fast_len(int(min(n, len(x) / fs0 * fs))); k = min(len(x), int(round(m * fs0 / fs))); X = sfft.fft(x[:k])
    Y = np.zeros(m, np.complex64); h = min(k, m) // 2; Y[:h], Y[-h:] = X[:h] * m / k, X[-h:] * m / k
    y = sfft.ifft(Y) * _turn(f0 / fs * np.arange(m))
    return y, None if on is None else on[np.minimum((np.arange(m) * k / m).astype(int), k - 1)]


def environment(rng, label: str, q: dict, x, on, fs, f0, u: float, imp: dict) -> tuple[np.ndarray, dict]:
    """V2c. Everything is drawn in the same way for every class, except what physics ties to the band: longer echoes and a crowded raster for FM broadcast."""
    n, t, f = len(x), np.arange(len(x)) / fs, sfft.fftfreq(len(x), 1 / fs); obw = q["obw"]; p = {};
    snr = 6 + u * 40; p["snr_db"] = snr                                      # 6-46 dB; the order of V0's strengths is kept
    if label != "Noise":
        if rng.random() < .75:                                              # echoes: indoor or outdoor delays, direct path 0-20 dB over them
            outdoor = rng.random() < (.8 if label == "WBFM" else .3); ds = np.exp(rng.uniform(*np.log((2e-7, 4e-6) if outdoor else (2e-8, 2e-7)))); K = rng.uniform(0, 20); k = int(rng.integers(1, 7))
            d = rng.exponential(ds, k); a = np.exp(-d / 2 / ds) * (rng.standard_normal(k) + 1j * rng.standard_normal(k)); a /= np.sqrt(np.sum(np.abs(a) ** 2)) * 10 ** (K / 20); move = rng.random() < .25; X = sfft.fft(x); H = np.ones(n, np.complex64); y = 0
            for dj, aj in zip(d, a):
                if move and len(d) <= 3: y = y + np.complex64(aj) * sfft.ifft(X * _turn(-f * dj)) * _turn(rng.uniform(-12, 12) * t)      # each path at its own speed
                else: H += np.complex64(aj) * _turn(-f * dj)
            y = y + sfft.ifft(X * H); move = bool(move and len(d) <= 3)
            x = y / np.sqrt(np.mean(np.abs(y[on]) ** 2)); p.update(delay_spread_ns=ds * 1e9, direct_over_echo_db=K, moving=bool(move))
        line = np.exp(rng.uniform(np.log(.05), np.log(30))); drift = rng.normal(0, .02) * obw * rng.choice([0, 0, 1]); T = n / fs
        x = x * _turn(np.cumsum(rng.standard_normal(n)) * np.sqrt(line / fs / 2 / np.pi) + drift / T * t ** 2 / 2); p.update(linewidth_hz=line, drift_hz=drift)
        if rng.random() < (.6 if label == "WBFM" else .25):                 # another transmitter beside it, seldom touching
            if label == "WBFM":
                C = np.load(V1 / "clean" / "clean_WBFM.npy", mmap_mode="r"); j = int(rng.integers(len(C))); z = C[j, :, 0] / 27306. + 1j * C[j, :, 1] / 27306.; fz = _wbfm_rate(j); z = np.resize(z[np.abs(z) > 0] if (np.abs(z) == 0).any() else z, int(n / fs * fz) + 2); d = float(rng.choice([200e3, 300e3, 400e3], p=[.35, .35, .3]))
            else:
                other = wf.make(str(rng.choice(["GFSK", "2FSK", "BPSK", "QPSK", "16QAM", "GMSK"])), int(rng.integers(1 << 31))); r = np.exp(rng.uniform(np.log(.3), np.log(1.5))) * obw / other["obw"]; z, fz = np.resize(other["x"], int(n / fs * other["fs"] * r) + 2), other["fs"] * r; d = rng.uniform(1.3, 2.5) * obw * max(1, .5 + r * other["obw"] / obw / 2)
            fd = rng.choice([-1, 1]) * d
            if abs(f0 + fd) < .44 * fs:
                z, _ = place(z, fz, n, fs, f0 + fd); z = np.resize(z, n); lv = rng.uniform(-30, 6); x = x + z / np.sqrt(np.mean(np.abs(z) ** 2)) * 10 ** (lv / 20); p.update(neighbour_hz=float(fd), neighbour_db=lv)
    s2 = fs / obw * (10 ** (-snr / 10) if label != "Noise" else 1.) ; y = x + np.float32(np.sqrt(s2 / 2)) * _g(rng, n)      # floor: noise in the signal's width = signal - SNR
    n_obw = s2 * obw / fs
    if imp["spur"]:                                                         # one of the receiver's lines near the signal (V0's 10 % of the groups)
        fl = f0 + rng.uniform(-1.8, 1.8) * obw; y = y + np.sqrt(n_obw * 10 ** (imp["spur_rel_db"] / 10)) * _turn(fl * t); p["spur_hz"] = float(fl - f0)
    if rng.random() < .05:                                                  # clicks: switches, ignition
        for a in rng.integers(0, n - 64, max(1, rng.poisson(200 * n / fs))): L = int(rng.integers(1, 30)); y[a:a + L] += np.sqrt(s2) * 10 ** (rng.uniform(5, 20) / 20) * np.exp(1j * rng.uniform(0, 6.28))
        p["clicks"] = True
    e = np.abs(f) / fs; edge = np.where(e > .4, (e - .4) / .1, 0) * (2 if fs <= 4e6 else -3)             # measured shape of the span near its edges (notebook 02)
    y = sfft.ifft(sfft.fft(y) * (10 ** ((imp["tilt_db"] * f / fs + edge) / 20)).astype(np.float32))
    irr = rng.uniform(34, 50); y = y + 10 ** (-irr / 20) * np.exp(1j * rng.uniform(0, 6.28)) * np.conj(y); p["image_db"] = -irr
    level = -rng.uniform(2, 8) if rng.random() < .03 else -rng.uniform(12, 36); y = y / np.sqrt(np.mean(np.abs(y) ** 2)) * 10 ** (level / 20)
    y = y + 10 ** (-rng.uniform(36, 44) / 20) * np.exp(1j * rng.uniform(0, 6.28)); p["adc_rms_dbfs"] = level
    return y, p


_RATE = {}


def _wbfm_rate(j):
    if not _RATE: _RATE["r"] = [json.loads(l)["clean_fs_hz"] for l in open(V1 / "wbfm_index.jsonl", encoding="utf-8")]
    return _RATE["r"][j]


def capture(version: str, label: str, i: int, extra_db: float = 0.) -> dict:
    """The raw capture of transmission i: int8 I/Q, its rate, where the signal is, and the truth."""
    q, (m, imp) = wf.make(label, wf.seed_of(label, i)), v0_draws(label, i); rng = np.random.default_rng([_seed(0, label, i), 3]); obw = q["obw"]
    fs, f0 = tuning(rng, obw); width = min(obw * rng.uniform(1.1, 1.8), .4 * fs); asked = f0 + rng.uniform(-.1, .1) * obw             # what a person selects on the screen
    ppm = rng.uniform(-20, 20) if version == "V2c" else 0.
    val = split_of(group_of(label, i)) == "val"; n = int(min(N_MAX_VAL if val else N_MAX, len(q["x"]) / q["fs"] * fs, max(2 ** 17, (8 if val else 3.2) * SNIPPET_LEN / (4 * obw) * fs))); n = sfft.prev_fast_len(n)
    if q["params"].get("bursty") and not q["on"][:int(n / fs * q["fs"])].any(): q["x"], q["on"] = np.roll(q["x"], -int(np.argmax(q["on"]))), np.roll(q["on"], -int(np.argmax(q["on"])))
    x, on = place(q["x"], q["fs"] * (1 + ppm * 1e-6), n, fs, f0, q["on"]); n = len(x); t = np.arange(n) / fs
    if on.any(): x = x / np.sqrt(np.mean(np.abs(x[on]) ** 2))
    r2 = np.random.default_rng([_seed(0, label, i), 4 if version == "V2b" else 5]); snr0 = m["snr_db"]
    if version == "V2b":
        snr = None if snr0 is None else snr0 + extra_db
        x = x * _turn(np.cumsum(r2.standard_normal(n)) * np.sqrt(imp["linewidth_hz"] / fs / 2 / np.pi)); s2 = fs / obw * (1. if snr is None else 10 ** (-snr / 10)); y = x + np.float32(np.sqrt(s2 / 2)) * _g(r2, n); p = {"snr_db": snr}
        if imp["spur"]: y = y + np.sqrt(s2 * obw / fs * 10 ** (imp["spur_rel_db"] / 10)) * _turn((f0 + r2.uniform(-1.8, 1.8) * obw) * t)
        f = sfft.fftfreq(n, 1 / fs); y = sfft.ifft(sfft.fft(y) * 10 ** (imp["tilt_db"] * np.clip((f - f0) / (4 * obw), -.5, .5) / 20)).astype(np.complex64)    # V0's tilt, across the signal's channel
        y = y / np.sqrt(np.mean(np.abs(y) ** 2)) * 10 ** (LEVEL_DBFS / 20)
    else:
        u = r2.uniform() if snr0 is None else (snr0 + 5) / 35; y, p = environment(r2, label, q, x, on, fs, f0, min(1., u + extra_db / 40), imp); p["ppm"] = ppm
        if label == "Noise": p["snr_db"] = None
    if imp["compression"]:
        a = np.abs(y); top = np.percentile(a, 99) / 10 ** (imp["compression_db"] / 20); y = y / (a + 1e-30) * top * np.tanh(a / top)
    raw = np.stack([np.clip(np.round(y.real * 128), -128, 127), np.clip(np.round(y.imag * 128), -128, 127)], 1).astype(np.int8)
    return dict(raw=raw, fs=fs, asked_hz=float(asked), f0=float(f0), width=float(width), obw=float(obw), on=on, params=q["params"], receiver=p, clipped=float(np.mean(np.abs(raw.astype(np.int16)).max(1) >= 127)))


def app(c: dict, noise: bool = False) -> dict:
    """What the app does with a capture between the click and the model (session manager + classify._estimate): same functions, same settings."""
    x = (c["raw"][:, 0].astype(np.float32) + 1j * c["raw"][:, 1].astype(np.float32)) / 128; x = x - np.mean(x); fs = c["fs"]
    if noise: f, bw = c["f0"], c["obw"]                             # the app stops at "no signal"; the model's Noise class still needs windows
    else:
        q = inspect(x, fs, c["asked_hz"], c["width"])
        if not q.signal_found or not q.obw_hz > 0: return dict(found=False, why="no signal")
        f, bw = q.f_center_hz, min(q.obw_hz, c["width"])
    if fs / bw < sl.MIN_OVERSAMPLING: return dict(found=False, why="too wide")
    ratio = min(classify.CHANNEL_RATIO, fs / bw); need = classify.MAX_WINDOWS * SNIPPET_LEN / (ratio * bw)
    if abs(f) < ratio * bw / 2 + classify.LO_GUARD_FRAC * fs: return dict(found=False, why="receiver line in the channel")
    x = x[:int(min(classify.MAX_SAMPLES, fs * max(classify.MAX_CAPTURE_S, need)))]
    y, rate = classify.channel(x, fs, f, ratio * bw); w, st, info = sl.burst_windows(y, rate, classify.MAX_WINDOWS)
    return dict(found=len(w) > 0, why="no whole window", windows=w, starts=st, fs=rate, obw=float(bw), centre=float(f), mode=info["mode"])


def _store(w):
    w = w / np.sqrt(np.mean(np.abs(w) ** 2) + 1e-30); return np.stack([w.real, w.imag], 1).astype(np.float16)


def _feat(iq, fs):
    d = extract(iq[:, 0].astype(np.float32) + 1j * iq[:, 1].astype(np.float32), fs); return [d[k] for k in FEATURE_NAMES]


def _job(j):
    version, label, i = j; g = group_of(label, i); base = dict(id=f"syn-{label}-{i:05d}", label=label, group=g, split=split_of(g))
    if version == "V2a":
        y, m = window_a(label, i); iq = _store(y); meta = {**base, **{k: m[k] for k in ("snr_db", "fs_hz", "obw_hz", "airtime", "level_dbfs", "params", "impairments")}, "transmission_seed": wf.seed_of(label, i)}
        return iq, meta, _feat(iq, m["fs_hz"]), None, []
    extra, why = 0., []
    for tries in range(12):                                                 # the app never passes on what it does not find: same transmission, 3 dB stronger
        c = capture(version, label, i, extra); r = app(c, label == "Noise")
        if r["found"]:
            F = np.array([_feat(_store(w), r["fs"]) for w in r["windows"]], np.float32); ok = np.flatnonzero(sl.valid_windows(F)) if label != "Noise" else np.arange(len(F))
            if len(ok): break
            r["why"] = "no window of 6 dB"
        why.append(r["why"]); extra += 3
    else: return None, {**base, "failed": why}, None, None, []
    k = int(np.random.default_rng([_seed(0, label, i), 6]).choice(ok)); iq = _store(r["windows"][k]); a = int(r["starts"][k] / r["fs"] * c["fs"]); on = c["on"][a:a + int(SNIPPET_LEN / r["fs"] * c["fs"])]
    meta = {**base, "snr_db": c["receiver"]["snr_db"], "fs_hz": r["fs"], "obw_hz": r["obw"], "airtime": round(float(on.mean()) if len(on) else 0., 3), "params": {k_: v for k_, v in c["params"].items() if v is not None}, "receiver": c["receiver"], "transmission_seed": wf.seed_of(label, i),
            "capture": dict(fs_hz=c["fs"], samples=len(c["raw"]), offset_hz=c["f0"], asked_hz=c["asked_hz"], asked_width_hz=c["width"], true_obw_hz=c["obw"], clipped=c["clipped"], stronger_by_db=extra, refused=why),
            "window": dict(start=int(r["starts"][k]), of=len(F), usable=int(len(ok)), mode=r["mode"])}
    every = [[base["id"], label, g, base["split"], c["receiver"]["snr_db"], r["fs"], r["obw"], c["obw"], int(s), window_obw(w, r["fs"]), *f] for s, w, f in zip(r["starts"], r["windows"], F)] if base["split"] == "val" else []
    return iq, meta, F[k].tolist(), c["raw"] if version == "V2c" or base["split"] == "val" else None, every      # V2b's other captures can be made again from their numbers


def build(version: str, pilot: bool = False, workers: int = 13, raw: bool = True) -> Path:
    """One class at a time; a class whose files are complete is skipped, so an interrupted run continues."""
    from .feature_eval import pmap
    out = EXP / (f"pilot_{version}" if pilot else version); (out / "parts").mkdir(parents=True, exist_ok=True); ids = [i for g in range(0, 100, 10) for i in range(g * 20, g * 20 + (20 if version == "V2a" else 6))] if pilot else list(range(2000)); t0 = time.time()
    if (out / "features.csv").exists(): print(out, "is complete"); return out
    for l in CLASSES:
        done = out / "parts" / f"{l}.done"
        if done.exists(): continue
        if shutil.disk_usage(EXP).free < 25e9: raise RuntimeError("less than 25 GB free: stopped")
        if version == "V2a" and l == "WBFM":                                # V1's station, V1's window
            if pilot: d = pd.read_csv(V1 / "features.csv"); d[(d.label == "WBFM")].iloc[ids][AS_READ].to_csv(out / "parts" / "WBFM.csv", index=False); (out / "parts" / "WBFM.jsonl").write_text(""); done.touch(); continue
            shutil.copyfile(V1 / "iq_WBFM.npy", out / "iq_WBFM.npy"); lines = [x for x in open(V1 / "index.jsonl", encoding="utf-8") if '"label": "WBFM"' in x]; (out / "parts" / "WBFM.jsonl").write_text("".join(lines), encoding="utf-8")
            d = pd.read_csv(V1 / "features.csv"); d[d.label == "WBFM"][AS_READ].to_csv(out / "parts" / "WBFM.csv", index=False); done.touch(); continue
        iq = np.lib.format.open_memmap(out / f"iq_{l}.npy", "w+", np.float16, (len(ids), SNIPPET_LEN, 2)); M, R, V, at = [], [], [], 0; fh = open(out / f"raw_{l}.ci8", "wb") if version != "V2a" and raw else None
        for a in range(0, len(ids), 440):
            for k, (y, m, f, c, ev) in enumerate(pmap(_job, [(version, l, i) for i in ids[a:a + 440]], workers, 2)):
                if y is None: print("no window from", m, flush=True); m["id"] += "-failed"; M.append(m); R.append([None] * len(COLUMNS)); continue
                iq[a + k] = y
                if fh and c is not None: m["capture"]["raw_start"] = at; fh.write(c.tobytes()); at += len(c)
                M.append(m); R.append([m.get(q) for q in META_COLUMNS] + [float(f"{v:.6g}") for v in f]); V += ev
        good = [k for k, m in enumerate(M) if not m["id"].endswith("-failed")]; iq.flush()
        if len(good) < len(M): keep = np.array(iq[good]); del iq; np.save(out / f"iq_{l}.npy", keep)                  # rows stay in step with features.csv
        fh and fh.close(); (out / "parts" / f"{l}.jsonl").write_text("".join(json.dumps(m) + "\n" for m in M), encoding="utf-8"); pd.DataFrame(R, columns=COLUMNS).dropna(subset=["label"]).to_csv(out / "parts" / f"{l}.csv", index=False)
        if V: pd.DataFrame(V, columns=["id", "label", "group", "split", "snr_db", "fs_hz", "obw_app", "obw_true", "start", "obw_m", *FEATURE_NAMES]).to_csv(out / "parts" / f"{l}_windows.csv", index=False)
        done.touch(); print(f"{version} {l} {time.time() - t0:.0f} s, {shutil.disk_usage(EXP).free / 1e9:.0f} GB free", flush=True)
    for name in ("jsonl", "csv"):
        if name == "csv": pd.concat([pd.read_csv(out / "parts" / f"{l}.csv") for l in CLASSES]).to_csv(out / "features.csv", index=False)
        else: (out / "index.jsonl").write_text("".join((out / "parts" / f"{l}.jsonl").read_text(encoding="utf-8") for l in CLASSES), encoding="utf-8")
    W = [out / "parts" / f"{l}_windows.csv" for l in CLASSES]; W = [p for p in W if p.exists()]
    if W: pd.concat([pd.read_csv(p) for p in W]).to_csv(out / "val_windows.csv", index=False)
    for f in ("dataset_v2.py", "waveforms_v2.py"): shutil.copyfile(Path(__file__).with_name(f), out / f"generator_{f}")
    (out / "info.json").write_text(json.dumps(dict(version=version, seed=0, per_class=len(ids), made=time.strftime("%Y-%m-%d %H:%M"), seconds=round(time.time() - t0)), indent=1)); return out


if __name__ == "__main__":
    build(sys.argv[1], "--pilot" in sys.argv)
