"""Validation of the Signal Inspector (notebook 05): signals with exactly known properties, the UNCHANGED Inspector
run on them, and the same for real recordings. Test code only; nothing in the app imports it.

Truth. The clean signal is generated first and measured without noise (whole-capture FFT for the occupied bandwidth
and the power centroid), then white noise of known density N0 is added. SNR = power while the signal is on / (N0 x its true
99 % bandwidth): the Inspector's own definition, except that the Inspector averages the power over the whole capture.
"""
from __future__ import annotations

import time

import numpy as np
from scipy import fft as sfft
from scipy import signal as sps

from .dc import remove_dc
from .ble import SPS, find_packets
from .detector_eval import _place, _rrc, find_recording, fm_pilots, key_presses, pmap  # noqa: F401  (used by the notebook)
from .detect import fcme, threshold_factor
from .inspect import LEGACY, Fixes, _band_filter, _bursts, _mavg, channelize, inspect

N0_DB = -100.0                      # noise density of every synthetic scene, dBFS/Hz
POINTS = {"bpsk": np.array([1, -1]), "qpsk": np.exp(1j * np.pi * (np.arange(4) / 2 + .25)),
          "8psk": np.exp(2j * np.pi * np.arange(8) / 8), "16qam": np.array([a + 1j * b for a in (-3, -1, 1, 3) for b in (-3, -1, 1, 3)]) / np.sqrt(10)}
# what an ideal Inspector would say about each kind: keying hint, symbol rate visible in |x|^2, FSK levels
FAMILY = {"tone": "carrier", "am": "AM", "fm": "constant envelope", "nbfm": "constant envelope", "ook": "on/off", "2fsk": "constant envelope",
          "4fsk": "constant envelope", "gfsk": "constant envelope", "gmsk": "constant envelope", "bpsk": "linear", "qpsk": "linear", "8psk": "linear", "16qam": "linear", "ofdm": "noise-like"}


def _smooth(x, taps):
    return sps.fftconvolve(x, taps, mode="same")


def wave(kind: str, fs: float, n: int, rng, rs: float = 20e3, h: float = 1.0, beta: float = .35, bt: float = .5, depth: float = .6,
         audio: float = 1e3, dev: float = 75e3, fmax: float = 15e3, bw: float = 2e5, tone_audio: bool = False, rect: bool = False) -> tuple[np.ndarray, float]:
    """(complex samples of mean power about 1, their rate). rs: symbol rate, h: FSK index, dev/fmax: FM deviation and audio width."""
    T = n / fs
    if kind == "tone":
        m = max(64, int(T * 4000))
        return np.ones(m, np.complex64), m / T
    if kind in ("am", "fm", "nbfm"):
        if kind == "nbfm":
            dev, fmax = 2.5e3, 3e3
        fl = 20e3 if kind == "am" else 4 * (dev + fmax)
        m = int(T * fl)
        t = np.arange(m) / (m / T)
        if tone_audio or kind == "am":
            a = np.sin(2 * np.pi * (audio if kind == "am" else fmax) * t)
        else:                                                 # speech/music-like: band-limited noise, clipped at 1
            f = np.fft.rfftfreq(m, T / m)
            a = np.fft.irfft(np.fft.rfft(rng.standard_normal(m)) * (f < fmax) * (f > 50), m)
            a = np.clip(a / (2.5 * a.std()), -1, 1)
        x = 1 + depth * a if kind == "am" else np.exp(2j * np.pi * dev * np.cumsum(a) * T / m)
        return x.astype(np.complex64), m / T
    if kind in ("ook", "2fsk", "4fsk", "gfsk", "gmsk"):
        k = 32 if kind == "ook" else 16                       # samples per symbol
        ns = int(np.ceil(T * rs)) + 1
        M = 4 if kind == "4fsk" else 2
        s = np.repeat(rng.integers(0, M, ns) * 2.0 - (M - 1), k)
        if kind == "ook":
            x = (s > 0).astype(float)
        else:
            if kind in ("gfsk", "gmsk"):
                bt, h = (.3, .5) if kind == "gmsk" else (bt, h)
                t = np.arange(-3 * k, 3 * k + 1) / k
                g = np.exp(-2 * (np.pi * bt * t) ** 2 / np.log(2))
                s = _smooth(s, g / g.sum())
            x = np.exp(1j * np.pi * h * np.cumsum(s) / k)
        m = int(round(T * rs * k))
        return x[:m].astype(np.complex64), m / T
    if kind in POINTS:
        k, ns = 16, int(np.ceil(T * rs)) + 1
        sym = POINTS[kind][rng.integers(0, len(POINTS[kind]), ns)]
        x = np.repeat(sym, k) if rect else _rrc(sym, k, beta) * np.sqrt(k)
        m = int(round(T * rs * k))
        return x[:m].astype(np.complex64), m / T
    if kind == "ofdm":                                        # 52 of 64 carriers around an empty centre, 1/4 prefix, 2x oversampled
        df = bw / 53
        m1, ns = 128, int(np.ceil(T * df / 1.25)) + 1
        X = np.zeros((ns, m1), complex)
        X[:, np.r_[1:27, -26:0]] = np.exp(1j * np.pi / 2 * rng.integers(0, 4, (ns, 52)))
        y = np.fft.ifft(X, axis=1) * m1 / np.sqrt(52)
        x = np.concatenate([y[:, -32:], y], axis=1).ravel()
        m = int(round(T * df * m1))
        return x[:m].astype(np.complex64), m / T
    if kind == "flat":                                        # band-limited noise
        m = int(T * 2 * bw)
        f = np.abs(np.fft.fftfreq(m, T / m))
        x = np.fft.ifft(np.fft.fft(rng.standard_normal(m) + 1j * rng.standard_normal(m)) * (f <= bw / 2)) * np.sqrt(1.0)
        return (x / np.sqrt(np.mean(np.abs(x) ** 2))).astype(np.complex64), m / T
    raise ValueError(kind)


def keyed(on, n: int, fs: float, ramp_s: float = 20e-6) -> np.ndarray:
    """Amplitude of a transmitter that is on during the intervals `on` (s): raised-cosine POWER ramps, half power at the given times."""
    a, t = np.zeros(n, np.float32), None
    r = max(ramp_s, 2 / fs)
    for t0, t1 in on:
        i0, i1 = max(0, int((t0 - r) * fs)), min(n, int((t1 + r) * fs) + 1)
        t = np.arange(i0, i1) / fs
        up = np.clip((t - t0) / r + .5, 0, 1)
        dn = np.clip((t1 - t) / r + .5, 0, 1)
        a[i0:i1] = np.maximum(a[i0:i1], np.sqrt((1 - np.cos(np.pi * up)) / 2 * (1 - np.cos(np.pi * dn)) / 2))
    return a


def spectrum_truth(x: np.ndarray, fs: float) -> dict:
    """Power, centroid and 99 % bandwidth (0.5 % left out on each side) of a clean signal, from one FFT of all of it."""
    P = np.fft.fftshift(np.abs(sfft.fft(x)) ** 2).astype(np.float64)
    f = np.fft.fftshift(np.fft.fftfreq(len(x), 1 / fs))
    c = np.cumsum(P) / P.sum()
    lo, hi = f[np.searchsorted(c, .005)], f[np.searchsorted(c, .995)]
    return {"power": float(np.mean(np.abs(x) ** 2)), "centroid": float(np.sum(f * P) / P.sum()), "obw": float(hi - lo), "f_lo": float(lo), "f_hi": float(hi)}


def bw_x_db(x: np.ndarray, fs: float, bw: float, below: float = 26.0) -> float:
    """-x dB bandwidth of a clean signal: Welch at about bw/100 resolution."""
    n = int(np.clip(2 ** np.ceil(np.log2(150 * fs / max(bw, 1.0))), 256, len(x) // 4))
    f, p = sps.welch(x, fs, nperseg=n, return_onesided=False, detrend=False)
    a = np.sort(f[p >= p.max() * 10 ** (-below / 10)])
    return float(a[-1] - a[0] + fs / n)


def scene(fs: float, dur: float, signals: list[dict], seed: int = 0, n0_db: float | None = N0_DB) -> tuple[np.ndarray, list[dict]]:
    """Signals plus white noise. signals: {kind, f, snr or dbfs, on: [[t0, t1], ...] or None, ...wave() parameters}."""
    n, rng = sfft.next_fast_len(int(fs * dur)), np.random.default_rng(seed)
    n0 = 10 ** (N0_DB / 10)
    out = np.zeros(n, np.complex64)
    if n0_db is not None:
        out += np.sqrt(10 ** (n0_db / 10) * fs / 2, dtype=np.float32) * (rng.standard_normal(n, np.float32) + 1j * rng.standard_normal(n, np.float32))
    truth = []
    for s in signals:
        p = {k: v for k, v in s.items() if k not in ("kind", "f", "snr", "dbfs", "on")}
        w, fl = wave(s["kind"], fs, n, rng, **p)
        y = _place(w, fl, n, fs, s["f"])
        if s.get("on") is not None:
            y = y * keyed(s["on"], n, fs)
        t = spectrum_truth(y, fs)
        duty = sum(b - a for a, b in s["on"]) / dur if s.get("on") is not None else 1.0
        p_on = t["power"] / max(duty, 1e-9)
        want = 10 ** (s["dbfs"] / 10) if "dbfs" in s else 10 ** (s["snr"] / 10) * n0 * max(t["obw"], 1.0)
        g = np.sqrt(want / p_on)
        t |= {"kind": s["kind"], "f": s["f"], "p_on_db": 10 * np.log10(want), "p_avg_db": 10 * np.log10(want * duty), "duty": duty, "on": s.get("on"),
              "snr_on": 10 * np.log10(want / n0 / max(t["obw"], 1.0)), "clean": y, "g": g}
        out += np.float32(g) * y
        truth.append(t)
    return out, truth


def fields(r) -> dict:
    """The Inspector's answers as one flat row."""
    b, hint = r.bursts, {h["name"]: h["value"] for h in r.hints}
    d = np.flatnonzero(np.diff(np.r_[False, r.series["on"], False].astype(np.int8)))       # every burst's length, not only the median
    return {"found": r.signal_found, "r_f": r.f_center_hz, "r_obw": r.obw_hz or np.nan, "r_bw26": r.bw26_hz or np.nan, "r_power": np.nan if r.power_dbfs is None else r.power_dbfs,
            "r_n0": r.noise_dbfs_hz, "r_snr": np.nan if r.snr_db is None else r.snr_db, "fsc": r.fs_channel_hz, "conf": r.bw_confidence, "too_narrow": bool(r.width_warning), "past_span": bool(r.span_warning),
            "continuous": b.continuous, "count": b.count, "r_duty": b.duty, "r_len": b.length_ms.get("median", np.nan), "len_min": b.length_ms.get("min", np.nan), "len_max": b.length_ms.get("max", np.nan),
            "r_gap": b.gap_ms.get("median", np.nan), "r_period": b.period_ms or np.nan, "r_on": np.nan if b.on_power_dbfs is None else b.on_power_dbfs, "unit": b.unit, "frames": b.packets,
            "keying": hint.get("Keying", ""), "levels": list(r.fsk_levels_hz), "level_hint": "Frequency levels" in hint, "r_rs": r.symbol_rate_hz or np.nan, "order": r.constellation_order,
            "am_depth": r.am_depth, "am_audio": r.am_audio_hz, "carrier": r.carrier_fraction, "noise_like": r.noise_like, "flatness": r.spectral_flatness, "spread": r.envelope_spread,
            "all_ms": [] if b.continuous or not b.count else list(np.round((d[1::2] - d[::2]) / r.fs_channel_hz * 1e3, 3)), "snr_avg": np.nan if r.snr_avg_db is None else r.snr_avg_db, "bw26_ok": r.bw26_reliable, "neighbour": r.neighbour_hz or np.nan, "untimed": any("not measurable" in n for n in r.notes), "others": any("Other signals" in n for n in r.notes)}


def run(job: dict) -> dict:
    """One synthetic case. job: fs, dur, signals (the first one is inspected), seed, width (or ratio to the true 99 % width),
    miss (Hz: how far the request is off), tag, dc (remove the capture's mean, as the app does)."""
    x, truth = scene(job["fs"], job["dur"], job["signals"], job.get("seed", 0))
    row = {"tag": job.get("tag"), "fs": job["fs"], "dur": job["dur"], "seed": job.get("seed", 0)}
    if truth:
        t = truth[0]
        f0, width = t["f"], job.get("width") or max(1e3, job.get("ratio", 1.5) * t["obw"])
        if job.get("bw26"):
            row["bw26"] = bw_x_db(t["clean"], job["fs"], t["obw"])
        row |= {k: t[k] for k in ("kind", "f", "centroid", "obw", "p_on_db", "p_avg_db", "duty", "snr_on")}
    else:
        f0, width = job["f"], job["width"]
    x = remove_dc(x) if job.get("dc", True) else x
    a = time.perf_counter()
    r = inspect(x, job["fs"], f0 + job.get("miss", 0.0), width, fixes=job.get("fixes", LEGACY))
    return row | {"width": width, "miss": job.get("miss", 0.0), "sec": time.perf_counter() - a} | fields(r)


# ------------------------------------------------------------------ trial versions of possible fixes (NOT used by the app)
def capture_floor(x: np.ndarray, fs: float) -> float:
    """Noise density of the whole capture, dBFS/Hz (FCME on a 2048-bin spectrum, inner 90 % of the span)."""
    f, p = sps.welch(x, fs, nperseg=2048, return_onesided=False, detrend=False)
    n, _ = fcme(p[np.abs(f) < .45 * fs], threshold_factor(1e-3, .95 * (2 * len(x) / 2048 - 1)), .1)
    return float(10 * np.log10(n))


def two_pass(x: np.ndarray, fs: float, offset: float, width: float, k: float = 8.0) -> dict:
    """Trial: look for activity in the REQUESTED band first, then measure the spectrum only while the signal is on.
    The envelope is averaged over k independent noise samples, so that noise crosses +6 dB about once in 400 000 looks
    (Gamma tail exp(-k (4 - 1 - ln 4))); the app averages 4 samples, about 2 independent ones. Thresholds unchanged."""
    y, fsc = channelize(x, fs, offset, width)
    f, p = sps.welch(y, fsc, nperseg=min(4096, len(y) // 8), return_onesided=False, detrend=False)
    out = np.abs(f) < .4 * fsc
    noise, _ = fcme(p[out], threshold_factor(1e-3, .95 * (2 * len(y) / min(4096, len(y) // 8) - 1)), .1)
    cutoff = width / 2
    H = _band_filter(np.abs(np.fft.fftfreq(len(y), 1 / fsc)), cutoff)
    pw = np.abs(sfft.ifft(sfft.fft(y) * H)) ** 2
    np_ = noise * float(np.mean(H ** 2)) * fsc                # exact noise power of this filter
    w = max(4, int(np.ceil(k * fsc / (fsc * np.mean(H ** 2)))))
    b, on = _bursts(_mavg(pw, w), fsc, np_, min_run=w, frames=False)
    res = {"found": False, "count": b.count, "len": b.length_ms.get("median", np.nan), "len_max": b.length_ms.get("max", np.nan), "duty": b.duty, "period": b.period_ms or np.nan, "continuous": b.continuous, "res_ms": 1e3 * w / fsc}
    if not on.any():
        return res
    seg = y[on]
    n = int(min(4096, max(64, 2 ** np.floor(np.log2(max(len(seg) / 8, 64))))))
    f, p = sps.welch(seg, fsc, nperseg=min(n, len(seg)), return_onesided=False, detrend=False)
    f, p = np.fft.fftshift(f), np.fft.fftshift(p)
    s = np.where((np.abs(f) < .4 * fsc) & (p > 2 * noise), p - noise, 0)
    if s.sum() <= 0:
        return res
    c = np.cumsum(s) / s.sum()
    obw = float(np.subtract(*np.interp([.995, .005], c, f)))
    snr = 10 * np.log10(s.sum() * (f[1] - f[0]) / noise / max(obw, fsc / n))
    return res | {"found": bool(snr >= 6), "snr": float(snr), "obw": obw, "f": float(np.sum(s * f) / s.sum())}


def trial(job: dict) -> dict:
    """run() plus the trial versions on the same samples: t_* = two_pass, floor = capture_floor, cv_all / cv_band = envelope
    spread on the whole channel (what the app tests) and on the signal's own band."""
    x, truth = scene(job["fs"], job["dur"], job["signals"], job.get("seed", 0))
    t = truth[0] if truth else None
    x = remove_dc(x)
    f0, width = (t["f"], job.get("width") or max(1e3, job.get("ratio", 1.5) * t["obw"])) if t else (job["f"], job["width"])
    r = inspect(x, job["fs"], f0, width, fixes=job.get("fixes", LEGACY))
    a = time.perf_counter()
    q = two_pass(x, job["fs"], f0, width)
    yb = np.abs(r.series["yb"])
    ch = np.abs(r.channel)
    cv = lambda v: float(v.std() / v.mean())
    base = {k: t[k] for k in ("kind", "obw", "snr_on", "duty")} if t else {}
    return base | {"tag": job.get("tag"), "width": width, "t_sec": time.perf_counter() - a, "floor": capture_floor(x, job["fs"]), "cv_all": cv(ch), "cv_band": cv(yb)} | fields(r) | {"t_" + k: v for k, v in q.items()}


def runs(jobs: list[dict], workers: int | None = None, fn=run):
    """run() (or fn) over all jobs in processes, as a table."""
    import pandas as pd
    order = sorted(range(len(jobs)), key=lambda i: -jobs[i]["fs"] * jobs[i]["dur"])
    res = pmap(fn, [jobs[i] for i in order], workers)
    out = [None] * len(jobs)
    for i, r in zip(order, res):
        out[i] = r
    return pd.DataFrame(out)


def pulses(length: float, gap: float, dur: float, start: float = .01, end: float = .01) -> list[list[float]]:
    return [[t, t + length] for t in np.arange(start, dur - length - end, length + gap)]


# ------------------------------------------------------------------ channel extraction
def channel_error(fs: float, n: int, offset: float, width: float, kind: str = "qpsk", seed: int = 0, **p) -> dict:
    """The cut channel against the same clean signal generated directly at the channel's rate (no noise): amplitude, delay, distortion."""
    rng = np.random.default_rng(seed)
    w, fl = wave(kind, fs, n, rng, **p)
    x = _place(w, fl, n, fs, offset)
    y, fsc = channelize(x, fs, offset, width)
    ref = _place(w, fl, len(y), fsc, 0.0)                     # truth: same waveform, no shift, no decimation
    X, Y = sfft.fft(ref), sfft.fft(y)
    c = sfft.ifft(np.conj(X) * Y)
    lag = int(np.argmax(np.abs(c)))
    g = np.vdot(ref, y) / np.vdot(ref, ref)
    err = y - g * ref
    return {"fs": fs, "dec": fs / fsc, "fsc": fsc, "true_rate": fs * len(y) / n, "gain_db": 20 * np.log10(abs(g)), "phase_deg": float(np.degrees(np.angle(g))),
            "lag": lag if lag < len(y) / 2 else lag - len(y), "evm_db": 10 * np.log10(np.mean(np.abs(err) ** 2) / np.mean(np.abs(ref) ** 2) + 1e-20)}


# ------------------------------------------------------------------ real recordings
def runs_of(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Starts and ends of the True runs that lie wholly inside."""
    d = np.diff(np.r_[False, mask, False].astype(np.int8))
    a, b = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    ok = (a > 0) & (b < len(mask))
    return a[ok], b[ok]


def key_reference(x: np.ndarray, fs: float, off: float, half_hz: float = 20e3) -> dict:
    """Pulses of a STRONG key-fob press, measured without the Inspector: +-20 kHz around the carrier, 25 us average, half of the
    pulses' own power as the threshold, anything shorter than 0.2 ms ignored (the fob's shortest pulse is about 0.7 ms)."""
    f = np.fft.fftfreq(len(x), 1 / fs)
    e = np.abs(sfft.ifft(sfft.fft(x) * (np.abs(f - off) <= half_hz))) ** 2
    w = max(1, int(25e-6 * fs))
    e = np.convolve(e, np.ones(w) / w, mode="same")
    on = e > np.percentile(e, 90) / 2
    a, b = runs_of(on)
    keep = (b - a) > 2e-4 * fs
    a, b = a[keep], b[keep]
    ms, gap = 1e3 / fs, (a[1:] - b[:-1])
    return {"n": len(a), "len": float(np.median(b - a) * ms), "gap": float(np.median(gap) * ms), "lens": ((b - a) * ms).round(3).tolist(), "gaps": (gap * ms).round(3).tolist(),
            "on_db": float(10 * np.log10(np.mean(np.concatenate([e[i + w:j - w] for i, j in zip(a, b)])))), "first": float(a[0] / fs), "last": float(b[-1] / fs)}


def key_job(job: dict) -> dict:
    """One real key press, with white noise added so that its pulses stand `snr` dB (in 20 kHz) over the noise (None: as recorded)."""
    from ..core.sigmf_io import SigMFRecording
    r = SigMFRecording.open(job["path"])
    fs, off = r.settings.sample_rate_hz, job["f"] - r.settings.center_freq_hz
    x = r.read(0, r.n_samples).samples.astype(np.complex64)
    ref = key_reference(x, fs, off)
    if job.get("snr") is not None:
        n0 = 10 ** ((ref["on_db"] - job["snr"]) / 10) / 20e3
        rng = np.random.default_rng(job.get("seed", 0))
        x = x + np.sqrt(n0 * fs / 2).astype(np.float32) * (rng.standard_normal(len(x), np.float32) + 1j * rng.standard_normal(len(x), np.float32))
    a = time.perf_counter()
    q = inspect(x, fs, off, job["width"], fixes=job.get("fixes", LEGACY))
    return {"obs": job["path"][-14:-11], "snr": job.get("snr"), "width": job["width"], "sec": time.perf_counter() - a, "ref_n": ref["n"], "ref_len": ref["len"], "ref_gap": ref["gap"],
            "ref_on": ref["on_db"], "ref_f": off, "lens": ref["lens"], "gaps": ref["gaps"]} | fields(q)


def real_job(job: dict) -> dict:
    """The Inspector on a stretch of a real recording (rec, t0, dur, f, width), as the app does it (mean removed). add_db: raise the noise by that much."""
    r = find_recording(job["rec"])
    fs, fc = r.settings.sample_rate_hz, r.settings.center_freq_hz
    x = remove_dc(r.read(int(job["t0"] * fs), int(job["dur"] * fs)).samples.astype(np.complex64))
    if job.get("add_db"):
        n0 = 10 ** (job["n0"] / 10) * (10 ** (job["add_db"] / 10) - 1)
        rng = np.random.default_rng(1)
        x = x + np.sqrt(n0 * fs / 2).astype(np.float32) * (rng.standard_normal(len(x), np.float32) + 1j * rng.standard_normal(len(x), np.float32))
    a = time.perf_counter()
    q = inspect(x, fs, job["f"] - fc, job["width"], fixes=job.get("fixes", LEGACY))
    return {k: v for k, v in job.items()} | {"fs": fs, "sec": time.perf_counter() - a} | fields(q) | {"r_f": q.f_center_hz + fc, "neighbour": np.nan if q.neighbour_hz is None else q.neighbour_hz + fc, "floor": capture_floor(x, fs)} | (
        {"t_" + k: v for k, v in two_pass(x, fs, job["f"] - fc, job["width"]).items()} if job.get("trial") else {})


def ble_packets(rec: str, t0: float, dur: float) -> list[dict]:
    """Decoded advertising packets on channel 37 (CRC correct): exact start, length and address, without the Inspector.
    A packet of B bits after the preamble lasts B + 8 us at 1 Mb/s."""
    r = find_recording(rec)
    fs, fc = r.settings.sample_rate_hz, r.settings.center_freq_hz
    n = int(dur * fs)
    X = sfft.fft(r.read(int(t0 * fs), n).samples.astype(np.complex64), workers=4)
    m = int(dur * SPS * 1e6)
    k = np.arange(-m // 2, m // 2)
    Y = np.zeros(m, np.complex64)
    Y[k % m] = X[(int(round((2402e6 - fc) * dur)) + k) % n] * (np.abs(k / dur) <= .8e6)
    y = sfft.ifft(Y)
    return [{"t": t0 + p["t_s"], "ms": (p["bits"] + 8) / 1e3, "who": p["adva"]} for p in find_packets(y, SPS * 1e6) if p["crc_ok"]]


def pilots_job(job: dict) -> list[float]:
    return [a["f"] for a in fm_pilots(find_recording(job["rec"]), job["t0"], job["dur"]) if a["status"] == "station"]


# ------------------------------------------------------------------ cost
def profile(fs: float, dur: float, width: float, kind: str = "ofdm", fixes: Fixes = LEGACY, **p) -> dict:
    """Seconds of one inspection, by part (own time of the main steps, from cProfile)."""
    import cProfile
    import pstats
    x, _ = scene(fs, dur, [dict(kind=kind, f=.05 * fs, snr=20, **p)])
    pr = cProfile.Profile()
    a = time.perf_counter()
    pr.runcall(inspect, x, fs, .05 * fs, width, fixes=fixes)
    total = time.perf_counter() - a
    part = {"channelize": "cut channel", "welch": "spectrum", "_noise_burst_rate": "noise-only burst simulation", "_bursts": "burst detection", "_fsk_levels": "FSK levels",
            "_symbol_rate": "symbol rate", "_line_db_at": "symbol rate", "_constellation": "constellation", "time_views": "plots", "spectrogram": "plots", "_am": "AM"}
    out = {}
    for (file, _, name), (_, _, _, cum, callers) in pstats.Stats(pr).stats.items():
        if name in part and any(c[2] == "inspect" for c in callers):
            out[part[name]] = out.get(part[name], 0.0) + sum(v[3] for c, v in callers.items() if c[2] == "inspect")
    out["envelope, filter, phase (inline)"] = total - sum(out.values())
    return {"total": total, **out}


# ------------------------------------------------------------------ before / after: the cases of notebook 05, same seeds
KINDS = {"tone": {}, "am": {}, "nbfm": {}, "fm": {}, "ook": dict(rs=2e3), "2fsk": dict(rs=2e4, h=2.), "4fsk": dict(rs=2e4, h=2.), "gfsk": dict(rs=1e5, h=.5),
         "gmsk": dict(rs=1e5), "bpsk": dict(rs=5e4), "qpsk": dict(rs=5e4), "8psk": dict(rs=5e4), "16qam": dict(rs=5e4), "ofdm": dict(bw=2e5)}
FM_RECS = {"23-36-12": 99e6, "23-36-53": 102e6}
WIFI = {"23-23-33": (2462e6, "ESP32, ch 11, 1 m"), "01-13-49": (2437e6, "ESP32, ch 6, 1 m"), "01-23-03": (2412e6, "ESP32, ch 1, 1 m"),
        "01-53-40": (2412e6, "ESP32, ch 1, 802.11b, 1 m"), "00-51-46": (2442e6, "home router, ch 7")}
ESP = "D0:CF:13:E3:79:9A"


def make(kind: str, snr: float, f: float = 3e5, **k) -> dict:
    """A signal of notebook 05 (a tone has no bandwidth: its level is set over the noise in 1 kHz)."""
    return dict(kind=kind, f=f, **(dict(dbfs=N0_DB + 30 + snr) if kind == "tone" else dict(snr=snr)), **KINDS[kind], **k)


def cases(name: str) -> list[dict]:
    """The synthetic cases of notebook 05 by name; tag holds what varies."""
    sig = lambda kind, **k: dict(kind=kind, f=3e5, **k)
    if name == "steady":
        return [dict(fs=2e6, dur=.3, seed=s, tag=(k, q), ratio=1.5, bw26=True, signals=[make(k, q)]) for k in KINDS for q in (4, 6, 8, 10, 15, 20, 30, 40) for s in range(4)]
    if name == "width":
        return [dict(fs=2e6, dur=.3, seed=s, tag=(k, r), ratio=r, signals=[make(k, 25)]) for k in ("am", "fm", "2fsk", "gfsk", "qpsk", "ofdm") for r in (.1, .25, .5, 1, 2, 4, 8) for s in range(2)]
    if name == "miss":
        return [dict(fs=2e6, dur=.3, seed=1, tag=(k, m), ratio=1.5, miss=m * b, signals=[make(k, 25)]) for k, b in (("qpsk", 58e3), ("fm", 148e3), ("gfsk", 103e3)) for m in (0, .25, .5, .75, 1, 1.25, 1.5)]
    if name == "neighbour":
        return [dict(fs=2e6, dur=.3, seed=1, tag=(a, l), width=8e4, signals=[sig("qpsk", snr=20, rs=5e4), dict(kind="qpsk", f=3e5 + a * 67.5e3, snr=20 + l, rs=5e4)])
                for a in (.5, .8, 1, 1.1, 1.3, 1.6, 2) for l in (-10, 0, 10, 20, 30)]
    if name == "noise":
        return [dict(fs=fs, dur=.3, seed=s, tag=(fs, w), f=f, width=w, signals=[]) for fs, n in ((2e6, 100), (10e6, 8)) for w in (1e3, 1e4, 1e5, 5e5) for s in range(n) for f in (3e5, -5e5)]
    if name == "bursts":
        return [dict(fs=2e6, dur=.5, seed=s, tag=(n, L, q), ratio=1.5, signals=[make("gfsk", q, on=pulses(L / 1e3, .48 / n - L / 1e3, .5)[:n])])
                for n in (1, 8) for L in (.5, 2, 10, 40) for q in (8, 12, 16, 20, 30, 40) for s in range(3)]
    if name == "trains":
        return [dict(fs=2e6, dur=.4, tag=(p, d, q), width=2e5, signals=[make("gfsk", q, on=pulses(p * d / 1e3, p * (1 - d) / 1e3, .4))]) for p in (.1, .2, .5, 1, 2, 5, 20) for d in (.1, .3, .5, .7, .9) for q in (12, 25)]
    if name == "keyed":
        return [dict(fs=2e6, dur=.3, seed=s, tag=(k + (f" {p['rs']:g} Bd" if p else ""), q), ratio=1.5, signals=[sig(k, snr=q, **p)])
                for k, p in [("fm", {}), ("gfsk", dict(rs=1e5))] + [("ook", dict(rs=v)) for v in (5e2, 1e3, 2e3, 5e3, 1e4)] for q in (10, 15, 20, 30) for s in range(2)]
    if name == "symbols":
        return [dict(fs=2e6, dur=.4, seed=s, tag=(k, str(b), q), signals=[sig(k, snr=q, rs=5e4, **(dict(rect=True) if b == "rect" else dict(beta=b)))], **(dict(width=2e5) if b == "rect" else dict(ratio=1.3)))
                for k in ("bpsk", "qpsk", "8psk", "16qam") for b in (.1, .2, .35, .5, 1., "rect") for q in (12, 15, 20, 30) for s in range(2)]
    if name == "fsk":
        return [dict(fs=2e6, dur=.3, seed=s, tag=(k, h, q), ratio=1.3, signals=[sig(k, snr=q, rs=2e4, h=h)]) for k in ("2fsk", "4fsk", "gfsk") for h in (.35, .5, .7, 1, 2, 4) for q in (12, 18, 25, 35) for s in range(2)]
    if name == "hints":
        return [dict(fs=2e6, dur=.5, seed=s, tag=(k, "packets" if m else "steady", q), ratio=1.5, signals=[make(k, q, **({"on": pulses(.02, .03, .5)} if m else {}))]) for k in KINDS for m in (0, 1) for q in (12, 16, 25, 35) for s in range(2)]
    if name == "am":
        return [dict(fs=2e6, dur=.4, seed=1, tag=(m, q), width=6e3, signals=[sig("am", snr=q, depth=m, audio=1e3)]) for m in (.2, .4, .6, .8, 1.) for q in (10, 15, 20, 30)]
    raise ValueError(name)


SYNTHETIC = ("steady", "width", "miss", "neighbour", "noise", "bursts", "trains", "keyed", "symbols", "fsk", "hints", "am")
REAL = ("fob", "fob weak", "ble", "ble channel", "fm", "empty", "wifi")


def score(name: str, fixes: Fixes = LEGACY):
    """One named set of cases through the Inspector with the given fixes -> table (same samples whatever the fixes)."""
    import pandas as pd
    if name in SYNTHETIC:
        return runs([j | {"fixes": fixes} for j in cases(name)])
    if name in ("fob", "fob weak"):
        ks = key_presses()
        jobs = [dict(path=k["path"], f=k["f"], width=w) for k in ks for w in (6e4, 2e5, 4e5)] if name == "fob" else \
               [dict(path=k["path"], f=k["f"], width=6e4, snr=q) for k in ks[::3] for q in (20, 15, 12, 9, 6, 3)]
        return pd.DataFrame(pmap(key_job, [j | {"fixes": fixes} for j in jobs]))
    if name == "ble":
        jobs = [dict(rec=r, t0=p["t"] - .001, dur=p["ms"] / 1e3 + .002, f=2402e6, width=1.5e6, ms=p["ms"]) for r in ("22-01-25", "22-01-52") for p in ble_packets(r, 1., 1.) if p["who"] == ESP]
        return pd.DataFrame(pmap(real_job, [j | {"fixes": fixes} for j in jobs]))
    if name == "ble channel":
        jobs, w = [dict(rec=r, t0=1. + i, dur=.2, f=2402e6, width=1.5e6) for r in ("22-01-01", "22-01-25", "22-01-52") for i in range(3)], 4
    elif name == "fm":
        P = pmap(pilots_job, [dict(rec=r, t0=2., dur=4.) for r in FM_RECS])
        jobs, w = [dict(rec=r, t0=2. + k, dur=.3, f=f, width=2e5) for r, ps in zip(FM_RECS, P) for f in ps if abs(f - FM_RECS[r]) < 4.4e6 for k in (0, 1.5, 3.)], 6
    elif name == "empty":
        jobs, w = [dict(rec="23-38-21", t0=1 + i, dur=.3, f=316.4e6 + o, width=wd) for i in range(9) for wd in (1e4, 1e5, 1e6) for o in (-3.7e6, -2.3e6, -1.2e6, 1.1e6, 2.4e6, 3.6e6)], 6
    elif name == "wifi":
        jobs, w = [dict(rec=r, t0=.5, dur=.2, f=f, width=17e6) for r, (f, _) in WIFI.items()], 3
    else:
        raise ValueError(name)
    return pd.DataFrame(pmap(real_job, [j | {"fixes": fixes} for j in jobs], w))


# The fixes one after the other, in the order of section 19: each stage keeps the ones before it.
STAGES = {"old": LEGACY, "1 activity first": Fixes(True, False, False, False, False), "2 + neighbours": Fixes(True, True, False, False, False),
          "3 + too narrow": Fixes(True, True, True, False, False), "4 + -26 dB flag": Fixes(True, True, True, True, False), "5 + symbol rates": Fixes()}


def stage(name: str, which: str, refresh: bool = False):
    """score(name) at one stage, kept in data/validation/inspector_fixes/ (delete the folder or refresh=True to compute it again)."""
    import pandas as pd
    from ..paths import DATA_DIR
    p = DATA_DIR / "validation" / "inspector_fixes" / f"{name.replace(' ', '_')}_{list(STAGES).index(which)}.pkl"
    if p.exists() and not refresh:
        return pd.read_pickle(p)
    d = score(name, STAGES[which])
    p.parent.mkdir(parents=True, exist_ok=True)
    d.to_pickle(p)
    return d


if __name__ == "__main__":                    # python -m tayf.dsp.inspect_eval [stage number ...]: compute the stages for notebook 05
    import sys
    for i in map(int, sys.argv[1:] or range(len(STAGES))):
        for n_ in SYNTHETIC + REAL:
            t_ = time.perf_counter()
            print(i, n_, len(stage(n_, list(STAGES)[i])), f"{time.perf_counter() - t_:.0f} s", flush=True)
