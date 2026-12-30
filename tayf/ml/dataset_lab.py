"""Prototype of the proposed next dataset (notebook 08). Test code only: production never imports it, no dataset is written.

Idea: imitate the RECORDING, not the training example. simulate() makes a short raw 8-bit capture holding a transmission that
lasts much longer than one window, seen through a channel and a HackRF. process() then runs Tayf's own Inspector and channel
cut on it, exactly as on a real recording. Windows, bandwidth errors and oversampling come out as they do in use."""
from __future__ import annotations

import numpy as np
from scipy import signal as sps

from ..dsp.inspect import inspect
from ..dsp.preprocess import CLASSIFIER_V1, cut
from . import signal_level as sl
from .synth import obw99, rrc, gaussian

RAW = 2 ** 17                                   # samples per simulated capture
FA = 32_000                                     # audio rate
LOUD = dict(median=21e3, sigma=0.35)            # rms frequency swing of an FM station over seconds, from 16 November only


# ------------------------------------------------------------------ programme content
def _env(rng, n, rate, floor):
    """Slow loudness: random levels, `rate` per second, smoothly joined; 0 dB down to `floor` dB."""
    k = max(4, int(n / FA * rate) + 3)
    return 10 ** (np.interp(np.arange(n), np.linspace(0, n, k), rng.uniform(floor, 0, k)) / 20)


def speech(rng, n: int) -> np.ndarray:
    """Syllables (voiced harmonics under moving formants, or hiss) with real pauses between phrases."""
    t = np.arange(n) / FA
    f0 = rng.uniform(85, 230) * (1 + .12 * np.interp(t, np.linspace(0, t[-1], 24), rng.uniform(-1, 1, 24)))
    ph, x = 2 * np.pi * np.cumsum(f0) / FA, np.zeros(n)
    form = [(rng.uniform(300, 800), 120), (rng.uniform(900, 2200), 200), (rng.uniform(2300, 3200), 300)]
    for k in range(1, int(4000 / f0.mean())):
        fk = k * f0.mean()
        x += (sum(np.exp(-.5 * ((fk - c) / w) ** 2) / (1 + i) for i, (c, w) in enumerate(form)) + .02) * np.cos(k * ph + rng.uniform(0, 6.28))
    b, a = sps.butter(2, [2500, 9000], "bandpass", fs=FA)
    hiss = sps.lfilter(b, a, rng.standard_normal(n))
    gate, pos = np.zeros(n), 0
    which = np.zeros(n)
    while pos < n:                                                      # phrase, pause, phrase ...
        for _ in range(rng.integers(3, 12)):
            d = int(rng.uniform(.06, .28) * FA)
            gate[pos:pos + d] = np.hanning(d)[:max(0, n - pos)] ** .5 * rng.uniform(.3, 1); which[pos:pos + d] = rng.random() < .25; pos += d + int(rng.uniform(0, .05) * FA)
        pos += int(rng.uniform(.1, .7) * FA)
    return gate * np.where(which > 0, .35 * hiss / hiss.std(), x / x.std())


def music(rng, n: int) -> np.ndarray:
    """Notes with attack and decay (bass-heavy), drums, and slow loudness changes."""
    t, x = np.arange(n) / FA, np.zeros(n)
    for _ in range(int(n / FA * rng.uniform(3, 9)) + 2):
        a, f0 = rng.uniform(-.5, n / FA), 2 ** rng.uniform(np.log2(50), np.log2(900))
        e = np.where(t > a, np.exp(-(t - a) / rng.uniform(.1, 1.2)), 0) * (1 - np.exp(-np.clip(t - a, 0, None) / .008))
        x += rng.uniform(.3, 1) * e * sum(np.cos(2 * np.pi * k * f0 * t + rng.uniform(0, 6.28)) / k ** rng.uniform(1, 2) for k in range(1, 7) if k * f0 < 14e3)
    b, a_ = sps.butter(1, [60, 12000], "bandpass", fs=FA)
    drum = sps.lfilter(b, a_, rng.standard_normal(n)) * (np.exp(-((t * rng.uniform(1.5, 4)) % 1) * 8))
    return (x / (x.std() + 1e-9) + rng.uniform(.1, .8) * drum / drum.std()) * _env(rng, n, 1.5, -12)


def programme(rng, seconds: float, kind: str) -> np.ndarray:
    """A piece of a 3 s programme; scaled on the whole 3 s (rms 1), so quiet moments stay quiet."""
    n = 3 * FA
    x = speech(rng, n) if kind == "speech" else music(rng, n)
    x = np.tanh(x / x.std() * rng.uniform(.5, 1.2))                       # studio compressor
    x /= x.std()
    m = int(seconds * FA) + 2
    a = rng.integers(0, n - m)
    return x[a:a + m]


def _up(a, n, fs):
    """Audio to n samples at fs."""
    return sps.resample_poly(a, int(round(fs / 1000)), FA // 1000)[:n]


def _shelf(a, tau):
    """Pre-emphasis with time constant tau."""
    f = np.fft.rfftfreq(len(a), 1 / FA)
    return np.fft.irfft(np.fft.rfft(a) * (1 + 2j * np.pi * f * tau), len(a))


# ------------------------------------------------------------------ transmitters: (x at fs, on, fs, width to inspect, params)
def wbfm(rng):
    fs, n = 1.0e6, RAW * 2
    kind = rng.choice(["music", "speech"], p=[.7, .3]); stereo = rng.random() < .85
    a, b = programme(rng, n / fs, kind), programme(rng, n / fs, kind)
    s = rng.uniform(0, .5) if stereo else 0.
    M, S_ = _up(_shelf(a, 50e-6), n, fs), _up(_shelf(b, 50e-6), n, fs)
    t = np.arange(n) / fs
    dev = LOUD["median"] * np.exp(LOUD["sigma"] * rng.standard_normal())
    msg = dev * ((1 - s) * M + s * S_ * np.sin(2 * np.pi * 38e3 * t))
    if stereo:
        msg += 75e3 * rng.uniform(.08, .10) * np.sin(2 * np.pi * 19e3 * t)                              # BS.450: 8-10 %
    if rds := rng.random() < .7:
        bits = np.repeat(rng.choice([-1., 1.], int(n / fs * 2375) + 2), int(np.ceil(fs / 2375)))[:n]
        msg += rng.uniform(1.2e3, 4e3) * sps.lfilter(*sps.butter(2, 2400, fs=fs), bits) * np.sin(2 * np.pi * 57e3 * t)
    msg = 75e3 * np.tanh(msg / 75e3)                                      # limiter
    return np.exp(2j * np.pi * np.cumsum(msg) / fs), np.ones(n, bool), fs, 200e3, dict(kind=str(kind), stereo=stereo, rds=bool(rds), rms_dev=dev)


def nbfm(rng):
    fs, n = 64e3, RAW
    peak = rng.choice([2.5e3, 5e3], p=[.8, .2])
    b, a_ = sps.butter(4, [300, 3000], "bandpass", fs=FA)
    a = sps.lfilter(b, a_, _shelf(programme(rng, n / fs, "speech"), 750e-6)); a /= a.std() + 1e-9
    msg = .85 * peak * np.tanh(rng.uniform(.25, .6) * _up(a, n, fs) + 1e-12)
    if tone := rng.random() < .6:
        msg += .15 * peak * np.sin(2 * np.pi * rng.uniform(67, 254) * np.arange(n) / fs)               # squelch tone
    x, on = np.exp(2j * np.pi * np.cumsum(msg) / fs), _ptt(rng, n, fs)
    return x * on, on, fs, 20e3, dict(peak_dev=float(peak), tone=bool(tone))


def am(rng):
    fs, n = 64e3, RAW
    b, a_ = sps.butter(4, [300, rng.uniform(2500, 3400)], "bandpass", fs=FA)
    a = sps.lfilter(b, a_, programme(rng, n / fs, "speech")); a /= a.std() + 1e-9
    depth = rng.uniform(.4, .95)
    x, on = 1 + depth * np.tanh(rng.uniform(.3, .7) * _up(a, n, fs)), _ptt(rng, n, fs)
    return x * on + 0j, on, fs, 10e3, dict(depth=depth)


def _ptt(rng, n, fs):
    """Push to talk: mostly on for the whole capture, sometimes the key goes down or up inside it."""
    on = np.ones(n, bool)
    if rng.random() < .4:
        k = int(rng.uniform(.1, .6) * n)
        on[:k] = False
        if rng.random() < .5:
            on = on[::-1].copy()
    return on


def ook(rng):
    """Remote controls: pulse width, Manchester or plain bits; frames repeated after a pause."""
    te = np.exp(rng.uniform(np.log(80e-6), np.log(900e-6)))                # shortest pulse
    code = rng.choice(["pwm 1:3", "pwm 1:2", "manchester", "nrz"], p=[.35, .15, .3, .2])
    fs = min(1e6, max(60e3, 80 / te)); n = max(RAW, int(1.2 * fs))
    bits = rng.integers(0, 2, int(rng.choice([24, 32, 40, 64, 66, 128, 160])))
    hi_lo = {"pwm 1:3": [[1, 0, 0, 0], [1, 1, 1, 0]], "pwm 1:2": [[1, 0, 0], [1, 1, 0]], "manchester": [[0, 1], [1, 0]], "nrz": [[0], [1]]}[str(code)]
    frame = np.r_[np.tile([1, 0], rng.integers(0, 12)), np.concatenate([hi_lo[b] for b in bits]), np.zeros(rng.integers(8, 34))]
    k = int(te * fs * len(frame))
    one = frame[np.minimum((np.arange(k) / (te * fs)).astype(int), len(frame) - 1)].astype(float)
    lead = int(.05 * fs)
    env = np.r_[np.zeros(lead), np.tile(one, rng.integers(1, 9))][:n]
    env = np.pad(env, (0, n - len(env)))
    r = max(1, int(np.exp(rng.uniform(np.log(1e-6), np.log(60e-6))) * fs))
    env = np.convolve(env, np.ones(r) / r, "same")
    return env + 0j, env > .5, fs, 60e3 if te > 250e-6 else 200e3, dict(te=te, code=str(code), bits=len(bits))


def ble(rng):
    """Bluetooth-LE-like packets: GFSK, 1 or 2 Mb/s, 80-400 us long, silences between."""
    rate = 1e6; sp = 8; fs, n = rate * sp, RAW * 2
    h = rng.uniform(.42, .68)                                              # spec 0.45-0.55; our ESP32 measured 0.61-0.66
    x, on = np.zeros(n, complex), np.zeros(n, bool)
    pos = int(rng.uniform(.0005, .003) * fs)
    while pos < n:
        nb = int(rng.integers(80, 400))
        bits = np.r_[np.tile([1, 0], 4), rng.integers(0, 2, nb)] * 2. - 1
        f = np.convolve(np.repeat(bits, sp), gaussian(.5, sp), "same")
        s = np.exp(1j * (np.pi * h * np.cumsum(f) / sp + rng.uniform(0, 6.28)))
        m_ = min(len(s), n - pos); x[pos:pos + m_] = s[:m_]; on[pos:pos + m_] = True
        pos += m_ + int(np.exp(rng.uniform(np.log(150e-6), np.log(8e-3))) * fs)
    return x, on, fs, 1.5e6, dict(h=h)


def linear(order):
    def f(rng):
        sp = 10; n = RAW; rate = np.exp(rng.uniform(np.log(5e3), np.log(1e6))); beta = rng.uniform(.15, .5)
        pts = {2: np.array([1, -1.]), 4: np.exp(1j * np.pi / 4 * np.array([1, 3, 5, 7])), 16: (np.array([-3, -1, 1, 3])[:, None] + 1j * np.array([-3, -1, 1, 3])).ravel() / np.sqrt(10)}[order]
        up = np.zeros(n + 160, complex); s = pts[rng.integers(0, order, len(up[::sp]))]; up[::sp] = s
        return sps.fftconvolve(up, rrc(beta, sp), "same")[80:80 + n] * np.sqrt(sp), np.ones(n, bool), rate * sp, 1.5 * rate, dict(rate=rate, beta=beta)
    return f


MAKERS = {"WBFM": wbfm, "NBFM": nbfm, "AM": am, "OOK": ook, "GFSK": ble, "BPSK": linear(2), "QPSK": linear(4), "16QAM": linear(16)}
ECHO_S = {"WBFM": (.1e-6, 5e-6), "GFSK": (20e-9, 150e-9)}                 # rms delay spread; others 50 ns - 1 us


# ------------------------------------------------------------------ channel and receiver
def simulate(label: str, rng, snr_db: float | None = None, neighbours: bool = True, echoes: bool = True) -> dict:
    """One raw capture: complex samples on the 8-bit grid, at the rate fs, the signal near offset f0."""
    x, on, fs, width, par = MAKERS[label](rng)
    n = len(x); t = np.arange(n) / fs; F = np.fft.fftfreq(n, 1 / fs)
    x = x / np.sqrt(np.mean(np.abs(x[on]) ** 2))
    obw = obw99(x if label == "OOK" else x[on], fs)                     # the on-samples of a keyed carrier alone are just a carrier
    snr = rng.uniform(5, 48) if snr_db is None else snr_db
    if echoes and rng.random() < .7:                                      # direct path + 1-5 echoes, exponential delays
        ds = np.exp(rng.uniform(*np.log(ECHO_S.get(label, (50e-9, 1e-6))))); H = np.ones(n, complex); K = 10 ** (rng.uniform(3, 20) / 20)
        k = rng.integers(1, 6); d = rng.exponential(ds, k); g = np.exp(-d / 2 / ds) * (rng.standard_normal(k) + 1j * rng.standard_normal(k)); g /= np.sqrt(np.sum(np.abs(g) ** 2)) * K
        for di, gi in zip(d, g): H += gi * np.exp(-2j * np.pi * F * di)
        x = np.fft.ifft(np.fft.fft(x) * H); par["delay_spread"] = ds
    f0 = rng.uniform(-.12, .12) * fs
    line = np.exp(rng.uniform(np.log(.05), np.log(30)))                   # oscillator linewidth, Hz
    x = x * np.exp(1j * (2 * np.pi * (f0 * t + rng.normal(0, 10) * t ** 2 * 50) + np.cumsum(rng.standard_normal(n)) * np.sqrt(2 * np.pi * line / fs)))
    if neighbours and rng.random() < (.6 if label == "WBFM" else .15):     # a neighbour near the channel's edge
        d = rng.choice([200e3, 300e3, 400e3]) if label == "WBFM" else rng.uniform(1.5, 2.5) * obw
        f1 = f0 + rng.choice([-1, 1]) * d
        if abs(f1) < .5 * fs - .5 * obw:
            z = wbfm(rng)[0] if label == "WBFM" else np.fft.ifft(np.fft.fft(rng.standard_normal(n) + 1j * rng.standard_normal(n)) * (np.abs(F) < .4 * obw))
            x = x + z / np.sqrt(np.mean(np.abs(z) ** 2)) * 10 ** (rng.uniform(-30, 5) / 20) * np.exp(2j * np.pi * f1 * t); par["neighbour"] = float(d)
    x = x + np.sqrt(10 ** (-snr / 10) * fs / obw / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    if rng.random() < .1:
        x = x + np.sqrt(10 ** (-snr / 10)) * 10 ** (rng.uniform(-10, 10) / 20) * np.exp(2j * np.pi * rng.uniform(-.45, .45) * fs * t)
    x = np.fft.ifft(np.fft.fft(x) * 10 ** (rng.uniform(-1, 1) * F / fs / 20))
    x = x + 10 ** (-rng.uniform(34, 45) / 20) * np.conj(x)                 # image, measured at least 34 dB down
    lvl = 10 ** (rng.uniform(-30, -12) / 20) / np.sqrt(np.mean(np.abs(x) ** 2))
    x = x * lvl + .011
    q = (np.clip(np.round(x.real * 128), -128, 127) + 1j * np.clip(np.round(x.imag * 128), -128, 127)) / 128
    return dict(x=q.astype(np.complex64), fs=fs, f0=f0, width=width, obw=obw, snr=snr, on=on, params=par)


def process(c: dict, k: int = 16) -> dict:
    """What Tayf does with a capture: inspect, cut the channel at 4 x the measured bandwidth, choose windows, 22 features."""
    x = c["x"] - np.mean(c["x"])
    q = inspect(x, c["fs"], c["f0"], c["width"])
    if not q.signal_found or q.obw_hz <= 0:
        return dict(found=False)
    f, bw = q.f_center_hz, min(q.obw_hz, c["width"])
    y, rate = cut(x, c["fs"], f, CLASSIFIER_V1, fs_out=min(4 * bw, .95 * c["fs"]))
    w, st, info = sl.burst_windows(y, rate, 64)
    w = w[np.unique(np.linspace(0, len(w) - 1, min(k, len(w))).astype(int))] if len(w) else w
    return dict(found=True, y=y, fs=rate, obw=bw, windows=w, F=sl.window_features(w, rate), mode=info["mode"])


# ------------------------------------------------------------------ measurements of notebook 08 (tables in data/ml/dataset_design)
def _job(j):
    import time
    label, i, kw = j
    t0 = time.perf_counter()
    c = simulate(label, np.random.default_rng([8, list(MAKERS).index(label), i]), **kw)
    t1 = time.perf_counter()
    p = process(c)
    t2 = time.perf_counter()
    base = dict(label=label, cap=f"{label}-{i}", snr=c["snr"], obw_true=c["obw"], make_s=t1 - t0, process_s=t2 - t1, echo="delay_spread" in c["params"], neighbour="neighbour" in c["params"])
    if not p["found"] or not len(p["windows"]):
        return [dict(base, found=False)]
    from .features import FEATURE_NAMES
    return [dict(base, found=True, obw=p["obw"], mode=p["mode"], **dict(zip(FEATURE_NAMES, map(float, f)))) for f in p["F"]]


def captures(per_class: int = 60, workers: int = 8, labels=None):
    import pandas as pd
    from .feature_eval import pmap
    return pd.DataFrame(sum(pmap(_job, [(l, i, {}) for i in range(per_class) for l in (labels or MAKERS)], workers, 2), []))


def separability(a, b, ga, gb, seed: int = 0) -> float:
    """Can a small classifier tell two sets of feature rows apart? AUC, 0.5 = no (what we want), 1 = always. Whole groups (signals) held out."""
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    X, y, g = np.r_[a, b], np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[[f"a{v}" for v in ga], [f"b{v}" for v in gb]]
    p = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(4, shuffle=True, random_state=seed).split(X, y, g):
        p[te] = ExtraTreesClassifier(200, min_samples_leaf=3, class_weight="balanced", random_state=seed, n_jobs=6).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, p))
