"""Synthetic examples, one generator per modulation class.

Each generator returns the CLEAN signal at its channel rate (unit power while on), the
sample rate, which samples are "on" (bursts/packets), and every parameter it drew.
make_example() then adds what a real HackRF capture adds, and noise at the requested
in-band SNR (see tayf.ml.spec):

Receiver effects (from our receiver characterization, notebook 02, and the real tests):
  - residual frequency offset (the Inspector centres on the measured centre: a few % of OBW)
  - phase noise (oscillator: Wiener process, 1-200 Hz linewidth)
  - gain ripple across the channel, within +-1 dB (measured span flatness)
  - a HackRF spur line inside the channel in ~10 % of groups (seen at 2440, 5214, 5227 MHz)
  - mild overload compression in ~5 % of groups (a strong transmitter next to the antenna)
Left out, on purpose: the I/Q-imbalance image (measured >= 34 dB down, and with offset
tuning it falls outside the channel) and the DC spike (also outside the channel).

All randomness comes from numpy Generators seeded by the caller: same seed, same example.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import signal as sps

from .spec import CHANNEL_OVERSAMPLE, SNIPPET_LEN

GENERATORS: dict[str, Callable] = {}


def generator(name: str):
    def deco(fn):
        GENERATORS[name] = fn
        return fn
    return deco


@dataclass
class Clean:
    x: np.ndarray            # complex, unit power while on
    fs: float
    on: np.ndarray           # bool: transmitting
    params: dict


# ------------------------------------------------------------------ helpers
def obw99(x: np.ndarray, fs: float) -> float:
    """99 % occupied bandwidth (Hz) of x (Welch PSD, 0.5 % cut on each side)."""
    nper = min(1024, max(64, len(x) // 8))
    f, p = sps.welch(x, fs, nperseg=nper, return_onesided=False, detrend=False)
    f, p = np.fft.fftshift(f), np.fft.fftshift(p)
    c = np.cumsum(p) / np.sum(p)
    lo, hi = np.interp([0.005, 0.995], c, f)
    return float(hi - lo)


def rrc(beta: float, sps_: int, span: int = 8) -> np.ndarray:
    t = np.arange(-span * sps_, span * sps_ + 1) / sps_
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[i] = 1 + beta * (4 / np.pi - 1)
        elif beta and abs(abs(4 * beta * ti) - 1) < 1e-9:
            h[i] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta)) + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            h[i] = (np.sin(np.pi * ti * (1 - beta)) + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta))) / \
                   (np.pi * ti * (1 - (4 * beta * ti) ** 2))
    return h / np.sqrt(np.sum(h ** 2))


def gaussian(bt: float, sps_: int, span: int = 4) -> np.ndarray:
    t = np.arange(-span * sps_, span * sps_ + 1) / sps_
    h = np.exp(-2 * (np.pi * bt * t) ** 2 / np.log(2))
    return h / h.sum()


def audio(rng, n: int, fs: float, fmax: float) -> np.ndarray:
    """Speech/music-like audio, peak 1: a few tones plus band-limited noise (fmax)."""
    t = np.arange(n) / fs
    a = np.zeros(n)
    for _ in range(rng.integers(1, 4)):
        a += rng.uniform(0.3, 1.0) * np.sin(2 * np.pi * rng.uniform(200, fmax) * t + rng.uniform(0, 2 * np.pi))
    noise = rng.standard_normal(n)
    b, aa = sps.butter(4, min(0.99, fmax / (fs / 2)))
    a += rng.uniform(0.0, 1.5) * sps.lfilter(b, aa, noise)
    return a / (np.max(np.abs(a)) + 1e-12)


def packets(rng, n: int, min_len: int) -> np.ndarray:
    """On/off mask of packets with gaps (at least one packet), short raised-cosine edges later."""
    on = np.zeros(n, bool)
    pos = int(rng.uniform(0, 0.2) * n)
    while pos < n:
        length = max(min_len, int(rng.uniform(0.1, 0.5) * n))
        on[pos:pos + length] = True
        pos += length + max(min_len // 2, int(rng.uniform(0.05, 0.3) * n))
    if not on.any():
        on[: n // 2] = True
    return on


def _ratio(rng) -> float:
    """fs_channel / OBW for this example (inside spec.CHANNEL_OVERSAMPLE, with margin)."""
    return rng.uniform(3.5, 5.5)


def _unit(x: np.ndarray, on: np.ndarray) -> np.ndarray:
    p = np.mean(np.abs(x[on]) ** 2) if on.any() else 1.0
    return x / np.sqrt(p + 1e-30)


def _fit(x: np.ndarray, n: int, rng) -> np.ndarray:
    """A random window of exactly n samples (generators make a little extra)."""
    if len(x) <= n:
        return np.pad(x, (0, n - len(x)))
    a = rng.integers(0, len(x) - n)
    return x[a:a + n]


_FORCE_BURSTY: bool | None = None     # set by make_example(force_bursty=...) for counterfactual tests


def _bursty(x: np.ndarray, rng, p: float, min_len: int) -> tuple[np.ndarray, np.ndarray, bool]:
    n = len(x)
    u = rng.random()
    if _FORCE_BURSTY is not None:
        p = 1.0 if _FORCE_BURSTY else 0.0
    if u >= p:
        return x, np.ones(n, bool), False
    on = packets(rng, n, min_len)
    ramp = max(2, min_len // 20)
    w = np.convolve(on.astype(float), np.hanning(2 * ramp + 1) / np.hanning(2 * ramp + 1).sum(), mode="same")
    return x * w, on, True


# ------------------------------------------------------------------ generators
N = SNIPPET_LEN


@generator("Noise")
def _noise(rng) -> Clean:
    fs = rng.uniform(20e3, 5e6)
    return Clean(np.zeros(N, complex), fs, np.zeros(N, bool), {"obw_nominal_hz": fs / 4})


@generator("AM")
def _am(rng) -> Clean:
    fmax, m = rng.uniform(2.5e3, 5e3), rng.uniform(0.3, 0.95)
    fs = _ratio(rng) * 2 * fmax
    a = audio(rng, N, fs, fmax)
    x = (1 + m * a).astype(complex)
    return Clean(_unit(x, np.ones(N, bool)), fs, np.ones(N, bool), {"audio_max_hz": fmax, "depth": m})


def _fm(rng, dev_range, fmax) -> Clean:
    dev = rng.uniform(*dev_range)
    fs = _ratio(rng) * 2 * (dev + fmax) * 0.8          # Carson's rule overestimates the 99 % OBW a little
    a = audio(rng, N, fs, fmax)
    x = np.exp(1j * 2 * np.pi * dev * np.cumsum(a) / fs)
    return Clean(x, fs, np.ones(N, bool), {"deviation_hz": dev, "audio_max_hz": fmax})


@generator("WBFM")
def _wbfm(rng) -> Clean:
    return _fm(rng, (40e3, 75e3), 15e3)


@generator("NBFM")
def _nbfm(rng) -> Clean:
    return _fm(rng, (1.5e3, 5e3), 3e3)


@generator("OOK")
def _ook(rng) -> Clean:
    rate = rng.uniform(500, 10e3)
    coding = rng.choice(["NRZ", "Manchester", "PWM"])
    sps_ = int(rng.integers(8, 24))                      # samples per bit
    fs = rate * sps_
    nbits = N // sps_ + 4
    bits = rng.integers(0, 2, nbits)
    t = (np.arange(nbits * sps_) % sps_) / sps_
    b = np.repeat(bits, sps_)
    if coding == "NRZ":
        env = b.astype(float)
    elif coding == "Manchester":
        env = np.where(t < 0.5, b, 1 - b).astype(float)
    else:                                                 # PWM: 1 = long pulse, 0 = short pulse
        env = (t < np.where(b == 1, 0.66, 0.33)).astype(float)
    # frames: groups of bits separated by silences (a key fob repeats its frame)
    frame_bits = int(rng.integers(20, 120))
    gap_bits = int(rng.integers(2, 12))
    period = (frame_bits + gap_bits) * sps_
    idx = np.arange(len(env)) % period
    env *= idx < frame_bits * sps_
    rise = max(1, int(sps_ * rng.uniform(0.05, 0.2)))     # transmitter rise/fall time
    env = np.convolve(env, np.ones(rise) / rise, mode="same")
    env, on = _fit(env, N, rng), None
    on = env > 0.5
    x = env.astype(complex)
    return Clean(_unit(x, on), fs, on, {"bit_rate": rate, "coding": str(coding), "samples_per_bit": sps_,
                                         "frame_bits": frame_bits, "gap_bits": gap_bits})


def _cpfsk(rng, rate, h, sps_, bt=None) -> np.ndarray:
    nsym = N // sps_ + 16
    sym = rng.choice([-1.0, 1.0], nsym)
    f = np.repeat(sym, sps_)
    if bt is not None:
        f = np.convolve(f, gaussian(bt, sps_), mode="same")
    phase = np.pi * h * np.cumsum(f) / sps_
    return np.exp(1j * phase)


@generator("2FSK")
def _fsk2(rng) -> Clean:
    rate, h = rng.uniform(1e3, 50e3), rng.uniform(0.8, 2.0)
    sps_ = max(4, int(round(_ratio(rng) * (h + 2) * 0.6)))
    x = _fit(_cpfsk(rng, rate, h, sps_), N, rng)
    x, on, burst = _bursty(x, rng, 0.4, 20 * sps_)
    return Clean(_unit(x, on), rate * sps_, on, {"symbol_rate": rate, "h": h, "samples_per_symbol": sps_, "bursty": burst})


@generator("GFSK")
def _gfsk(rng) -> Clean:
    rate, h = rng.uniform(50e3, 1e6), rng.uniform(0.3, 0.6)
    sps_ = max(4, int(round(_ratio(rng) * (1 + h) * 0.9)))
    x = _fit(_cpfsk(rng, rate, h, sps_, bt=0.5), N, rng)
    x, on, burst = _bursty(x, rng, 0.6, 20 * sps_)
    return Clean(_unit(x, on), rate * sps_, on, {"symbol_rate": rate, "h": h, "bt": 0.5, "samples_per_symbol": sps_, "bursty": burst})


@generator("GMSK")
def _gmsk(rng) -> Clean:
    rate = rng.uniform(10e3, 300e3)
    sps_ = max(4, int(round(_ratio(rng) * 1.0)))
    x = _fit(_cpfsk(rng, rate, 0.5, sps_, bt=0.3), N, rng)
    x, on, burst = _bursty(x, rng, 0.3, 20 * sps_)
    return Clean(_unit(x, on), rate * sps_, on, {"symbol_rate": rate, "h": 0.5, "bt": 0.3, "samples_per_symbol": sps_, "bursty": burst})


def _linear(rng, points: np.ndarray, name: str) -> Clean:
    rate, beta = rng.uniform(10e3, 1e6), rng.uniform(0.2, 0.5)
    sps_ = max(4, int(round(_ratio(rng) * (1 + beta))))
    nsym = N // sps_ + 32
    sym = points[rng.integers(0, len(points), nsym)]
    up = np.zeros(nsym * sps_, complex)
    up[::sps_] = sym
    x = np.convolve(up, rrc(beta, sps_), mode="same")
    x = _fit(x, N, rng)
    x, on, burst = _bursty(x, rng, 0.3, 20 * sps_)
    return Clean(_unit(x, on), rate * sps_, on, {"symbol_rate": rate, "rolloff": beta, "samples_per_symbol": sps_, "bursty": burst})


@generator("BPSK")
def _bpsk(rng) -> Clean:
    return _linear(rng, np.array([1, -1], complex), "BPSK")


@generator("QPSK")
def _qpsk(rng) -> Clean:
    return _linear(rng, np.exp(1j * (np.pi / 4 + np.pi / 2 * np.arange(4))), "QPSK")


@generator("16QAM")
def _qam16(rng) -> Clean:
    g = np.array([-3, -1, 1, 3])
    return _linear(rng, (g[:, None] + 1j * g[None, :]).ravel() / np.sqrt(10), "16QAM")


@generator("OFDM")
def _ofdm(rng) -> Clean:
    nfft = int(rng.choice([64, 128, 256]))
    used_frac, cp = rng.uniform(0.6, 0.85), float(rng.choice([1 / 4, 1 / 8, 1 / 16]))
    os_ = 3                                               # channel = 3x the OFDM band
    spacing = rng.uniform(10e3, 312.5e3)
    fs = nfft * os_ * spacing
    m = nfft * os_
    half = int(used_frac * nfft / 2)
    bins = np.r_[np.arange(1, half + 1), np.arange(m - half, m)]   # no DC subcarrier (like Wi-Fi)
    qam = rng.random() < 0.5
    ncp = int(cp * m)
    nsym = N // (m + ncp) + 2
    pts = (np.array([-3, -1, 1, 3])[:, None] + 1j * np.array([-3, -1, 1, 3])[None, :]).ravel() / np.sqrt(10) if qam \
        else np.exp(1j * (np.pi / 4 + np.pi / 2 * np.arange(4)))
    X = np.zeros((nsym, m), complex)
    X[:, bins] = pts[rng.integers(0, len(pts), (nsym, len(bins)))]
    s = np.fft.ifft(X, axis=1)
    x = np.hstack([s[:, -ncp:], s]).ravel()
    x = _fit(x, N, rng)
    x, on, burst = _bursty(x, rng, 0.6, m + ncp)
    return Clean(_unit(x, on), fs, on, {"nfft": nfft, "used_subcarriers": 2 * half, "cp": cp, "subcarrier_spacing_hz": spacing,
                                         "subcarrier_mod": "16QAM" if qam else "QPSK", "bursty": burst})


# ------------------------------------------------------------------ receiver + noise
def group_impairments(rng) -> dict:
    """Receiver conditions shared by a group (a stand-in recording session)."""
    return {"tilt_db": float(rng.uniform(-1, 1)), "linewidth_hz": float(rng.uniform(1, 200)),
            "spur": bool(rng.random() < 0.10), "spur_rel_db": float(rng.uniform(-10, 10)),
            "compression": bool(rng.random() < 0.05), "compression_db": float(rng.uniform(0.5, 3))}


def make_example(label: str, rng, snr_db: float | None = None, imp: dict | None = None,
                 force_bursty: bool | None = None):
    """(I/Q complex64 of SNIPPET_LEN, metadata dict) for one example of `label`.

    force_bursty (counterfactual tests, not the training set): True = every signal comes in
    packets/bursts (analog AM/FM too, like push-to-talk keying), False = every packet-capable
    signal is continuous. OOK keeps its on/off keying (that IS its modulation); Noise is unchanged."""
    global _FORCE_BURSTY
    _FORCE_BURSTY = force_bursty
    try:
        c = GENERATORS[label](rng)
    finally:
        _FORCE_BURSTY = None
    if force_bursty and label in ("AM", "WBFM", "NBFM"):
        x_, on_, _ = _bursty(c.x, rng, 1.0, SNIPPET_LEN // 16)
        c = Clean(_unit(x_, on_), c.fs, on_, {**c.params, "bursty": True})
    x, fs, on = c.x.astype(complex), c.fs, c.on
    imp = dict(imp or group_impairments(rng))
    noise_only = label == "Noise"
    # OBW: packet signals over their packets only; on/off keying over everything (the
    # switching IS its modulation: while on it is just a carrier)
    use = on if c.params.get("bursty") and on.sum() > 256 else np.ones(len(x), bool)
    obw = c.params["obw_nominal_hz"] if noise_only else obw99(x[use], fs)
    if not noise_only and fs / obw < CHANNEL_OVERSAMPLE[0]:
        # too little channel around the signal: upsample (the OBW stays, the channel widens)
        L = int(np.ceil(4.5 * obw / fs))
        x = sps.resample_poly(x, L, 1)[:len(x)]
        on = np.repeat(on, L)[:len(x)]
        fs *= L
        c.params["upsampled"] = L
    if snr_db is None and not noise_only:
        snr_db = float(rng.uniform(-5, 30))
    n = len(x)
    t = np.arange(n) / fs
    # residual frequency offset + phase noise (oscillator)
    cfo = float(rng.uniform(-0.03, 0.03) * obw)
    pn = np.cumsum(rng.standard_normal(n)) * np.sqrt(2 * np.pi * imp["linewidth_hz"] / fs)
    x = x * np.exp(1j * (2 * np.pi * cfo * t + pn + rng.uniform(0, 2 * np.pi)))
    # noise: N_obw = P_on / SNR over the OBW  ->  total over the channel = N_obw * fs / obw
    n_obw = 1.0 if noise_only else 10 ** (-snr_db / 10)
    sigma2 = n_obw * fs / obw
    y = x + np.sqrt(sigma2 / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    # a receiver spur (a steady line) somewhere in the channel
    if imp["spur"]:
        f_sp = rng.uniform(-0.45, 0.45) * fs
        y = y + np.sqrt(n_obw * 10 ** (imp["spur_rel_db"] / 10)) * np.exp(1j * 2 * np.pi * f_sp * t)
        imp["spur_hz"] = float(f_sp)
    # gain ripple across the channel (+-1 dB tilt)
    Y = np.fft.fft(y)
    fr = np.fft.fftfreq(n, 1 / fs) / (fs / 2)
    y = np.fft.ifft(Y * 10 ** (imp["tilt_db"] * fr / 2 / 20))
    # overload compression (soft limit near the peaks)
    if imp["compression"]:
        a = np.abs(y)
        lim = np.percentile(a, 99) / 10 ** (imp["compression_db"] / 20)
        y = y / (a + 1e-30) * lim * np.tanh(a / lim)
    level_dbfs = float(rng.uniform(-60, -20))
    meta = {"label": label, "fs_hz": float(fs), "n": n, "snr_db": None if noise_only else round(float(snr_db), 2),
            "obw_hz": round(float(obw), 1), "level_dbfs": round(level_dbfs, 1),
            "airtime": round(float(on.mean()), 3) if not noise_only else 0.0,
            "params": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in c.params.items()},
            "impairments": {**imp, "cfo_hz": round(cfo, 1)}}
    return y.astype(np.complex64), meta
