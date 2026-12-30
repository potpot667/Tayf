"""Feature laboratory (notebook 06, feature engineering validation). EXPERIMENTAL: nothing in production imports it.

stages()   the production extractor (tayf.ml.features.extract, frozen) opened up: every intermediate result
           (spectrum, noise, band, filtered signal, on/off mask, instantaneous frequency). base_features() computes the
           production features from them and is tested to be identical, so what the notebook shows is what the model gets.
candidates() alternative and additional features from the same intermediates. Design rules, each one an answer to a
           weakness measured in the notebook: lags and resolutions in units of 1/OBW (not samples), strengths as
           fractions (not peak over mean, which grows with the length), noise power subtracted from the moments,
           silences kept in place (not cut out: cutting breaks the phase).
waveform() / receive()  controlled synthetic I/Q: the dataset's own generators at any length and channel ratio, then ONE
           receiver effect at a time.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
from scipy import ndimage
from scipy import signal as sps

from ..dsp.detect import fcme, threshold_factor
from . import synth
from .features import FEATURE_NAMES, WELCH_SEG, SIGNAL_MIN_DB, _kurt, _line_db, _skew

EPS = 1e-30


# ------------------------------------------------------------------ the production extractor, opened up
def stages(x: np.ndarray, fs: float, nper: int = WELCH_SEG) -> dict:
    """The intermediate results of features.extract (same operations in the same order)."""
    x = np.asarray(x, np.complex128)
    n = len(x)
    f, p = sps.welch(x, fs, nperseg=nper, return_onesided=False, detrend=False, scaling="density")
    f, p = np.fft.fftshift(f), np.fft.fftshift(p)
    k_eff = max(1.0, 0.95 * (2 * n / nper - 1))
    noise, clean = fcme(p, threshold_factor(1e-3, k_eff), 0.1)
    sig = ~clean
    if sig.sum() >= 2:
        lab, _ = ndimage.label(ndimage.binary_closing(sig, np.ones(3)))
        k = int(np.argmax(np.where(sig, p, 0)))
        sig = lab == lab[k] if lab[k] else sig
    df = f[1] - f[0]
    s = np.where(sig, np.clip(p - noise, 0, None), 0.0)
    total = s.sum()
    has = bool(sig.sum() >= 3 and total / (noise * sig.sum()) >= 10 ** (SIGNAL_MIN_DB / 10))
    if has:
        c = np.cumsum(s) / total
        lo, hi = np.interp([0.005, 0.995], c, f)
        obw = max(hi - lo, 2 * df)
        centre = float(np.sum(f * s) / total)
        above = np.flatnonzero(sig & (p >= p[sig].max() * 10 ** (-26 / 10)))
        bw26 = (above[-1] - above[0] + 1) * df
        band = sig & (np.abs(f - centre) <= obw / 2)
    else:
        obw, centre, bw26 = fs / 4, 0.0, fs / 4
        band = np.abs(f) <= obw / 2
    X = np.fft.fft(x * np.exp(-2j * np.pi * centre * np.arange(n) / fs))
    fa = np.abs(np.fft.fftfreq(n, 1 / fs))
    cut = 0.6 * obw
    X *= np.where(fa <= cut, 1.0, np.where(fa < 1.5 * cut, np.cos(np.pi / 2 * (fa - cut) / (0.5 * cut)) ** 2, 0.0))
    y = np.fft.ifft(X)
    w = max(4, int(round(2 * fs / max(obw, 1.0))))
    env = ndimage.uniform_filter1d(np.abs(y) ** 2, w, mode="nearest")
    n_band = noise * 2.375 * cut + EPS
    on = env > 4 * n_band if has else np.ones(n, bool)
    if on.sum() < 64:
        on = np.ones(n, bool)
    raw = np.angle(y[1:] * np.conj(y[:-1])) * fs / (2 * np.pi)
    inst = ndimage.uniform_filter1d(raw, max(2, w // 2), mode="nearest")
    return dict(x=x, fs=fs, n=n, f=f, p=p, df=df, noise=noise, sig=sig, s=s, total=total, has=has, obw=obw, centre=centre, bw26=bw26,
                band=band, y=y, w=w, env=env, n_band=n_band, on=on, inst=inst, strong=on[1:] & on[:-1])


def base_features(q: dict) -> dict[str, float]:
    """The production features from stages(): identical to features.extract (tests/test_feature_lab.py)."""
    f, p, s, on, y, noise, band, obw, env = (q[k] for k in ("f", "p", "s", "on", "y", "noise", "band", "obw", "env"))
    p_on, p_off = env[on].mean(), (env[~on].mean() if (~on).sum() > 32 else q["n_band"])
    snr = 10 * np.log10(max(p_on - q["n_band"], EPS) / (noise * obw + EPS)) if q["has"] else -10.0
    yo = y[on]
    a = np.abs(yo)
    am = a.mean() + EPS
    pw = a ** 2
    fi = q["inst"][q["strong"]] if q["strong"].sum() > 64 else q["inst"]
    spread = np.percentile(fi, 95) - np.percentile(fi, 5) + 1e-9
    dfi = np.abs(np.diff(fi))
    ku, sk = _kurt(fi), _skew(fi)
    nl = nonlinear_phase(yo)
    big = a > am
    nl_big = nl[big] if big.sum() > 32 else nl
    z = yo / np.sqrt(np.mean(pw) + EPS)
    qq = np.clip(p[band] - noise, EPS, None)
    kk = int(np.argmax(np.where(band, p, 0)))
    line = np.sum(np.clip(p[max(kk - 2, 0):kk + 3] - noise, 0, None)) * q["df"]
    up, dn = np.sum(s[f > q["centre"]]), np.sum(s[f < q["centre"]])
    return {
        "snr_est_db": float(np.clip(snr, -10, 50)),
        "spec_flatness": float(np.exp(np.mean(np.log(qq))) / np.mean(qq)) if band.sum() >= 4 else 1.0,
        "carrier_frac": float(min(1.0, line / (q["total"] * q["df"] + EPS))) if q["has"] else 0.0,
        "bw26_over_obw": float(q["bw26"] / obw), "spec_symmetry": float((up - dn) / (up + dn + EPS)),
        "spec_peakiness_db": float(10 * np.log10(p[band].max() / (p[band].mean() + EPS))) if band.any() else 0.0,
        "airtime": float(on.mean()), "on_off_db": float(10 * np.log10(p_on / (p_off + EPS))),
        "env_cv": float(a.std() / am), "env_kurtosis": _kurt(a), "papr_db": float(10 * np.log10(np.percentile(pw, 99.9) / (pw.mean() + EPS))),
        "sigma_aa": float(np.std(np.abs(a / am - 1))), "if_std_norm": float(fi.std()) / obw, "if_kurtosis": ku,
        "if_bimodality": float((sk ** 2 + 1) / (ku + 1e-9)), "if_settled_frac": float(np.mean(dfi < 0.02 * spread)) if len(dfi) else 0.0,
        "sigma_dp": float(np.std(nl_big)), "sigma_ap": float(np.std(np.abs(nl_big))),
        "line2_db": _line_db(z ** 2), "line4_db": _line_db(z ** 4), "line8_db": _line_db(z ** 8),
        "c42_norm": float(np.mean(np.abs(z) ** 4) - np.abs(np.mean(z ** 2)) ** 2 - 2.0), "env_line_db": _line_db(np.abs(yo) ** 2 - np.mean(np.abs(yo) ** 2))}


def nonlinear_phase(yo: np.ndarray) -> np.ndarray:
    """Unwrapped phase minus its best straight line (= minus the average frequency): what sigma_dp and sigma_ap measure."""
    ph, k = np.unwrap(np.angle(yo)), np.arange(len(yo))
    return ph - np.polyval(np.polyfit(k, ph, 1), k)


# ------------------------------------------------------------------ candidate features
CANDIDATES: dict[str, str] = {
    # replacements: the same idea, measured so that length, channel ratio, offset and noise matter less
    "flat_obw": "spectral flatness with a resolution tied to the bandwidth (OBW/32) instead of 1/256 of the channel",
    "line1_frac": "share of the power in one spectral line, at the finest resolution (carrier: AM, OOK)",
    "m4c": "E|s|^4 / (E|s|^2)^2 with the noise subtracted (1 constant envelope, 1.32 16QAM symbols, 2 noise-like)",
    "c20_line": "|coherent average of s^2| at its best frequency, noise subtracted (1 = BPSK, AM, OOK; 0 = no such symmetry)",
    "c40_line": "|coherent average of s^4| at its best frequency, noise subtracted",
    "c42c": "cumulant C42 with the noise subtracted and |C20| taken at the best frequency (survives an offset)",
    "clk_frac": "symbol clock: relative swing of |s|^2 at its strongest line between 0.3 and 1.3 OBW",
    "settled_obw": "share of time the frequency moves < 10 % of its range within 1/(4 OBW)",
    "sigma_dp_block": "phase wander inside blocks of 64/OBW (instead of the whole window)",
    # additional
    "phase_inc": "typical phase change over 4/OBW (rad), average frequency removed",
    "phase_slope": "how that change grows with the lag, 4/OBW -> 32/OBW (0 bounded, 0.5 random steps, 1 slow drift of the frequency)",
    "fm_p50": "median frequency of the frequency modulation / OBW (audio: low; symbols: high)",
    "fm_p90": "90 % frequency of the frequency modulation / OBW",
    "env_p50": "median frequency of the envelope's variation / OBW",
    "fsk_clk": "symbol clock of frequency keying: strongest line of (frequency deviation)^2 between 0.15 and 1.3 OBW",
    "x2_pair": "second line of s^2 over the first (MSK/GMSK: two equal lines at +-half the symbol rate)",
    "sync_m4": "E|a|^4 / (E|a|^2)^2 at the symbol instants after a blind matched filter (QPSK 1, 16QAM 1.32)",
}
CANDIDATE_NAMES = list(CANDIDATES)


def _line_amp(v: np.ndarray, count: int, fs: float, lo: float, hi: float) -> tuple[float, float, np.ndarray, np.ndarray]:
    """(largest |DFT|/count for lo <= |f| <= hi, its frequency, |DFT|/count, f); zero-padded 2x."""
    nf = 2 * len(v)
    V = np.abs(np.fft.fft(v, nf)) / max(count, 1)
    f = np.fft.fftfreq(nf, 1 / fs)
    m = (np.abs(f) >= lo) & (np.abs(f) <= hi)
    if not m.any():
        return 0.0, 0.0, V, f
    k = np.flatnonzero(m)[np.argmax(V[m])]
    return float(V[k]), float(f[k]), V, f


def _median_freq(v: np.ndarray, fs: float, top: float, qs=(0.5, 0.9)) -> list[float]:
    """Frequencies below which the shares qs of v's power (up to `top` Hz, mean removed) lie."""
    P = np.abs(np.fft.rfft((v - v.mean()) * np.hanning(len(v)))) ** 2
    f = np.fft.rfftfreq(len(v), 1 / fs)
    m = f <= top
    c = np.cumsum(P[m])
    return [float(np.interp(q, c / (c[-1] + EPS), f[m])) for q in qs]


def candidates(q: dict) -> dict[str, float]:
    """CANDIDATES from the intermediates of stages()."""
    fs, y, on, obw, n, noise = q["fs"], q["y"], q["on"], q["obw"], q["n"], q["noise"]
    non = int(on.sum())
    yo = y[on]
    P2, P4 = np.mean(np.abs(yo) ** 2), np.mean(np.abs(yo) ** 4)
    N = min(q["n_band"], 0.9 * P2) if q["has"] else 0.0
    S = P2 - N
    # --- spectrum at a resolution tied to the bandwidth
    nper = int(np.clip(2 ** np.round(np.log2(32 * fs / obw)), 64, n // 4))
    f, p = sps.welch(q["x"], fs, nperseg=nper, return_onesided=False, detrend=False)
    m = np.abs(f - q["centre"]) <= obw / 2
    v = np.clip(p[m] - noise, 1e-3 * noise + EPS, None)
    flat = float(np.exp(np.mean(np.log(v))) / np.mean(v)) if m.sum() >= 4 else 1.0
    yz = np.where(on, y, 0)
    a1, *_ = _line_amp(yz, non, fs, 0, obw)
    # --- moments with the noise taken out, powers of s as coherent averages (silences stay in place)
    m4c = float(np.clip((P4 - 4 * S * N - 2 * N ** 2) / S ** 2, 0, 8))
    c20, f20, V, fv = _line_amp(yz ** 2, non, fs, 0, 0.6 * obw)
    far = (np.abs(fv - f20) > 0.25 * obw) & (np.abs(fv) <= 0.8 * obw)
    pair = float(V[far].max() / (c20 + EPS)) if far.any() else 0.0
    c40, *_ = _line_amp(yz ** 4, non, fs, 0, 0.6 * obw)
    e = np.where(on, np.abs(y) ** 2 - P2, 0)
    clk, fclk, _, _ = _line_amp(e, non, fs, 0.3 * obw, 1.3 * obw)
    # --- phase over lags in units of 1/OBW (both ends and everything between them on)
    ph = np.unwrap(np.angle(y))
    off = np.r_[0, np.cumsum(~on)]

    def dstd(k):
        ok = off[k + 1:] - off[:-k - 1] == 0
        d = (ph[k:] - ph[:-k])[ok[:n - k]]
        return float(d.std()) if len(d) > 32 else np.nan
    k1, k2 = max(1, round(4 * fs / obw)), max(2, round(32 * fs / obw))
    d1, d2 = dstd(k1), dstd(k2)
    slope = float(np.log2((d2 + 1e-6) / (d1 + 1e-6)) / np.log2(k2 / k1)) if np.isfinite(d1 * d2) else 0.5
    L = max(32, round(64 * fs / obw))
    blocks = [nonlinear_phase(y[i:i + L]).std() for i in range(0, n - L + 1, L) if on[i:i + L].all()]
    # --- the frequency modulation itself
    inst, strong = q["inst"], q["strong"]
    fi = inst[strong] if strong.sum() > 64 else inst
    mu = np.median(fi)
    dev = np.where(strong, inst - mu, 0) if strong.sum() > 64 else inst - mu
    p50, p90 = _median_freq(dev, fs, 0.6 * obw)
    e50, = _median_freq(e, fs, 0.6 * obw, (0.5,))
    d2v = dev ** 2 - np.mean(dev[strong] ** 2) if strong.sum() > 64 else dev ** 2 - np.mean(dev ** 2)
    d2v = np.where(strong, d2v, 0) if strong.sum() > 64 else d2v
    fc, *_ = _line_amp(d2v, max(1, int(strong.sum())), fs, 0.15 * obw, 1.3 * obw)
    lag = max(1, round(fs / obw / 4))
    spread = np.percentile(fi, 95) - np.percentile(fi, 5) + 1e-9
    return {"flat_obw": flat, "line1_frac": float(min(1.0, a1 ** 2 / S)), "m4c": m4c, "c20_line": float(min(2.0, c20 / S)),
            "c40_line": float(min(4.0, c40 / S ** 2)), "c42c": float(np.clip(m4c - (c20 / S) ** 2 - 2, -3, 6)), "clk_frac": 2 * clk / S,
            "settled_obw": float(np.mean(np.abs(fi[lag:] - fi[:-lag]) < 0.1 * spread)),
            "sigma_dp_block": float(np.median(blocks)) if blocks else float(nonlinear_phase(yo).std()),
            "phase_inc": d1 if np.isfinite(d1) else 0.0, "phase_slope": slope, "fm_p50": p50 / obw, "fm_p90": p90 / obw, "env_p50": e50 / obw,
            "fsk_clk": 2 * fc / (np.mean(dev[strong] ** 2) + EPS) if strong.sum() > 64 else 0.0, "x2_pair": pair, "sync_m4": sync_m4(q, fclk)}


def sync_m4(q: dict, f_sym: float) -> float:
    """Fourth moment of the samples at the symbol instants. The received spectrum of a linear modulation is the transmit
    pulse's |H|^2, so sqrt(measured spectrum) IS the matched filter: no roll-off needs to be known. The clock line of |s|^2
    gives the rate (f_sym) and, through its phase, the instant of the open eye."""
    y, on, fs, n = q["y"], q["on"], q["fs"], q["n"]
    if f_sym == 0:
        return 2.0
    H = np.sqrt(np.interp(np.fft.fftfreq(n, 1 / fs) + q["centre"], q["f"], np.clip(q["p"] - q["noise"], 0, None), left=0, right=0))
    u = np.fft.ifft(np.fft.fft(y) * H)
    u = u / (np.sqrt(np.mean(np.abs(u) ** 2)) or 1.0)                           # unit level: the ratio below must not depend on the gain
    f_sym = abs(f_sym)
    t = np.arange(n) / fs
    e = np.where(on, np.abs(u) ** 2, 0)
    grid = f_sym + np.linspace(-1, 1, 21) * fs / n / 2                          # refine the clock on the filtered signal
    c = np.exp(-2j * np.pi * grid[:, None] * t[None]) @ (e - e.mean())
    k = int(np.argmax(np.abs(c)))
    t0 = -np.angle(c[k]) / (2 * np.pi * grid[k])                                 # |s|^2 peaks at t0 + m/f_sym
    ts = np.arange(t0 % (1 / grid[k]), (n - 2) / fs, 1 / grid[k])
    i = np.round(ts * fs).astype(int)
    i = i[on[i]]
    if len(i) < 32:
        return 2.0
    ii = ts[np.isin(np.round(ts * fs).astype(int), i)] * fs
    a = np.interp(ii, np.arange(n), u.real) + 1j * np.interp(ii, np.arange(n), u.imag)
    pw = np.abs(a) ** 2
    return float(min(8.0, np.mean(pw ** 2) / (np.mean(pw) ** 2 + EPS)))


ALL_NAMES = FEATURE_NAMES + CANDIDATE_NAMES


def features_all(x: np.ndarray, fs: float) -> np.ndarray:
    """Production features + candidates (ALL_NAMES order) of one window."""
    q = stages(x, fs)
    d = {**base_features(q), **candidates(q)}
    return np.array([d[k] for k in ALL_NAMES], np.float64)


# ------------------------------------------------------------------ controlled synthetic I/Q
def _packets(rng, n: int, min_len: int) -> np.ndarray:
    """The dataset's packet pattern repeated every 4096 samples: a longer window holds more packets, not longer ones."""
    return np.concatenate([_ORIG_PACKETS(rng, 4096, min_len) for _ in range(-(-n // 4096))])[:n]


_ORIG_PACKETS = synth.packets


@contextmanager
def length(n: int):
    """The dataset's generators at another length (they read the module's N)."""
    old = synth.N, synth.packets
    synth.N, synth.packets = n, _packets if n > 4096 else _ORIG_PACKETS
    try:
        yield
    finally:
        synth.N, synth.packets = old


def resample_fft(x: np.ndarray, m: int) -> np.ndarray:
    """x at m samples over the same duration (keep / pad FFT bins; amplitudes unchanged)."""
    n = len(x)
    X, Y, k = np.fft.fft(x), np.zeros(m, complex), min(n, m)
    a, b = (k + 1) // 2, k // 2
    Y[:a], Y[m - b:] = X[:a], X[n - b:]
    return np.fft.ifft(Y) * m / n


def waveform(label: str, seed: int, n: int = 4096, ratio: float = 4.0, bursty: bool | None = None) -> dict:
    """Clean I/Q (unit power while on) of `label` from the dataset's generator: n samples at `ratio` x its 99 % bandwidth."""
    rng = np.random.default_rng(seed)
    synth._FORCE_BURSTY = bursty
    try:
        with length(int(n * 2.2) + 4096):
            c = synth.GENERATORS[label](rng)
    finally:
        synth._FORCE_BURSTY = None
    use = c.on if c.params.get("bursty") and c.on.sum() > 256 else np.ones(len(c.x), bool)
    obw = c.fs / 4 if label == "Noise" else synth.obw99(c.x[use], c.fs)
    m = int(round(len(c.x) * ratio * obw / c.fs))
    x = resample_fft(c.x, m) if label != "Noise" else np.zeros(m, complex)
    on = c.on[np.minimum((np.arange(m) * len(c.on) / m).astype(int), len(c.on) - 1)]
    if m < n:                                     # a very oversampled generator: make it longer
        x, on = np.resize(x, n), np.resize(on, n)
    return dict(label=label, x=x[:n], on=on[:n], fs=ratio * obw, obw=obw, params=c.params)


def receive(w: dict, snr: float = 20.0, seed: int = 0, cfo: float = 0.0, linewidth: float = 0.0, tilt: float = 0.0, spur: float | None = None,
            compress: float = 0.0, image: float | None = None, dc: float | None = None, echo: float | None = None, echo_delay: float = 0.5,
            lsb: float | None = None, gain_db: float = 0.0, neighbour: float | None = None) -> np.ndarray:
    """One receiver effect at a time on a clean waveform. snr: while on, in the 99 % bandwidth. cfo, linewidth: fractions of the
    bandwidth. spur, dc: line level over the noise in the bandwidth (dB). image, echo, neighbour: level relative to the signal
    (dB; echo_delay in 1/OBW, neighbour one bandwidth away). lsb: rms level in steps of an 8-bit converter."""
    x, fs, obw, n = w["x"].copy(), w["fs"], w["obw"], len(w["x"])
    rng = np.random.default_rng(10_000 + seed)
    t = np.arange(n) / fs
    if echo is not None:
        F = np.fft.fftfreq(n, 1 / fs)
        x = x + 10 ** (echo / 20) * np.exp(1j * rng.uniform(0, 2 * np.pi)) * np.fft.ifft(np.fft.fft(x) * np.exp(-2j * np.pi * F * echo_delay / obw))
    pn = np.cumsum(rng.standard_normal(n)) * np.sqrt(2 * np.pi * linewidth * obw / fs)
    x = x * np.exp(1j * (2 * np.pi * cfo * obw * t + pn + rng.uniform(0, 2 * np.pi)))
    if image is not None:
        x = x + 10 ** (image / 20) * np.conj(x)
    if neighbour is not None:
        x = x + 10 ** (neighbour / 20) * resample_fft(rng.standard_normal(max(8, n // int(4 * fs / obw))) * (1 + 0j), n) * np.exp(2j * np.pi * 1.1 * obw * t)
    n_obw = 1.0 if w["label"] == "Noise" else 10 ** (-snr / 10)
    y = x + np.sqrt(n_obw * fs / obw / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    if spur is not None:
        y = y + np.sqrt(n_obw * 10 ** (spur / 10)) * np.exp(2j * np.pi * 0.2 * obw * t)
    if dc is not None:
        y = y + np.sqrt(n_obw * 10 ** (dc / 10))
    if tilt:
        y = np.fft.ifft(np.fft.fft(y) * 10 ** (tilt * np.fft.fftfreq(n) / 20))
    if compress:
        a = np.abs(y)
        lim = np.percentile(a, 99) / 10 ** (compress / 20)
        y = y / (a + EPS) * lim * np.tanh(a / lim)
    if lsb is not None:
        y = y / np.sqrt(np.mean(np.abs(y) ** 2) / 2) * lsb
        y = (np.clip(np.round(y.real), -128, 127) + 1j * np.clip(np.round(y.imag), -128, 127)) / 128
    return y * 10 ** (gain_db / 20)
