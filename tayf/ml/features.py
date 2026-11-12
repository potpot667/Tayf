"""Modulation features: one extractor for every dataset and for the Signal Inspector.

Input: one channel snippet (complex I/Q centred near 0 Hz, the signal's own channel, as
tayf.ml.spec defines an example) and its sample rate. Output: a dict of FEATURES, all
dimensionless and independent of the absolute level and of the channel oversampling
(sample rate / bandwidth), so synthetic, public and real examples are comparable.

Steps: estimate the noise and the signal's band from the spectrum (FCME, the detector's
method) -> centre the signal and keep only its band -> find when it is on -> measure its
amplitude, frequency/phase, higher-order and spectral statistics while on.

Higher-order statistics are measured as SPECTRAL LINES of x^2, x^4, x^8 (strength of the
strongest line relative to the total), not as plain averages: a residual frequency offset
of a few % of the bandwidth makes x^4 rotate ~100 times per snippet and average to zero,
while its spectral line just moves.

To add a feature: add it to FEATURES (name -> meaning) and compute it in extract().
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy import signal as sps

from ..dsp.detect import fcme, threshold_factor

FEATURES: dict[str, str] = {
    # spectrum
    "snr_est_db": "in-band SNR estimate (signal power while on / noise in its OBW)",
    "spec_flatness": "flatness of the spectrum inside the OBW (1 = flat like noise/OFDM; low = peaked)",
    "carrier_frac": "share of the signal power in its strongest spectral line (AM, OOK, weak-index FM have a carrier)",
    "bw26_over_obw": "-26 dB width over the 99 % width (spectral shape: skirts vs core)",
    "spec_symmetry": "power above the centre minus power below, over the total (0 = symmetric)",
    "spec_peakiness_db": "highest PSD bin over the mean PSD inside the OBW (lines and humps vs flat)",
    # amplitude
    "airtime": "share of the time the signal is on (bursts, packets, OOK pulses)",
    "on_off_db": "level while on over level while off (deep for OOK and packets)",
    "env_cv": "std/mean of |x| while on (0 = constant envelope FM/FSK; ~0.52 noise-like)",
    "env_kurtosis": "kurtosis of |x| while on (peakiness of the envelope)",
    "papr_db": "peak-to-average power while on (99.9th percentile)",
    "sigma_aa": "std of the absolute centred normalised amplitude (classic AM indicator)",
    # frequency / phase
    "if_std_norm": "std of the instantaneous frequency / OBW (FM and FSK move the frequency)",
    "if_kurtosis": "kurtosis of the instantaneous frequency (2-level FSK ~1-1.5; noise-like is high)",
    "if_bimodality": "bimodality coefficient of the inst. frequency (> 0.55 suggests two levels)",
    "if_settled_frac": "share of time the inst. frequency stays put (FSK sits on levels; analog FM keeps moving)",
    "sigma_dp": "std of the direct nonlinear phase (phase information: PSK, FM)",
    "sigma_ap": "std of the absolute nonlinear phase",
    # higher order (spectral lines of x^M)
    "line2_db": "strength of the strongest x^2 spectral line (BPSK and AM/OOK have one)",
    "line4_db": "strength of the strongest x^4 spectral line (QPSK, BPSK)",
    "line8_db": "strength of the strongest x^8 spectral line (8PSK, 16QAM corner points)",
    "c42_norm": "normalised 4th-order cumulant C42 (constellation shape: PSK -1, 16QAM -0.68, noise 0)",
    "env_line_db": "strength of the strongest line in the spectrum of |x|^2 (symbol rate of linear modulations, AM tone)",
}
FEATURE_NAMES = list(FEATURES)
SIGNAL_MIN_DB = 0.0          # mean (signal - noise) / noise over the signal bins, dB
WELCH_SEG = 256


def _line_db(z: np.ndarray) -> float:
    """Strongest spectral line of z over the mean of its spectrum, in dB (Hann window)."""
    Z = np.abs(np.fft.fft(z * np.hanning(len(z)))) ** 2
    return float(10 * np.log10(Z.max() / (Z.mean() + 1e-30) + 1e-30))


def _kurt(v: np.ndarray) -> float:
    v = v - v.mean()
    s2 = np.mean(v ** 2)
    return float(np.mean(v ** 4) / (s2 ** 2 + 1e-30))


def _skew(v: np.ndarray) -> float:
    v = v - v.mean()
    return float(np.mean(v ** 3) / (np.mean(v ** 2) ** 1.5 + 1e-30))


def extract(x: np.ndarray, fs: float) -> dict[str, float]:
    """FEATURES of one channel snippet (any length >= 1024; examples use 4096)."""
    x = np.asarray(x, np.complex128)
    n = len(x)
    # --- spectrum, noise and the signal's band (FCME, like the detector and Inspector)
    nper = WELCH_SEG
    f, p = sps.welch(x, fs, nperseg=nper, return_onesided=False, detrend=False, scaling="density")
    f, p = np.fft.fftshift(f), np.fft.fftshift(p)
    k_eff = max(1.0, 0.95 * (2 * n / nper - 1))
    noise, clean = fcme(p, threshold_factor(1e-3, k_eff), 0.1)
    sig = ~clean
    if sig.sum() >= 2:                     # keep the main connected part(s) near the strongest bin
        lab, nl = ndimage.label(ndimage.binary_closing(sig, np.ones(3)))
        k = int(np.argmax(np.where(sig, p, 0)))
        keep = lab == lab[k] if lab[k] else sig
        sig = keep
    df = f[1] - f[0]
    s = np.where(sig, np.clip(p - noise, 0, None), 0.0)
    total = s.sum()
    # a signal must stand clear of the floor on average (a +-1 dB floor tilt alone pokes a few
    # bins over FCME's threshold): mean excess over its bins >= SIGNAL_MIN_DB
    has_signal = sig.sum() >= 3 and total / (noise * sig.sum()) >= 10 ** (SIGNAL_MIN_DB / 10)
    if has_signal:
        c = np.cumsum(s) / total
        lo, hi = np.interp([0.005, 0.995], c, f)
        obw = max(hi - lo, 2 * df)
        centre = float(np.sum(f * s) / total)
        pk = p[sig].max()
        above = np.flatnonzero(sig & (p >= pk * 10 ** (-26 / 10)))
        bw26 = (above[-1] - above[0] + 1) * df
        band = sig & (np.abs(f - centre) <= obw / 2)
    else:
        obw, centre, bw26 = fs / 4, 0.0, fs / 4
        band = np.abs(f) <= obw / 2
    # --- the signal's band only, centred (FFT mask, cosine edges)
    t = np.arange(n)
    X = np.fft.fft(x * np.exp(-2j * np.pi * centre * t / fs))
    fa = np.abs(np.fft.fftfreq(n, 1 / fs))
    cut = 0.6 * obw
    X *= np.where(fa <= cut, 1.0, np.where(fa < 1.5 * cut, np.cos(np.pi / 2 * (fa - cut) / (0.5 * cut)) ** 2, 0.0))
    y = np.fft.ifft(X)
    # --- on/off: smoothed power vs the noise power in that band
    w = max(4, int(round(2 * fs / max(obw, 1.0))))
    env = ndimage.uniform_filter1d(np.abs(y) ** 2, w, mode="nearest")
    n_band = noise * 2.375 * cut + 1e-30     # noise power through the mask (flat 2*cut + cos^4 edges 0.375*cut)
    on = env > 4 * n_band if has_signal else np.ones(n, bool)
    if on.sum() < 64:
        on = np.ones(n, bool)
    airtime = float(on.mean())
    p_on, p_off = env[on].mean(), (env[~on].mean() if (~on).sum() > 32 else n_band)
    # in-band SNR estimate: power while on (noise removed) over the noise in the OBW
    snr = 10 * np.log10(max(p_on - n_band, 1e-30) / (noise * obw + 1e-30)) if has_signal else -10.0
    # --- amplitude while on
    yo = y[on]
    a = np.abs(yo)
    am = a.mean() + 1e-30
    acn = a / am - 1
    pw = a ** 2
    # --- frequency / phase while on (only where the signal stands above the noise)
    strong = on[1:] & on[:-1]
    inst = np.angle(y[1:] * np.conj(y[:-1])) * fs / (2 * np.pi)
    inst = ndimage.uniform_filter1d(inst, max(2, w // 2), mode="nearest")
    fi = inst[strong] if strong.sum() > 64 else inst
    if_std = float(fi.std())
    spread = np.percentile(fi, 95) - np.percentile(fi, 5) + 1e-9
    dfi = np.abs(np.diff(fi))
    settled = float(np.mean(dfi < 0.02 * spread)) if len(dfi) else 0.0
    ku, sk = _kurt(fi), _skew(fi)
    bimod = (sk ** 2 + 1) / (ku + 1e-9)
    big = a > am                                               # classic: only well-above-average samples
    ph = np.unwrap(np.angle(yo))
    nl = ph - np.polyval(np.polyfit(np.arange(len(ph)), ph, 1), np.arange(len(ph)))
    nl_big = nl[big] if big.sum() > 32 else nl
    sigma_dp = float(np.std(nl_big))
    sigma_ap = float(np.std(np.abs(nl_big)))
    # --- higher order: spectral lines of x^M, cumulant C42 (rotation invariant)
    z = yo / np.sqrt(np.mean(np.abs(yo) ** 2) + 1e-30)
    c20 = np.abs(np.mean(z ** 2))
    c42 = np.mean(np.abs(z) ** 4) - c20 ** 2 - 2.0
    q = np.clip(p[band] - noise, 1e-30, None)
    flat = float(np.exp(np.mean(np.log(q))) / np.mean(q)) if band.sum() >= 4 else 1.0
    kk = int(np.argmax(np.where(band, p, 0)))
    line = np.sum(np.clip(p[max(kk - 2, 0):kk + 3] - noise, 0, None)) * df
    carrier = float(min(1.0, line / (total * df + 1e-30))) if has_signal else 0.0
    upper = np.sum(s[f > centre]); lower = np.sum(s[f < centre])
    e = np.abs(yo) ** 2
    return {
        "snr_est_db": float(np.clip(snr, -10, 50)),
        "spec_flatness": flat,
        "carrier_frac": carrier,
        "bw26_over_obw": float(bw26 / obw),
        "spec_symmetry": float((upper - lower) / (upper + lower + 1e-30)),
        "spec_peakiness_db": float(10 * np.log10(p[band].max() / (p[band].mean() + 1e-30))) if band.any() else 0.0,
        "airtime": airtime,
        "on_off_db": float(10 * np.log10(p_on / (p_off + 1e-30))),
        "env_cv": float(a.std() / am),
        "env_kurtosis": _kurt(a),
        "papr_db": float(10 * np.log10(np.percentile(pw, 99.9) / (pw.mean() + 1e-30))),
        "sigma_aa": float(np.std(np.abs(acn))),
        "if_std_norm": if_std / obw,
        "if_kurtosis": ku,
        "if_bimodality": float(bimod),
        "if_settled_frac": settled,
        "sigma_dp": sigma_dp,
        "sigma_ap": sigma_ap,
        "line2_db": _line_db(z ** 2),
        "line4_db": _line_db(z ** 4),
        "line8_db": _line_db(z ** 8),
        "c42_norm": float(c42),
        "env_line_db": _line_db(e - e.mean()),
    }


def _rows(args):
    xs, fs = args
    return np.array([[d[k] for k in FEATURE_NAMES] for d in (extract(x, f) for x, f in zip(xs, fs))], np.float32)


def extract_many(xs: np.ndarray, fs, workers: int | None = None, chunk: int = 250, progress=None) -> np.ndarray:
    """Feature matrix (n, len(FEATURE_NAMES)); runs in `workers` processes (None = all CPUs, 1 = here)."""
    fs = np.broadcast_to(np.asarray(fs, float), (len(xs),))
    jobs = [(np.asarray(xs[i:i + chunk]), fs[i:i + chunk]) for i in range(0, len(xs), chunk)]
    if workers == 1:
        parts = [_rows(j) for j in jobs]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as ex:
            parts = []
            for i, r in enumerate(ex.map(_rows, jobs)):
                parts.append(r)
                if progress:
                    progress(min((i + 1) * chunk, len(xs)), len(xs))
    return np.concatenate(parts) if parts else np.zeros((0, len(FEATURE_NAMES)), np.float32)
