"""The Inspector's building blocks for tens of millions of samples: the same maths, in single precision and on all cores (2026-12-28).

Work is split over threads in pieces of CHUNK samples (NumPy and SciPy release the lock while they compute). Runs of a mask are kept as
start / end lists instead of a label per sample."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import fft as sfft
from scipy import ndimage
from scipy import signal as sps

CHUNK = 1 << 18
_POOL = ThreadPoolExecutor(min(8, os.cpu_count() or 1), thread_name_prefix="tayf-dsp")      # leaf work only: never waits for itself


def pieces(fn, n: int, size: int | None = None) -> list:
    """fn(a, b) over [0, n) in pieces."""
    size = size or CHUNK
    if n <= 2 * size:
        return [fn(0, n)]
    return list(_POOL.map(lambda a: fn(a, min(n, a + size)), range(0, n, size)))


def power(z: np.ndarray) -> np.ndarray:
    """|z|^2"""
    out = np.empty(len(z), z.real.dtype)

    def f(a, b):
        r, i = z.real[a:b], z.imag[a:b]
        np.multiply(r, r, out=out[a:b])
        out[a:b] += i * i
    pieces(f, len(z))
    return out


def shift(z: np.ndarray, f_rel: float) -> np.ndarray:
    """z[n] exp(-2 pi j f_rel n) in single precision: the phase of every piece starts from the exact value."""
    n, out = len(z), np.empty(len(z), np.complex64)
    base = np.exp(-2j * np.pi * f_rel * np.arange(min(n, 2 * CHUNK), dtype=np.float64)).astype(np.complex64)

    def f(a, b):
        np.multiply(z[a:b], base[:b - a] * np.complex64(np.exp(-2j * np.pi * ((f_rel * a) % 1.0))), out=out[a:b], casting="same_kind")
    pieces(f, n)
    return out


def phase_steps(z: np.ndarray) -> np.ndarray:
    """angle(z[n + 1] conj(z[n]))"""
    out = np.empty(max(0, len(z) - 1), np.float32)

    def f(a, b):
        q = z[a + 1:b + 1] * np.conj(z[a:b])
        np.arctan2(q.imag, q.real, out=out[a:b], casting="same_kind")
    pieces(f, len(out))
    return out


def mavg(x: np.ndarray, w: int) -> np.ndarray:
    """Centred moving average over w samples (ends: the last value repeated); its sums are kept in double precision."""
    w, n = max(1, int(w)), len(x)
    if x.dtype != np.float32:
        x = np.asarray(x, np.float64)
    out = np.empty(n, x.dtype)

    def f(a, b):
        lo = max(0, a - w)
        out[a:b] = ndimage.uniform_filter1d(x[lo:min(n, b + w)], size=w, mode="nearest")[a - lo:b - lo]
    pieces(f, n, max(CHUNK, 4 * w))
    return out


def runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[start, end) of every run of True."""
    n = len(mask)
    if not n:
        return np.zeros(0, int), np.zeros(0, int)
    d = np.concatenate(pieces(lambda a, b: a + 1 + np.flatnonzero(mask[a + 1:b + 1] != mask[a:b]), n - 1)) if n > 1 else np.zeros(0, int)
    if mask[0]:
        d = np.r_[0, d]
    if mask[-1]:
        d = np.r_[d, n]
    return d[::2], d[1::2]


def paint(n: int, s: np.ndarray, e: np.ndarray, value=None, rest=False) -> np.ndarray:
    """An array of n with `value` (True, or one per run) on the runs and `rest` elsewhere."""
    v = np.ones(len(s), bool) if value is None else np.asarray(value)
    if len(s) < 500:
        out = np.full(n, rest, v.dtype)
        for a, b, q in zip(s, e, v):
            out[a:b] = q
        return out
    edges = np.empty(2 * len(s) + 2, np.int64)
    edges[0], edges[1:-1:2], edges[2:-1:2], edges[-1] = 0, s, e, n
    q = np.full(2 * len(s) + 1, rest, v.dtype)
    q[1::2] = v
    return np.repeat(q, np.diff(edges))


def over_runs(op: np.ufunc, a: np.ndarray, s: np.ndarray, e: np.ndarray, dtype=None) -> np.ndarray:
    """op.reduce(a[s:e]) for every run."""
    if not len(s):
        return np.zeros(0, dtype or a.dtype)
    i = np.column_stack([s, e]).ravel()
    return op.reduceat(a, i[:-1] if i[-1] >= len(a) else i, dtype=dtype)[::2]


def fill_runs(s: np.ndarray, e: np.ndarray, min_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Close the gaps shorter than min_len, then drop the runs shorter than it."""
    if min_len > 1 and len(s):
        k = s[1:] - e[:-1] >= min_len
        s, e = s[np.r_[True, k]], e[np.r_[k, True]]
        k = e - s >= min_len
        s, e = s[k], e[k]
    return s, e


def welch(x: np.ndarray, fs: float, nfft: int) -> tuple[np.ndarray, np.ndarray]:
    """scipy.signal.welch(x, fs, nperseg=nfft, two-sided, no detrending): Hann, half overlapped, density."""
    if len(x) < 2 * nfft:
        return sps.welch(x, fs, nperseg=nfft, return_onesided=False, scaling="density", detrend=False)
    win, hop = sps.get_window("hann", nfft).astype(np.float32), nfft // 2
    m = (len(x) - nfft) // hop + 1
    seg = np.lib.stride_tricks.sliding_window_view(x, nfft)[::hop]

    def f(a, b):
        Z = sfft.fft(seg[a:b] * win, axis=1, overwrite_x=True)
        return (Z.real ** 2 + Z.imag ** 2).sum(0, dtype=np.float64)
    p = np.sum(pieces(f, m, max(1, CHUNK // nfft)), axis=0)
    return np.fft.fftfreq(nfft, 1 / fs), p / (m * fs * float(np.sum(sps.get_window("hann", nfft) ** 2)))


def columns(x: np.ndarray, fs: float, nper: int, step: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """scipy.signal.spectrogram(x, fs, nperseg=nper, noverlap=0, two-sided, psd), computed only for the columns [::step][:count]."""
    win = sps.get_window(("tukey", 0.25), nper)
    st = np.arange(0, len(x) // nper, step)[:count] * nper
    Z = sfft.fft(x[st[:, None] + np.arange(nper)] * win.astype(np.float32), axis=1)
    return np.fft.fftfreq(nper, 1 / fs), (np.abs(Z) ** 2 / (fs * np.sum(win ** 2))).T


def fft(x: np.ndarray, inverse: bool = False) -> np.ndarray:
    """scipy.fft.fft / ifft in single precision. (Splitting a long one into many short ones over all cores was tried: not faster here.)"""
    return (sfft.ifft if inverse else sfft.fft)(np.asarray(x, np.complex64))


def autocorrelation(y: np.ndarray, lags: int) -> np.ndarray:
    """sum over n of y[n + lag] conj(y[n]) for lag = 0 .. lags - 1, from short blocks (overlap-save): the exact sums, no wrap-around."""
    M = 1 << max(16, int(np.ceil(np.log2(4 * lags))))
    B = M - lags

    def f(a, b):
        S = np.zeros(M, np.complex128)
        for i in range(a, b, B):
            S += np.conj(sfft.fft(y[i:i + B], M)) * sfft.fft(y[i:i + M], M)
        return S
    return sfft.ifft(np.sum(pieces(f, len(y), 4 * B), axis=0))[:lags]
