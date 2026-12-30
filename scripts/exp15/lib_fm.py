"""Trial of the 'undo the FM' check (notebook 15, section 7)."""
import numpy as np, tayf
from scipy import fft as sfft
import scipy.fft; from tayf.dsp import fingerprints as fp
def _piece(*a):
    with sfft.set_workers(1): fp.sfft = type('S', (), {k: staticmethod(getattr(scipy.fft, k)) for k in ('prev_fast_len', 'next_fast_len')} | {k: staticmethod(lambda v, workers=None, _f=getattr(scipy.fft, k): _f(v)) for k in ('fft', 'ifft')}); return fp._piece(*a)
def undo(x, fs, off, cut=8e3, half=100e3, rate=256e3, block=2e-3, max_s=1.0):
    rate = min(rate, fs) if x is not None else rate; y, r = _piece(x, fs, off, min(half, rate / 2.2), rate, max_s); n = len(y)
    d = np.angle(y[1:] * np.conj(y[:-1])); D = sfft.rfft(d); f = sfft.rfftfreq(len(d), 1 / r); D[f > cut] = 0; m = sfft.irfft(D, len(d))
    z = y[1:] * np.exp(-1j * np.cumsum(m)); b = max(8, int(block * r)); k = len(z) // b
    if k < 3: return None
    def share(v): v = v[:k * b].reshape(k, b); return float((np.abs(v.mean(1)) ** 2).sum() / (np.abs(v) ** 2).mean(1).sum())
    h = m * r / 2 / np.pi; h = h - np.median(h); e = max(1, len(h) // 50); h = h[e:-e]; A = np.abs(z[:k * b])
    return dict(before=share(y[1:] * np.exp(-1j * np.median(m) * np.arange(len(m)))), after=share(z), swing=float(np.percentile(np.abs(h), 95)), rms=float(h.std()), env=float(A.std() / A.mean()), dur=n / r)
