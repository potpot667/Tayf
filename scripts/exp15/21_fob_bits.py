"""Research: can the key fob's presses be read as bits? Pulse and gap lengths of the saved captures."""
import glob, json, numpy as np, tayf
from scipy import ndimage
for p in sorted(glob.glob("data/sessions/*/captures/*obs0[5-7][0-9]*.sigmf-data"))[::3]:
    m = json.load(open(p.replace("-data", "-meta"), encoding="utf8")); fs = m["global"]["core:sample_rate"]; x = np.fromfile(p, "<c8"); X = np.fft.fft(x); f = np.fft.fftfreq(len(x), 1 / fs); c = f[np.abs(X).argmax()]; X[np.abs(f - c) > 15e3] = 0; a = ndimage.uniform_filter1d(np.abs(np.fft.ifft(X)), max(1, int(4e-5 * fs)))
    on = a > np.percentile(a, 98) / 2; e = np.flatnonzero(np.diff(on.astype(int))) / fs * 1e3; e = e[1:] if on[0] else e; e = e[:len(e) // 2 * 2]; w, g = e[1::2] - e[::2], e[2::2] - e[1:-1:2]; ok = w > .1
    h = lambda v: " ".join(f"{k/10:.1f}ms:{n}" for k, n in zip(*np.unique(np.round(v * 10), return_counts=True)) if n >= max(3, .02 * len(v)))
    sym = "".join("S" if q < .55 else "M" if q < .9 else "L" for q in w[:60]); print(p[-40:-11], "pulses", len(w), "| ON", h(w), "| OFF", h(g), "|", sym)
