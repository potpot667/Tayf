"""Real HackRF: the firmware's own tuning against Tayf's Wi-Fi-free tuning (tayf.sources.hackrf_if).

Leave Live mode in Tayf first (the HackRF can only be opened once).  python scripts/hackrf_if_test.py
For each frequency: noise floor (median) and how much bursts stand above it (loudest 1 % of 0.05 ms
spectra, best 5 MHz), alternating between the tunings because Wi-Fi comes and goes.
"""
import json
import sys
import time

import numpy as np

import tayf  # noqa: F401
from tayf.sources import hackrf_if as h
from tayf.sources.radio import Gains, HackRFRadio

FS, N = 20e6, 1024
r = HackRFRadio()
if not h.redirect.installed:
    sys.exit("redirect not installed: " + h.redirect.error)
r.set_sample_rate(FS)
r.set_gains(Gains(False, 32, 30))
r.start()
buf = np.empty(2 * r.mtu, np.int8)


def grab(f, target, seconds=0.4):
    h.redirect.on, h.redirect.target_if = target is not None, target or h.TARGET_IF
    r.set_frequency(f)
    used, out, got, lost = h.redirect.last, [], 0, 0
    t = time.perf_counter()
    while time.perf_counter() - t < 0.12:                 # settle
        r.read(buf)
    while got < seconds * FS:
        n = r.read(buf)
        lost += n < 0
        if n > 0:
            out.append(buf[:2 * n].copy())
            got += n
    x = np.concatenate(out).astype(np.float32).view(np.complex64) / 128
    x -= x.mean()
    P = np.abs(np.fft.fft(x[:len(x) // N * N].reshape(-1, N) * np.hanning(N).astype(np.float32), axis=1)) ** 2
    P = np.fft.fftshift(P, axes=1) / (N * FS * 0.375)
    return P, used, lost


def measure(P):
    med = np.median(P, 0) / np.log(2)
    rel = (P / med)[:, 52:-52]                            # the outer 1 MHz left out
    k = rel.shape[1] // 256 * 256
    band = rel[:, :k].reshape(len(P), -1, 128).mean(2)    # 2.5 MHz blocks
    return 10 * np.log10(np.median(med[52:-52])), 10 * np.log10(np.percentile(band, 99, axis=0).max()), 100 * (band.max(1) > 2).mean()


out = []
tunings = {"firmware": None, "2590": 2590e6}
for f in [1500e6, 1577.42e6, 1611e6, 1623e6, 4000e6]:
    rows = {k: [] for k in tunings}
    for _ in range(4):
        for k, v in tunings.items():
            P, used, lost = grab(f, v)
            rows[k].append((*measure(P), lost))
    for k, v in rows.items():
        a = np.array(v, float)
        out.append(dict(f_mhz=f / 1e6, tuning=k, floor=a[:, 0].mean(), burst_db=a[:, 1].max(), busy_pct=a[:, 2].mean(), lost=int(a[:, 3].sum())))
        o = out[-1]
        print(f"{o['f_mhz']:8.1f} {k:9s} floor {o['floor']:7.1f} dBFS/Hz  bursts +{o['burst_db']:5.1f} dB  busy {o['busy_pct']:5.1f} %  lost {o['lost']}")

# The same stations in the same places? FM band, new tuning forced on.
h.wifi_leaks = lambda f, fs: True
S = {}
for k, v in tunings.items():
    P, used, _ = grab(98e6, v, 0.5)
    S[k] = 10 * np.log10(P.mean(0))
f = 98 + (np.arange(N) - N // 2) * FS / N / 1e6
for k in list(S)[1:]:
    a, b = S["firmware"] - np.median(S["firmware"]), S[k] - np.median(S[k])
    print("FM", k, "top", sorted(np.round(f[np.argsort(b)[-6:]], 2)), "firmware", sorted(np.round(f[np.argsort(a)[-6:]], 2)),
          "match", round(np.corrcoef(a, b)[0, 1], 3), "mirrored", round(np.corrcoef(a[1:], b[1:][::-1])[0, 1], 3))
r.close()
json.dump(out, open(sys.argv[1], "w")) if len(sys.argv) > 1 else None
