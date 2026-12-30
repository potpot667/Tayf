"""Real HackRF: are real signals as strong with Tayf's Wi-Fi-free tuning as with the firmware's? (~25 s)
Leave Live mode first. Also lists the narrow lines near 1.6 GHz under both tunings: a line that exists
under only one of them is made by the receiver."""
import time
import numpy as np
import tayf  # noqa: F401
from tayf.sources import hackrf_if as h
from tayf.sources.radio import Gains, HackRFRadio

FS, N = 20e6, 2048
r = HackRFRadio(); r.set_sample_rate(FS); r.set_gains(Gains(False, 32, 24)); r.start()
buf = np.empty(2 * r.mtu, np.int8)
h.wifi_leaks = lambda f, fs: True


def psd(f, on, s=0.3):
    h.redirect.on = on
    r.set_frequency(f)
    t, out, got = time.perf_counter(), [], 0
    while time.perf_counter() - t < 0.1:
        r.read(buf)
    while got < s * FS:
        n = r.read(buf)
        if n > 0:
            out.append(buf[:2 * n].copy()); got += n
    x = np.concatenate(out).astype(np.float32).view(np.complex64) / 128
    x -= x.mean()
    P = np.abs(np.fft.fft(x[:len(x) // N * N].reshape(-1, N) * np.hanning(N).astype(np.float32), axis=1)) ** 2
    return np.fft.fftshift(P.mean(0)) / (N * FS * 0.375)


ax = (np.arange(N) - N // 2) * FS / N
for f in (98e6, 813.5e6, 935e6):
    A = [np.stack([psd(f, on) for on in (False, True)]) for _ in range(3)]
    P = np.mean(A, 0)[:, 100:-100]
    fl = np.percentile(P, 10, axis=1)
    db = 10 * np.log10(P / fl[:, None])
    sig = db[0] > 10
    print(f"{f/1e6:7.1f} MHz floor {10*np.log10(fl[0]):6.1f} -> {10*np.log10(fl[1]):6.1f}; strongest {db[0].max():5.1f} -> {db[1].max():5.1f} dB over floor;",
          f"signal bins {sig.mean()*100:4.0f} %: change {np.median((db[1]-db[0])[sig]) if sig.any() else float('nan'):+.1f} dB")
for f in (1500e6, 1583.3e6, 1606e6, 1615.14e6, 1700.4e6):
    for on in (False, True):
        P = psd(f, on, 0.4); d = 10 * np.log10(P / np.median(P)); d[np.abs(ax) < 3e4] = 0
        k = [i for i in range(2, N - 2) if d[i] > 12 and d[i] == d[i-2:i+3].max()]
        print(f"LO {f/1e6} {'new' if on else 'old'} lines:", [(round((f + ax[i]) / 1e6, 3), round(float(d[i]))) for i in k][:12])
r.close()
