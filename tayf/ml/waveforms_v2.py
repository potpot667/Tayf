"""Transmitters of dataset V2 (experiment 12.2): one maker per class, each imitating equipment that exists. Test code: production never imports it.

make(label, seed) -> dict(x, fs, on, obw, params): several windows' worth of clean I/Q, unit power while on. The same seed gives the same transmission in
V2a, V2b and V2c. WBFM is V1's station, unchanged.

Sources (looked up 27 Dec 2026; "recalled" = from memory, not checked again):
  meters    wireless M-Bus: 32.768 kcps Manchester and 100 kcps, both +/-50 kHz (Analog Devices AN-0987)
  Bluetooth LE index 0.45-0.55, BT 0.5, 1 and 2 Mb/s (Silicon Labs, Keysight); our ESP32 measured 0.61-0.66; classic 0.28-0.35 recalled
  AIS       9.6 kb/s, BT 0.4, index 0.5 (ITU-R M.1371); GSM 270.833 kb/s, BT 0.3, 577 us slots recalled
  DAB       1536 carriers, 1 kHz, guard 246 us of 1.246 ms; LTE 15 kHz, 72 / 180 carriers (1.4 / 3 MHz)
  airband   audio 350-2500 Hz at 8.33 kHz and 300-3400 Hz at 25 kHz spacing, depth 85 % and more
  remotes   66-bit KeeLoq words (Microchip HCS301); pulse times 80-900 us and 1:3 / 1:2 codes recalled; our fob: 0.77 ms pulses every 1.415 ms
Everything else (mix of kinds, packet lengths, amplifier back-off) is an assumption, kept wide on purpose.
No signal is wider than 2.1 MHz: above that a channel of 4 x its width cannot avoid the HackRF's own frequency at 20 MS/s, and the app refuses."""
from __future__ import annotations

import zlib

import numpy as np
from scipy import signal as sps

from . import dataset_v1 as v1, dataset_v1b as v1b
from .synth import gaussian, obw99, rrc

N0 = 2 ** 17                                        # samples per digital transmission, at 8-12 samples per bandwidth: about 12 windows
MAX_OBW = 2.1e6
lu = lambda rng, a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))


# ------------------------------------------------------------------ shared parts
def bursts(rng, n: int, unit: float, p: float = .55, lengths=(60, 4000)):
    """On/off mask: continuous, or packets of lengths[0]..lengths[1] units (symbols) with silences. The same mixture for every digital class."""
    if rng.random() >= p:
        return np.ones(n, bool), False
    on, L, G = np.zeros(n, bool), lu(rng, *lengths) * unit, lu(rng, .15, 4)
    pos = int(rng.uniform(0, .5) * L)
    while pos < n:
        k = max(int(40 * unit), int(L * (1 if rng.random() < .6 else rng.uniform(.3, 1)))); on[pos:pos + k] = True
        pos += k + max(int(20 * unit), int(L * G * rng.uniform(.5, 1.5)))
    return (on, not on.all()) if on.any() else (np.ones(n, bool), False)


def ramp(on, w: int):
    """Smooth switching over w samples."""
    if on.all():
        return 1.
    h = np.hanning(2 * max(2, w) + 1); return sps.fftconvolve(on.astype(float), h / h.sum(), "same").clip(0, 1)


def bits(rng, n: int, on, sp: int):
    """Random +/-1 symbols; every packet starts with an alternating preamble."""
    b = rng.choice([-1., 1.], n)
    for s in np.flatnonzero(np.diff(np.r_[0, on.astype(np.int8)]) == 1):
        k = int(rng.integers(8, 48)); a = s // sp; b[a:a + k] = np.resize([1., -1.], len(b[a:a + k]))
    return b


def amplifier(rng, x, p=.5):
    """Power amplifier (Rapp model): rounds the envelope's peaks. Constant-envelope signals do not feel it."""
    if rng.random() > p:
        return x, None
    back, s = rng.uniform(3, 10), rng.uniform(1.5, 3); a = np.abs(x); top = np.sqrt(np.mean(a[a > 0] ** 2)) * 10 ** (back / 20)
    return x / (1 + (a / top) ** (2 * s)) ** (1 / (2 * s)), back


def out(x, fs, on, bursty, keyed=False, **par):
    x = np.asarray(x, complex) / np.sqrt(np.mean(np.abs(x[on]) ** 2) + 1e-30)
    return dict(x=x, fs=float(fs), on=on, obw=obw99(x if keyed or not bursty else x[on], fs), params=dict(par, bursty=bool(bursty)))


# ------------------------------------------------------------------ analogue voice
def am(rng):
    """Airband voice (70 %), short-wave style programme (20 %), a test tone (10 %)."""
    n = int(v1.SECONDS * v1.FA); t = np.arange(n) / v1.FA; kind = str(rng.choice(["voice", "programme", "tone"], p=[.7, .2, .1]))
    noise = v1._rms(v1._band(rng.standard_normal(n), 100, rng.uniform(600, 4000)))
    if kind == "voice":
        lo, hi = rng.uniform(250, 400), rng.choice([2500, 3400]) * rng.uniform(.95, 1.1); a = v1._speech(rng, n) + noise * 10 ** (rng.uniform(-35, -6) / 20); depth = rng.uniform(.6, .98); drive = rng.uniform(-6, 10)
    elif kind == "programme":
        lo, hi = rng.uniform(50, 120), rng.uniform(3500, 5000); a = v1._music(rng, n)[0] + (v1._speech(rng, n) if rng.random() < .5 else 0); depth = rng.uniform(.5, .98); drive = rng.uniform(-9, 3)
    else:
        lo, hi = 50, 5000; a = np.sqrt(2) * np.sin(2 * np.pi * rng.uniform(300, 3000) * t) + noise * 10 ** (rng.uniform(-50, -25) / 20); depth = rng.uniform(.3, .95); drive = rng.uniform(-9, 0)
    a = v1b._filt(v1._rms(v1b._filt(v1._rms(a), lo, hi)) * 10 ** (drive / 20), lo, hi)
    a = v1b._filt(a / (1 + np.abs(a) ** 6) ** (1 / 6), lo * .8, hi); a = sps.resample_poly(a / np.abs(a).max(), 2, 1); fs = 2 * v1.FA
    on, b = key(rng, len(a), fs); x = (1 + depth * a) * ramp(on, int(.004 * fs))
    return out(x, fs, on, b, kind=kind, depth=float(depth), audio_top_hz=float(hi), drive_db=float(drive))


def key(rng, n, fs):
    """Push to talk: in 25 % of the captures the key goes down or up inside it, or there are short overs."""
    on = np.ones(n, bool)
    if rng.random() >= .25:
        return on, False
    pos = int(rng.uniform(.0, .8) * fs); on[:] = False
    while pos < n:
        k = int(rng.uniform(.5, 3) * fs); on[pos:pos + k] = True; pos += k + int(rng.uniform(.3, 1.2) * fs)
    return on, not on.all()


def nbfm(rng, broad: float = .5):
    """Handheld radio of notebook 11; in `broad` of the cases a plainer one: no pre-emphasis, any swing from 1.5 to 5 kHz, voice, tones or programme."""
    if rng.random() >= broad:
        x, fs, p = v1b.handheld(rng); on, b = key(rng, len(x), fs); return out(x * ramp(on, int(.004 * fs)), fs, on, b, style="handheld", **{k: v for k, v in p.items() if k != "station_obw_hz"})
    n = int(v1.SECONDS * v1.FA); t = np.arange(n) / v1.FA; kind = str(rng.choice(["voice", "tones", "programme"], p=[.55, .3, .15])); hi = rng.uniform(2.5e3, 3.5e3)
    if kind == "voice":
        a = v1._speech(rng, n) + v1._rms(v1._band(rng.standard_normal(n), 100, 3e3)) * 10 ** (rng.uniform(-30, -8) / 20)
    elif kind == "tones":
        a = sum(rng.uniform(.3, 1) * np.sin(2 * np.pi * rng.uniform(200, hi) * t + rng.uniform(0, 6.28)) for _ in range(rng.integers(1, 4))) + v1._rms(v1b._filt(rng.standard_normal(n), 100, hi)) * rng.uniform(0, .6)
    else:
        a = v1._music(rng, n)[0]
    a = v1._rms(v1b._filt(a, rng.uniform(80, 300), hi)) * 10 ** (rng.uniform(-6, 9) / 20); a = v1b._filt(a / (1 + np.abs(a) ** 6) ** (1 / 6), 60, hi)
    peak = rng.uniform(1.5e3, 5e3); a = sps.resample_poly(a, 2, 1); a = a / np.abs(a).max() * peak; fs = 2 * v1.FA
    on, b = key(rng, len(a), fs)
    return out(np.exp(2j * np.pi * np.cumsum(a) / fs) * ramp(on, int(.004 * fs)), fs, on, b, style="plain", content=kind, peak_limit_hz=float(peak), audio_top_hz=float(hi))


# ------------------------------------------------------------------ keyed and shifted carriers
def ook(rng):
    """Remote controls and sensors: words of short and long pulses, repeated after a pause; the carrier is pulled a little when it switches on."""
    te = lu(rng, 60e-6, 900e-6); code = str(rng.choice(["1:3", "1:2", "third", "manchester", "gap", "plain"], p=[.28, .14, .14, .2, .12, .12]))
    word = {"1:3": ([1, 0, 0, 0], [1, 1, 1, 0]), "1:2": ([1, 0, 0], [1, 1, 0]), "third": ([1, 1, 0], [1, 0, 0]), "manchester": ([0, 1], [1, 0]), "gap": ([1, 0, 0], [1, 0, 0, 0, 0, 0]), "plain": ([0], [1])}[code]
    fs = 48 / te; b = rng.integers(0, 2, int(rng.choice([12, 24, 32, 40, 64, 66, 128])))
    frame = np.concatenate([np.tile([1, 0], rng.integers(0, 14)), np.concatenate([word[k] for k in b]), [1], np.zeros(int(rng.choice([rng.integers(6, 16), rng.integers(16, 60)])))])
    if code == "gap" or rng.random() < .3:
        frame = np.concatenate([np.ones(int(rng.integers(4, 16))), np.zeros(int(rng.integers(2, 10))), frame])       # long start pulse
    n = 2 * N0; env = np.repeat(np.tile(frame, int(n / 48 / len(frame)) + 2), 48)[int(rng.integers(0, 48 * len(frame))):][:n].astype(float)
    rise = max(1, int(lu(rng, .004, .15) * te * fs)); env = np.convolve(env, np.ones(rise) / rise, "same"); on = env > .5
    leak = 10 ** (-rng.uniform(25, 60) / 20); ph = 0.
    if rng.random() < .4:                                                   # frequency settles after each switch-on
        edge = np.flatnonzero(np.diff(np.r_[0, on.astype(np.int8)]) == 1); last = np.zeros(n); last[edge] = np.diff(np.r_[0, edge]); since = np.arange(n) - np.cumsum(last)
        ph = 2 * np.pi * np.cumsum(rng.uniform(-.25, .25) / te * np.exp(-since / (rng.uniform(.1, .6) * te * fs))) / fs
    return out((leak + (1 - leak) * env) * np.exp(1j * ph), fs, on, False, keyed=True, te_us=te * 1e6, code=code, word_bits=len(b), rise_us=rise / fs * 1e6)


def fsk(rng, rate, h, bt, manchester=False, sp=None, lengths=(60, 4000), p=.55, **par):
    sp = sp or max(8, int(np.ceil(10 * (h + 1) / (1 if not manchester else .8)))); chips = N0 // sp + 2; on, b = bursts(rng, N0, sp, p, lengths)
    s = bits(rng, chips, on, sp)
    if manchester:
        s = np.repeat(s[:chips // 2 + 1], 2)[:chips] * np.resize([1., -1.], chips)
    f = np.repeat(s, sp)[:N0]; f = sps.fftconvolve(f, gaussian(bt, sp) if bt else np.ones(max(1, sp // 10)) / max(1, sp // 10), "same")
    return out(np.exp(1j * (np.pi * h * np.cumsum(f) / sp)) * ramp(on, 2 * sp), rate * sp, on, b, symbol_rate=float(rate), h=float(h), bt=bt, manchester=bool(manchester), samples_per_symbol=sp, **par)


def fsk2(rng):
    """Meters, tyre sensors, weather stations and radio modules: rectangular pulses, index from 0.6 to 6."""
    k = str(rng.choice(["meter S", "meter T", "tyre", "module"], p=[.1, .1, .15, .65]))
    if k == "meter S": return fsk(rng, 32768, 1e5 * rng.uniform(.85, 1.1) / 32768, None, True, kind=k)
    if k == "meter T": return fsk(rng, 1e5, rng.uniform(.85, 1.15), None, kind=k)
    if k == "tyre": r = rng.uniform(9e3, 21e3); return fsk(rng, r, 2 * rng.uniform(20e3, 45e3) / r, None, True, kind=k)
    r = lu(rng, 1e3, 150e3); h = lu(rng, .6, 5); return fsk(rng, r, min(h, max(.6, 160e3 / r)), None, rng.random() < .25, kind=k)


def gfsk(rng):
    """Bluetooth, other 2.4 GHz modules, and slower Gaussian FSK of short-range devices."""
    k = str(rng.choice(["Bluetooth LE 1M", "Bluetooth LE 2M", "Bluetooth classic", "2.4 GHz module", "short range"], p=[.3, .1, .15, .15, .3]))
    if k == "Bluetooth LE 1M": return fsk(rng, 1e6, rng.uniform(.44, .68), .5, lengths=(80, 2100), p=.9, kind=k)
    if k == "Bluetooth LE 2M": return fsk(rng, 1.8e6, rng.uniform(.44, .55), .5, lengths=(80, 2100), p=.9, kind=k)
    if k == "Bluetooth classic": return fsk(rng, 1e6, rng.uniform(.28, .36), .5, lengths=(126, 2870), p=.9, kind=k)
    if k == "2.4 GHz module": return fsk(rng, float(rng.choice([250e3, 1e6])), rng.uniform(.3, .65), .5, kind=k)
    return fsk(rng, lu(rng, 4.8e3, 250e3), rng.uniform(.3, 1.), float(rng.choice([.5, .5, 1.])), kind=k)


def gmsk(rng):
    k = str(rng.choice(["GSM", "AIS", "other"], p=[.35, .15, .5]))
    if k == "GSM": return fsk(rng, 270833, .5 * rng.uniform(.99, 1.01), .3, lengths=(148, 149), p=.4, kind=k)
    if k == "AIS": return fsk(rng, 9600, .5 * rng.uniform(.97, 1.03), .4, lengths=(230, 256), p=.8, kind=k)
    return fsk(rng, lu(rng, 4.8e3, 500e3), .5 * rng.uniform(.99, 1.01), float(rng.choice([.25, .3, .35, .4])), kind=k)      # BT 0.5 at index 0.5 is Bluetooth's own waveform: that one is GFSK


# ------------------------------------------------------------------ phase and amplitude symbols, many carriers
def linear(points):
    def f(rng):
        sp, rate = 10, lu(rng, 5e3, 1.4e6); on, b = bursts(rng, N0, sp); m = N0 // sp + 40; s = points[rng.integers(0, len(points), m)]
        for a in np.flatnonzero(np.diff(np.r_[0, on.astype(np.int8)]) == 1) // sp:
            k = int(rng.integers(8, 48)); s[a + 20:a + 20 + k] = np.resize([points[0], -points[0]], len(s[a + 20:a + 20 + k]))
        up = np.zeros(m * sp, complex); up[::sp] = s
        if square := rng.random() < .12:                                    # cheap transmitters: square pulses through a filter
            beta = None; x = np.repeat(s, sp).astype(complex); x = sps.sosfiltfilt(sps.butter(3, rng.uniform(.75, 1.5) / sp * 2, output="sos"), x)
        else:
            beta = float(rng.choice([.2, .22, .25, .35, .5])) if rng.random() < .6 else rng.uniform(.15, .5); x = sps.fftconvolve(up, rrc(beta, sp), "same")
        x, back = amplifier(rng, x[20 * sp:20 * sp + N0])
        return out(x * ramp(on, 2 * sp), rate * sp, on, b, symbol_rate=rate, rolloff=beta, square=square, amplifier_backoff_db=back, samples_per_symbol=sp)
    return f


def ofdm(rng):
    """DAB, LTE 1.4 MHz and NB-IoT, narrow Wi-Fi types, and free combinations: at least 48 carriers, pilots, no centre carrier, soft symbol edges."""
    k = str(rng.choice(["DAB", "LTE 1.4", "NB-IoT", "Wi-Fi type", "other"], p=[.12, .13, .1, .25, .4]))
    if k == "DAB": nc, sp, cp = 1536, 1e3, .246
    elif k == "LTE 1.4": nc, sp, cp = 72, 15e3, .07
    elif k == "NB-IoT": nc, sp, cp = 12, 15e3, .07
    elif k == "Wi-Fi type": nc, sp, cp = 52, float(rng.choice([31.25e3, 15.625e3, 7.8125e3])), .25
    else:
        nc = int(rng.choice([48, 96, 200, 400, 800])); sp, cp = lu(rng, 1e3, min(60e3, 2e6 / nc)), float(rng.choice([1 / 32, 1 / 16, 1 / 8, 1 / 4]))
    os_ = 8 if nc < 600 else 5; m = int(2 ** np.ceil(np.log2(nc * os_))); g = int(cp * m); L = m + g; ns = max(6, int(2.0 * N0 / L) + 2); half = nc // 2
    idx = np.r_[np.arange(1, half + 1), np.arange(m - (nc - half), m)]; Q = rng.choice([1, 2, 3])
    lv = np.arange(-(2 ** Q) + 1, 2 ** Q, 2.); d = rng.choice(lv, (ns, nc)) + 1j * rng.choice(lv, (ns, nc)); d /= np.sqrt(np.mean(np.abs(d) ** 2))
    step = int(rng.choice([4, 6, 12])); boost = 10 ** (rng.uniform(0, 3) / 20); d[:, ::step] = boost * (1 + 0j) * rng.choice([-1, 1], (1, len(range(0, nc, step))))
    if k == "NB-IoT" or rng.random() < .15:                                 # part of the band used from one symbol block to the next
        use = np.ones((ns, nc)); a = 0
        while a < ns: b_ = int(rng.integers(7, 28)); use[a:a + b_, int(rng.uniform(.6, 1) * nc):] = 0; a += b_
        d = d * use if k != "NB-IoT" else d
    X = np.zeros((ns, m), complex); X[:, idx] = d; s = np.fft.ifft(X, axis=1); x = np.hstack([s[:, -g:], s]).ravel() if g else s.ravel()
    fs = m * sp; on, b = bursts(rng, len(x), L, .5, (3, 40)); x, back = amplifier(rng, x)
    return out(x * ramp(on, max(2, m // 40)), fs, on, b, kind=k, carriers=nc, spacing_hz=sp, cp=cp, qam_bits=int(2 * Q), amplifier_backoff_db=back)


# ------------------------------------------------------------------ nothing, but not only white noise
def noise(rng):
    """Extra content relative to a floor of power 1 per sample (added on top of it): nothing, a sloped floor, clicks, or something too weak to be a signal."""
    n = N0; fs = lu(rng, 20e3, 8e6); k = str(rng.choice(["plain", "slope", "clicks", "weak trace"], p=[.5, .2, .12, .18])); x = np.zeros(n, complex); w = lambda: (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    if k == "slope":
        f = np.fft.fftfreq(n) * 2; g = 10 ** (rng.uniform(-3, 0) / 20) * (1 / (1 + np.exp(-rng.choice([-1, 1]) * (f - rng.uniform(-.7, .7)) / rng.uniform(.05, .5)))); x = np.fft.ifft(np.fft.fft(w()) * g)
    elif k == "clicks":
        for a in rng.integers(0, n - 64, rng.poisson(lu(rng, 4, 200))): L = int(rng.integers(1, 40)); x[a:a + L] += 10 ** (rng.uniform(6, 22) / 20) * np.exp(-np.arange(L) / 8) * np.exp(1j * rng.uniform(0, 6.28))
    elif k == "weak trace":                                                 # 99 % width about a quarter of the channel, 4-15 dB under the floor inside it
        q = make(str(rng.choice(["GFSK", "BPSK", "QPSK", "2FSK"])), int(rng.integers(1 << 31))); y = v1._resample(q["x"], int(len(q["x"]) * 4 * q["obw"] / q["fs"]) // 2 * 2); y = np.resize(y, n); x = y * 10 ** (-rng.uniform(4, 15) / 20) * .5
    return dict(x=x, fs=fs, on=np.zeros(n, bool), obw=fs / 4, params=dict(kind=k, obw_nominal_hz=fs / 4))


def wbfm(rng):
    x, fs, p = v1.station(rng); return dict(x=x, fs=fs, on=np.ones(len(x), bool), obw=obw99(x, fs), params=dict(p, bursty=False))


_G = np.array([-3, -1, 1, 3.])
MAKERS = {"WBFM": wbfm, "NBFM": nbfm, "AM": am, "OOK": ook, "2FSK": fsk2, "GFSK": gfsk, "GMSK": gmsk, "BPSK": linear(np.array([1, -1], complex)), "QPSK": linear(np.exp(1j * np.pi / 4 * np.array([1, 5, 3, 7]))),
          "16QAM": linear((_G[:, None] + 1j * _G).ravel() / np.sqrt(10)), "OFDM": ofdm, "Noise": noise}


def seed_of(label: str, i: int, seed: int = 0) -> int:
    """WBFM keeps V1's stations."""
    return zlib.crc32((f"v1-fm-{seed}-{i}" if label == "WBFM" else f"v2-{label}-{seed}-{i}").encode())


def make(label: str, seed: int) -> dict:
    for k in range(20):                                                     # a rare draw is wider than the app can take: draw again
        q = MAKERS[label](np.random.default_rng(seed if k == 0 else [seed, k]))
        if label == "Noise" or 1e3 <= q["obw"] <= MAX_OBW:
            return q
    raise RuntimeError(label)
