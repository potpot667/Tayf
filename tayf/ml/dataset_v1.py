"""Dataset V1 = V0 (synthetic_v1) with one change: what the FM broadcast stations transmit. Test code: production never imports it.

How "one change" is kept: V0 draws every example from its own random stream. Here that stream is replayed as it was, V0's FM signal is
thrown away and a broadcast signal from a separate stream takes its place. Signal strength, frequency offset, phase noise, noise samples,
receiver tilt, spurs and compression are therefore V0's own, example by example. All other classes are copied, byte for byte.

    python -m tayf.ml.dataset_v1 --pilot      # 200 examples (10 groups) in data/ml/v1_pilot
    python -m tayf.ml.dataset_v1              # all 2000 in data/ml/synthetic_v1_1fm
"""
from __future__ import annotations

import json
import shutil
import time
import zlib
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy import signal as sps

from ..paths import DATA_DIR
from . import synth
from .dataset import _seed
from .spec import SNIPPET_LEN, SYNTH_GROUP_SIZE, ExampleMeta, split_of

ML = DATA_DIR / "ml"
V0, V1, PILOT = ML / "synthetic_v1", ML / "synthetic_v1_1fm", ML / "v1_pilot"
FS0 = 480e3                                      # rate of the station before it is brought to its channel rate
KEEP = 2 ** 16                                   # clean samples kept around each window


# ------------------------------------------------------------------ measuring a station (the same code for real and synthetic)
BANDS = np.array([100, 200, 400, 800, 1600, 3200, 6400, 10000, 15000.])


def measure(x: np.ndarray, fs: float) -> dict:
    """Demodulate and describe an FM station: levels in Hz of frequency swing."""
    n = len(x)
    m = max(n, int(np.ceil(n * 400e3 / fs)))
    X = np.fft.fft(x); X[np.abs(np.fft.fftfreq(n, 1 / fs)) > 1.1e5] = 0
    if m > n:                                                            # room for 57 kHz and the noise beyond it
        Z = np.zeros(m, complex); h = n // 2; Z[:h] = X[:h]; Z[-h:] = X[-h:]; X, fs = Z, fs * m / n
    x = np.fft.ifft(X)
    f = np.angle(x[1:] * np.conj(x[:-1])) * fs / 2 / np.pi
    f -= np.median(f)
    audio = sps.fftconvolve(f, sps.firwin(257, 15.5e3, fs=fs), "same")
    k = int(.005 * fs); w = audio[:len(audio) // k * k].reshape(-1, k)
    swing = np.sqrt(np.mean((w - audio.mean()) ** 2, 1))
    q, p = sps.welch(f, fs, nperseg=min(len(f), int(fs / 20)))
    dq = q[1] - q[0]
    power = lambda a, b: float(p[(q >= a) & (q < b)].sum() * dq)
    floor = float(np.median(p[(q > 62e3) & (q < 75e3)]))                 # noise density above RDS
    pilot = np.sqrt(max(power(18.9e3, 19.1e3) - power(18.3e3, 18.5e3), 0) * 2)
    main, side = power(50, 15e3), power(23e3, 53e3) - floor * 30e3
    rds = np.sqrt(max(power(54.6e3, 59.4e3) - power(60.5e3, 62.9e3) * 2, 0))
    v = np.array([power(a, b) for a, b in zip(BANDS[:-1], BANDS[1:])])
    return dict(rms=float(np.sqrt(main)), pilot=float(pilot), side_db=float(10 * np.log10(max(side, 1) / main)), rds=float(rds),
                peak=float(np.percentile(np.abs(audio), 99.9)), swing=swing, bands=10 * np.log10(v / v.sum() + 1e-12),
                kurt=float(np.mean((audio - audio.mean()) ** 4) / np.var(audio) ** 2),
                vary=float(np.std(20 * np.log10(swing + 50))))


# ------------------------------------------------------------------ programme: (left + right) / 2 and (left - right) / 2 at 32 kHz
FA, SECONDS = 32_000, 4.0


def _band(x, lo, hi):
    f = np.fft.rfftfreq(len(x), 1 / FA)
    return np.fft.irfft(np.fft.rfft(x) / np.sqrt(1 + (lo / np.maximum(f, 1)) ** 4) / np.sqrt(1 + (f / hi) ** 4), len(x))


def _rms(x):
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-12)


def _music(rng, n):
    """Chords, bass and drums, each placed somewhere between left and right. Returns mid, side."""
    t, mid, side = np.arange(n) / FA, np.zeros(n), np.zeros(n)
    beat = rng.uniform(.33, .8); root = 2 ** rng.uniform(np.log2(110), np.log2(330))
    scale = 2 ** (rng.choice([[0, 3, 7, 10], [0, 4, 7, 11], [0, 1, 5, 7], [0, 2, 5, 9]]) / 12)
    def add(a, d, f0, slope, g, pan, top):
        i0, i1 = max(0, int(a * FA)), min(n, int((a + 6 * d) * FA))
        if i1 - i0 < 32: return
        u = t[i0:i1] - a
        e = g * np.exp(-u / d) * (1 - np.exp(-np.clip(u, 0, None) / .006))
        vib = rng.uniform(0, .006) * np.sin(2 * np.pi * rng.uniform(4, 6.5) * u) / 5.5
        y = e * sum(np.cos(2 * np.pi * k * f0 * (u + vib) + rng.uniform(0, 6.28)) / k ** slope for k in range(1, 13) if k * f0 < top)
        mid[i0:i1] += y; side[i0:i1] += pan * y
    parts = [(rng.uniform(.5, 1), rng.uniform(-.8, .8), rng.uniform(.8, 1.8), rng.choice([1, 2, 4]), rng.uniform(.08, .7)) for _ in range(rng.integers(2, 5))]
    a = -rng.uniform(0, 4 * beat)
    while a < n / FA:
        add(a, rng.uniform(.2, .5), root / 2 * rng.choice(scale) * rng.choice([1, 1, 2]), 1.0, rng.uniform(.8, 1.7), 0., 2500)
        for g, pan, slope, octave, d in parts:
            for _ in range(rng.integers(0, 4)):
                add(a + beat * rng.choice([0, .5, .25, .75]), d, root * octave * rng.choice(scale), slope, g, pan, 14e3)
        a += beat
    if rng.random() < .75:                                                # drums
        ph = (t + rng.uniform(0, beat)) % beat
        kick = np.sin(2 * np.pi * 55 * ph) * np.exp(-ph * 18)
        hiss = _rms(_band(rng.standard_normal(n), 2500, 11e3))
        hat = hiss * np.exp(-((ph % (beat / rng.choice([2, 4]))) * 45)) * rng.uniform(.1, .6)
        snare = _rms(_band(rng.standard_normal(n), 300, 6e3)) * np.exp(-((ph + beat / 2) % beat) * 22) * rng.uniform(.1, .7)
        mid += rng.uniform(.5, 1.6) * kick + hat + snare; side += rng.uniform(-.5, .5) * hat
    room = _rms(rng.standard_normal(n)) * 10 ** (rng.uniform(-42, -28) / 20)
    s = 1 / (np.sqrt(np.mean(mid ** 2)) + 1e-9)
    return mid * s + room, side * s * rng.uniform(.6, 2.6) + _rms(rng.standard_normal(n)) * 10 ** (rng.uniform(-45, -30) / 20)


def _speech(rng, n):
    """A voice: pitch pulses through moving formants, hissing consonants, short gaps and pauses, room sound underneath."""
    t = np.arange(n) / FA
    k = int(SECONDS * 5) + 2
    f0 = rng.uniform(90, 230) * np.exp(.12 * np.interp(t, np.linspace(0, t[-1], k), rng.standard_normal(k)))
    pulse = np.zeros(n); ph = np.cumsum(f0) / FA
    hit = np.flatnonzero(np.diff(np.floor(ph)) > 0); pulse[hit] = 1 + .1 * rng.standard_normal(len(hit))
    source = _band(pulse, 60, 700) + .02 * rng.standard_normal(n)
    out, gate, pos, room = np.zeros(n), np.zeros(n), int(-rng.uniform(0, .3) * FA), rng.uniform(-45, -26)
    hiss = _rms(_band(rng.standard_normal(n), 2800, 9e3))
    left = rng.integers(3, 14)
    while pos < n:
        d = int(rng.uniform(.08, .32) * FA); i0, i1 = max(0, pos), min(n, pos + d)
        if i1 - i0 > 200:
            w = np.sin(np.pi * (np.arange(i1 - i0) + .5) / (i1 - i0)) ** .6 * 10 ** (rng.uniform(-9, 0) / 20)
            seg = source[i0:i1]; y = np.zeros(i1 - i0)
            if rng.random() < .82:
                for c, bw, g in ((rng.uniform(280, 850), 90, 1.), (rng.uniform(900, 2300), 130, .7), (rng.uniform(2300, 3300), 200, .45), (rng.uniform(3300, 4500), 300, .25)):
                    b, a = sps.iirpeak(c, c / bw, fs=FA); y += g * sps.lfilter(b, a, seg)
                y = y / (np.sqrt(np.mean(y ** 2)) + 1e-9) + .03 * hiss[i0:i1]
            else:
                y = rng.uniform(.15, .5) * hiss[i0:i1]
            out[i0:i1] += w * y
        pos += d + int(rng.uniform(0, .05) * FA); left -= 1
        if left == 0:
            pos += int(rng.exponential(.25) * FA) + int(.1 * FA); left = rng.integers(3, 14)
    return _rms(out) + _rms(_band(rng.standard_normal(n), 80, 5e3)) * 10 ** (room / 20)


def _agc(m, s, rng):
    """What a station's processor does: slow gain riding, then faster levelling, never a hard clip."""
    p = m ** 2 + s ** 2
    for tau, ratio in ((rng.uniform(.4, 1.2), rng.uniform(.1, .5)), (rng.uniform(.02, .08), rng.uniform(0, .25))):
        q, w = p, max(3, int(tau * FA / 2))
        for _ in range(3):                                                # three running averages: smooth, and fast at any length
            q = ndimage.uniform_filter1d(q, w, mode="nearest")
        lv = np.sqrt(np.maximum(q, 0) + 1e-9)
        g = np.clip((lv / np.sqrt(np.mean(p))) ** -ratio, .2, 10 ** (rng.uniform(6, 14) / 20))
        m, s = m * g, s * g; p = m ** 2 + s ** 2
    return m, s


def _limit(m, s, top):
    """Look-ahead limiter on the larger channel: turns the level down smoothly for 2 ms instead of cutting the wave."""
    pk = np.maximum(np.abs(m + s), np.abs(m - s)); w = int(.002 * FA)
    need = np.minimum(1., top / (ndimage.maximum_filter1d(pk, w) + 1e-9))
    g = ndimage.uniform_filter1d(need, w)
    return m * g, s * g


def _knee(m, s, top):
    """Gentle knee on left and right, as in a station's last stage: only the highest peaks are rounded, then 15 kHz again."""
    a, b = (y / (1 + np.abs(y / top) ** 5) ** .2 for y in (m + s, m - s))
    f = np.fft.rfftfreq(len(m), 1 / FA); H = 1 / np.sqrt(1 + (f / 15.2e3) ** 40)
    return tuple(np.fft.irfft(np.fft.rfft(y) * H, len(m)) for y in ((a + b) / 2, (a - b) / 2))


# what the 20 strong stations recorded up to 16 November show (December is kept for checking)
LOUD_HZ, LOUD_SPREAD = 28e3, .24
KINDS = {"music": .52, "talk over music": .28, "talk": .20}
FORMATS = {"stereo": .68, "mono, with pilot": .22, "mono, no pilot": .10}


def station(rng) -> tuple[np.ndarray, float, dict]:
    """Half a second of an FM station: clean I/Q at FS0, its rate, and everything that was drawn."""
    n = int(SECONDS * FA)
    kind, fmt = str(rng.choice(list(KINDS), p=list(KINDS.values()))), str(rng.choice(list(FORMATS), p=list(FORMATS.values())))
    m, s = np.zeros(n), np.zeros(n)
    if kind != "talk":
        m, s = _music(rng, n)
        if kind == "music" and rng.random() < .6:
            m = m + _speech(rng, n) * 10 ** (rng.uniform(-8, 2) / 20)     # a singer
    bed = None
    if kind != "music":
        v = _speech(rng, n)
        if kind == "talk":
            m, s = v, _rms(_band(rng.standard_normal(n), 80, 5e3)) * 10 ** (rng.uniform(-45, -28) / 20)
        else:
            bed = rng.uniform(-20, -8); m, s = v + m * 10 ** (bed / 20), s * 10 ** (bed / 20)
    if fmt != "stereo":
        s = np.zeros(n)
    bass, treble, top = rng.uniform(1, 9), rng.uniform(-3, 16), float(np.clip(15e3 * rng.beta(9, 1), 5e3, 15e3))
    f = np.fft.rfftfreq(n, 1 / FA)
    eq = (1 + (10 ** (bass / 20) - 1) / (1 + (f / 200) ** 2)) * (1 + (10 ** (treble / 20) - 1) * f ** 2 / (f ** 2 + 3500 ** 2)) * (f > 25)
    colour = lambda a: np.fft.irfft(np.fft.rfft(a) * eq, n)
    m, s = _agc(colour(m), colour(s), rng)
    emph = np.sqrt(1 + (2 * np.pi * f * 50e-6) ** 2) / np.sqrt(1 + (f / top) ** 16)      # 50 us pre-emphasis, 15 kHz ceiling
    m, s = (np.fft.irfft(np.fft.rfft(a) * emph, n) for a in (m, s))
    loud = LOUD_HZ * np.exp(LOUD_SPREAD * rng.standard_normal()) * (10 ** (-rng.uniform(3, 14) / 20) if rng.random() < .12 else 1.)
    pilot = 0. if fmt == "mono, no pilot" else 75e3 * (rng.uniform(.18, .22) if rng.random() < .08 else rng.uniform(.08, .10))
    rds = rng.uniform(1.7e3, 6.5e3) if rng.random() < .9 else 0.
    room = 75e3 - pilot - rds
    g = loud / np.sqrt(np.mean(m ** 2)); m, s = m * g, s * g
    for _ in range(3):                                                    # limiting lowers the level a little: make up for it
        a, b = _knee(*_limit(m, s, room * 1.15), room); g = np.clip(loud / np.sqrt(np.mean(a ** 2)), 1, 1.35); m, s = a * g, b * g
    m, s = _limit(m, s, room)
    # --- half a second of it as multiplex at FS0
    k = int(.5 * FA); at = int(rng.integers(0, n - k)); r = int(FS0 // FA)
    M, S = (sps.resample_poly(a[at:at + k], r, 1) for a in (m, s))
    N = len(M); t = np.arange(N) / FS0; th = 2 * np.pi * 19e3 * t + rng.uniform(0, 6.28)
    msg = M + S * np.sin(2 * th)
    msg = msg * min(1., room / np.abs(msg).max()) + pilot * np.sin(th)    # resampling overshoots by a few per cent: turn down, do not cut
    if rds:                                                               # 1187.5 bit/s, differential, each bit a +/- pulse pair
        bits = np.cumsum(rng.integers(0, 2, int(N / FS0 * 1187.5) + 3)) % 2 * 2. - 1
        chips = np.stack([bits, -bits], 1).ravel(); w = chips[np.minimum((t * 2375).astype(int), len(chips) - 1)]
        w = sps.fftconvolve(w, sps.firwin(801, 2300, fs=FS0), "same"); msg += rds * w / np.abs(w).max() * np.sin(3 * th)
    msg = np.clip(msg, -75e3, 75e3)                                       # legal limit; the limiters leave almost nothing to cut
    x = np.exp(2j * np.pi * np.cumsum(msg) / FS0)
    par = dict(programme=kind, format=fmt, stereo=fmt == "stereo", pilot_hz=float(pilot), rds_hz=float(rds), loudness_hz=float(loud), bass_db=float(bass), treble_db=float(treble),
               audio_top_hz=top, bed_db=None if bed is None else float(bed), programme_offset_s=at / FA, pre_emphasis_us=50.0,
               station_rms_hz=float(np.sqrt(np.mean(m ** 2))), over_limit=float(np.mean(np.abs(msg) >= 75e3)))
    return x, FS0, par


# ------------------------------------------------------------------ one V1 example: V0's draws, the station's signal
def example(i: int, seed: int = 0):
    """(received window complex64 unit rms, clean I/Q around it, metadata) of WBFM example i."""
    label = "WBFM"
    group = f"syn-{label}-{i // SYNTH_GROUP_SIZE:03d}"
    imp = synth.group_impairments(np.random.default_rng(_seed(seed, group, 0)))
    s = _seed(seed, label, i)
    source_id, source_seed = f"fm-programme-{i:05d}", zlib.crc32(f"v1-fm-{seed}-{i}".encode())
    keep, original = {}, synth.GENERATORS[label]

    def replacement(rng):
        old = original(rng)                                               # V0's draws, so everything after them is the same
        ratio = old.fs / synth.obw99(old.x, old.fs)                       # V0's channel width relative to the signal
        x, fs0, par = station(np.random.default_rng(source_seed))
        obw = synth.obw99(x, fs0)
        m = int(round(len(x) * ratio * obw / fs0)); m += m % 2
        y = _resample(x, m); fs = fs0 * m / len(x)
        r = np.random.default_rng([source_seed, 1])
        a = int(r.integers(0, len(y) - KEEP)) if len(y) > KEEP else 0
        clean = y[a:a + KEEP]; w = int(r.integers(0, len(clean) - SNIPPET_LEN))
        keep.update(clean=clean, start=w, fs=fs)
        par.update(source_id=source_id, source_seed=source_seed, station_obw_hz=float(obw), channel_ratio=float(ratio), clean_start=w)
        return synth.Clean(clean[w:w + SNIPPET_LEN].copy(), fs, np.ones(SNIPPET_LEN, bool), par)

    synth.GENERATORS[label] = replacement                                 # only for this call, only in this process
    try:
        y, m = synth.make_example(label, np.random.default_rng(s), imp=imp)
    finally:
        synth.GENERATORS[label] = original
    y = y / np.sqrt(np.mean(np.abs(y) ** 2) + 1e-30)
    meta = ExampleMeta(id=f"v1-{label}-{i:05d}", source="synthetic", label=label, group=group, split=split_of(group), seed=s,
                       **{k: m[k] for k in ("fs_hz", "n", "snr_db", "obw_hz", "level_dbfs", "airtime", "params", "impairments")}).to_dict()
    meta.update(source_id=source_id, replaces=f"syn-{label}-{i:05d}", clean_fs_hz=keep["fs"], clean_samples=len(keep["clean"]))
    return y, keep["clean"], meta


def _resample(x: np.ndarray, m: int) -> np.ndarray:
    """x at m samples instead of len(x), through its spectrum."""
    n = len(x); X, Y = np.fft.fft(x), np.zeros(m, complex); h = min(n, m) // 2
    Y[:h], Y[-h:] = X[:h], X[-h:]
    return np.fft.ifft(Y) * m / n


def _job(i):
    from .features import FEATURE_NAMES, extract
    y, clean, meta = example(i)
    iq = np.stack([y.real, y.imag], 1).astype(np.float16)
    z = iq[:, 0].astype(np.float32) + 1j * iq[:, 1].astype(np.float32)    # features of what is stored, as V0 did
    f = extract(z, meta["fs_hz"])
    c = np.round(np.stack([clean.real, clean.imag], 1) / 1.2 * 32767).astype(np.int16)
    return iq, c, meta, [f[k] for k in FEATURE_NAMES]


def build(out: Path, ids, progress=print, workers: int = 8) -> None:
    """WBFM examples `ids` -> out/ in V0's layout, plus out/clean/ (the station before channel and receiver)."""
    import csv
    from .dataset import META_COLUMNS
    from .feature_eval import pmap
    from .features import FEATURE_NAMES
    t0, ids = time.time(), list(ids)
    (out / "clean").mkdir(parents=True, exist_ok=True)
    iq = np.lib.format.open_memmap(out / "iq_WBFM.npy", "w+", np.float16, (len(ids), SNIPPET_LEN, 2))
    cl = np.lib.format.open_memmap(out / "clean" / "clean_WBFM.npy", "w+", np.int16, (len(ids), KEEP, 2))
    metas, rows = [], []
    for a in range(0, len(ids), 200):                                     # in parts: little memory
        for k, (y, c, m, f) in enumerate(pmap(_job, ids[a:a + 200], workers, 5)):
            iq[a + k] = y; cl[a + k, :len(c)] = c                         # a very narrow station fills less: the rest stays zero (clean_samples)
            metas.append(m); rows.append(f)
        progress(f"{len(metas)}/{len(ids)} ({time.time() - t0:.0f} s)")
    iq.flush(); cl.flush()
    (out / "wbfm_index.jsonl").write_text("".join(json.dumps(m) + "\n" for m in metas), encoding="utf-8")
    with open(out / "wbfm_features.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(META_COLUMNS + FEATURE_NAMES)
        for m, r in zip(metas, rows):
            w.writerow([m.get(c) for c in META_COLUMNS] + [f"{v:.6g}" for v in r])


def sha256(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def assemble(out: Path) -> dict:
    """V0's other classes copied byte for byte; index and features keep V0's order and text, only the WBFM lines are new."""
    for p in V0.glob("iq_*.npy"):
        if p.name != "iq_WBFM.npy":
            shutil.copyfile(p, out / p.name)
    new = iter((out / "wbfm_index.jsonl").read_text(encoding="utf-8").splitlines(keepends=True))
    old = (V0 / "index.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    (out / "index.jsonl").write_text("".join(next(new) if '"label": "WBFM"' in l else l for l in old), encoding="utf-8")
    with open(V0 / "features.csv", newline="", encoding="utf-8") as fh:
        rows = fh.read().splitlines(keepends=True)
    with open(out / "wbfm_features.csv", newline="", encoding="utf-8") as fh:
        fresh = iter(fh.read().splitlines(keepends=True)[1:])
    with open(out / "features.csv", "w", newline="", encoding="utf-8") as fh:
        fh.write("".join(next(fresh) if l.startswith("syn-WBFM-") else l for l in rows))
    shutil.copyfile(__file__, out / "generator_dataset_v1.py")
    info = json.loads((V0 / "info.json").read_text())
    info.update(dataset="synthetic_v1_1fm", dataset_version="1.1-fm", based_on="synthetic_v1", only_change="WBFM: realistic broadcast programme and multiplex", created=time.strftime("%Y-%m-%dT%H:%M:%S"),
                clean="clean/clean_WBFM.npy: int16 I/Q, 32767 = amplitude 1.2, rate = clean_fs_hz of the example; the window starts at params.clean_start; samples after clean_samples are padding",
                v0_sha256={p.name: sha256(p) for p in sorted(V0.iterdir()) if p.is_file()},
                sha256={str(p.relative_to(out)).replace("\\", "/"): sha256(p) for p in sorted(out.rglob("*")) if p.is_file() and p.name != "info.json" and "checks" not in p.parts})
    (out / "info.json").write_text(json.dumps(info, indent=2))
    return info


PILOT_GROUPS = list(range(0, 100, 10))                                    # 10 of the 100 groups, spread over the set


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pilot", action="store_true"); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.pilot:
        build(PILOT, [g * SYNTH_GROUP_SIZE + k for g in PILOT_GROUPS for k in range(SYNTH_GROUP_SIZE)], workers=a.workers)
        return
    if V1.exists():
        raise SystemExit(f"{V1} exists already: nothing was changed")
    build(V1, range(2000), workers=a.workers)
    assemble(V1)
    print("done", V1)


if __name__ == "__main__":
    main()
