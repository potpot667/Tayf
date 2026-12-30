"""Experiments of notebook 06 (feature engineering validation). Test code only: production never imports it.

Every experiment writes one table in data/ml/feature_eval/ (git-ignored) and is reused from there; force=True or deleting
the folder repeats it. Models fitted here keep the FROZEN configuration (XGBoost, depth 4, rate 0.05), stay in memory and only
compare feature sets; the frozen model, its files, the dataset and the voting thresholds are never touched. The dataset's
test split is not read. Synthetic signals made here are controlled test signals, not a new training set."""
from __future__ import annotations

import json
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal as sps
from scipy.fft import next_fast_len

from ..paths import DATA_DIR, ML_DIR
from . import feature_lab as lab
from . import signal_level as sl
from .features import FEATURE_NAMES
from .labels import MOD_CLASSES
from .train import CLASSIFIER_FEATURES

OUT = ML_DIR / "feature_eval"
SYN = ML_DIR / "synthetic_v1"
CLASSES = [c for c in MOD_CLASSES if c in lab.synth.GENERATORS]
SIGNALS = [c for c in CLASSES if c != "Noise"]
SESSIONS = DATA_DIR / "sessions"


def pmap(fn, jobs, workers: int | None = None, chunk: int = 1) -> list:
    """fn over jobs in processes, one numeric thread each."""
    old = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    os.environ.update({k: "1" for k in old})
    try:
        with ProcessPoolExecutor(workers or max(1, min(12, (os.cpu_count() or 2) - 3))) as ex:
            return list(ex.map(fn, jobs, chunksize=chunk))
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def cached(name: str, make, force: bool = False) -> pd.DataFrame:
    p = OUT / f"{name}.csv"
    if p.exists() and not force:
        return pd.read_csv(p)
    OUT.mkdir(parents=True, exist_ok=True)
    t = time.time()
    d = make()
    d.to_csv(p, index=False)
    print(f"{name}: {len(d)} rows, {time.time() - t:.0f} s", flush=True)
    return d


def _seed(*a) -> int:
    return zlib.crc32("|".join(map(str, a)).encode())


# ------------------------------------------------------------------ the stored dataset, all features
def _dataset_job(j):
    label, a, b, fs = j
    arr = np.load(SYN / f"iq_{label}.npy", mmap_mode="r")[a:b].astype(np.float32)
    return np.array([lab.features_all(x[:, 0] + 1j * x[:, 1], f) for x, f in zip(arr, fs)])


def dataset(force: bool = False) -> pd.DataFrame:
    """Train and validation examples of synthetic_v1 (read only) with production + candidate features."""
    def make():
        meta = pd.read_csv(SYN / "features.csv", usecols=["id", "label", "group", "split", "snr_db", "fs_hz", "obw_hz"])
        jobs, parts = [], []
        for label, d in meta.groupby("label", sort=False):
            for a in range(0, len(d), 100):
                jobs.append((label, a, min(a + 100, len(d)), d.fs_hz.to_numpy()[a:a + 100]))
                parts.append(d.iloc[a:a + 100])
        F = np.concatenate(pmap(_dataset_job, jobs))
        d = pd.concat([pd.concat(parts).reset_index(drop=True), pd.DataFrame(F, columns=lab.ALL_NAMES)], axis=1)
        return d[d.split != "test"]
    return cached("dataset", make, force)


# ------------------------------------------------------------------ robustness: one factor at a time
REF = dict(snr=20.0)
FACTORS: dict[str, tuple] = {                 # factor -> levels (the reference: 20 dB, ratio 4, 4096 samples, no effect)
    "snr": (0, 5, 8, 10, 15, 20, 25, 30, 40), "gain_db": (-80, -40, 0, 40), "lsb": (0.3, 0.5, 1, 2, 5, 20, 60),
    "cfo": (0, 0.01, 0.03, 0.06, 0.1, 0.2), "ratio": (1.5, 2, 2.5, 3, 4, 5, 6, 8, 12), "n": (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536),
    "linewidth": (0, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2), "tilt": (0, 1, 3, 6), "spur": (-10, 0, 10, 20), "dc": (-10, 0, 10, 20),
    "compress": (0.5, 1, 3, 6), "image": (-40, -30, -20, -10), "echo": (-20, -10, -6, -3), "neighbour": (-20, -10, 0, 10)}
LABELS = {"snr": "SNR (dB)", "gain_db": "gain (dB)", "lsb": "converter level (steps rms)", "cfo": "frequency offset / OBW", "ratio": "channel rate / OBW",
          "n": "window length (samples)", "linewidth": "oscillator linewidth / OBW", "tilt": "gain slope across channel (dB)", "spur": "spur over noise (dB)",
          "dc": "line at 0 Hz over noise (dB)", "compress": "overload compression (dB)", "image": "I/Q image (dB)", "echo": "echo (dB, 0.5/OBW late)",
          "neighbour": "neighbour 1.1 OBW away (dB)"}


def _sweep_job(j):
    label, seed = j
    rows = []
    base = lab.waveform(label, _seed("sweep", label, seed), 65536, 4.0, bursty=False)
    short = {**base, "x": base["x"][:4096], "on": base["on"][:4096]}
    for factor, levels in FACTORS.items():
        for v in levels:
            w, k = short, {**REF}
            if factor == "ratio":                                # the same 1024/OBW-long signal... at another channel rate, 4096 samples
                m = int(round(65536 * v / 4))
                x = lab.resample_fft(base["x"], m)
                w = {**base, "x": np.resize(x, max(m, 4096))[:4096], "on": base["on"][:4096], "fs": v * base["obw"]}
            elif factor == "n":
                w = {**base, "x": base["x"][:v], "on": base["on"][:v]}
            else:
                k[factor] = v
            y = lab.receive(w, seed=seed, **k)
            rows.append([label, seed, factor, v, *lab.features_all(y, w["fs"])])
    return rows


def sweeps(seeds: int = 24, force: bool = False) -> pd.DataFrame:
    """Same waveform, same noise, one receiver factor changed."""
    def make():
        r = pmap(_sweep_job, [(c, s) for c in CLASSES for s in range(seeds)])
        return pd.DataFrame(sum(r, []), columns=["label", "seed", "factor", "level", *lab.ALL_NAMES])
    return cached("sweeps", make, force)


# ------------------------------------------------------------------ training path vs inspection path
def _path_job(j):
    """One synthetic signal, twice: directly at its channel rate (as the dataset makes it), and buried in a 16x wider, 8-bit
    capture and cut out again with the classifier's cut (as the Inspector does it)."""
    from ..dsp.preprocess import CLASSIFIER_V1, INSPECTOR_V1, cut
    label, seed, snr = j
    n = 16384
    w = lab.waveform(label, _seed("path", label, seed), n, 4.0, bursty=False)
    fs0 = 16 * w["fs"]                                           # 64x the bandwidth, like a 100 kHz signal in 6.4 MS/s
    y = lab.receive(w, snr, seed)
    m = int(round(n * fs0 / w["fs"]))
    X, k0 = np.zeros(m, complex), int(round(0.175 * m))
    S = np.fft.fft(w["x"])
    X[(k0 + np.arange(-n // 2, n // 2)) % m] = S[np.arange(-n // 2, n // 2) % n]
    x = np.fft.ifft(X) * m / n
    rng = np.random.default_rng(seed)
    x += np.sqrt(10 ** (-snr / 10) * fs0 / w["obw"] / 2) * (rng.standard_normal(m) + 1j * rng.standard_normal(m))
    x = x / np.sqrt(np.mean(np.abs(x) ** 2) / 2) * 12            # 12 steps rms: a normal converter level
    x = (np.round(x.real) + 1j * np.round(x.imag)) / 128
    off = k0 * fs0 / m
    a, fa = cut(x, fs0, off, CLASSIFIER_V1, fs_out=4 * w["obw"])
    b, fb = cut(x, fs0, off, INSPECTOR_V1, width_hz=1.3 * w["obw"])
    out = []
    for path, z, f in (("dataset", y, w["fs"]), ("classifier cut", a, fa), ("classifier cut, width 1.5x", *cut(x, fs0, off, CLASSIFIER_V1, fs_out=6 * w["obw"])),
                       ("classifier cut, width 0.7x", *cut(x, fs0, off, CLASSIFIER_V1, fs_out=2.8 * w["obw"])), ("Inspector channel", b, fb)):
        i = min(6000, max(0, len(z) - 4096))
        z = z[i:i + 4096]
        if len(z) >= 1024:
            out.append([label, seed, snr, path, f / w["obw"], *lab.features_all(z, f)])
    z = y[6000:10096] / np.sqrt(np.mean(np.abs(y[6000:10096]) ** 2))
    q = z.real.astype(np.float16).astype(np.float32) + 1j * z.imag.astype(np.float16).astype(np.float32)
    out.append([label, seed, snr, "dataset, stored as float16", 4.0, *lab.features_all(q, w["fs"])])
    return out


def paths(seeds: int = 24, force: bool = False) -> pd.DataFrame:
    def make():
        r = pmap(_path_job, [(c, s, snr) for c in SIGNALS for s in range(seeds) for snr in (10.0, 25.0)])
        return pd.DataFrame(sum(r, []), columns=["label", "seed", "snr", "path", "ratio", *lab.ALL_NAMES])
    return cached("paths", make, force)


def _measure_job(j):
    """The extractor's own preliminary measurements against the truth."""
    label, seed, snr, ratio, nper = j
    w = lab.waveform(label, _seed("measure", label, seed), 4096, ratio)
    q = lab.stages(lab.receive(w, snr, seed), w["fs"], nper)
    n0 = 10 ** (-snr / 10) / w["obw"]
    p_on = np.mean(q["env"][q["on"]]) - q["n_band"]
    return [label, seed, snr, ratio, nper, q["has"], 10 * np.log10(q["noise"] / n0), q["obw"] / w["obw"], q["centre"] / w["obw"],
            float(np.clip(10 * np.log10(max(p_on, 1e-30) / (q["noise"] * q["obw"])), -10, 50)) if q["has"] else np.nan, q["on"].mean(), w["on"].mean(),
            float(np.mean(q["on"] == w["on"]))]


def measurements(seeds: int = 24, force: bool = False) -> pd.DataFrame:
    def make():
        jobs = [(c, s, snr, 4.0, 256) for c in SIGNALS for s in range(seeds) for snr in (0., 5., 10., 15., 20., 30.)]
        jobs += [(c, s, 20., r, 256) for c in SIGNALS for s in range(seeds) for r in (1.2, 1.5, 2., 2.5, 3., 6., 8., 12.)]
        jobs += [(c, s, 20., 4.0, m) for c in SIGNALS for s in range(seeds) for m in (64, 128, 512, 1024)]
        return pd.DataFrame(pmap(_measure_job, jobs, chunk=8), columns=["label", "seed", "snr", "ratio", "nper", "found", "noise_err_db", "obw_rel", "centre_err",
                                                                       "snr_est", "airtime", "airtime_true", "on_agree"])
    return cached("measurements", make, force)


# ------------------------------------------------------------------ real signals
ESP_HZ = 25e3                                       # the ESP32's transmitter sits ~25 kHz high (session 17-11)


def _pilot_job(j):
    from ..dsp.detector_eval import find_recording, fm_pilots
    name, t0 = j
    return [{**a, "rec": name, "t0": t0} for a in fm_pilots(find_recording(name), t0, 4.0) if a["status"] == "station"]


def _channel_job(j: dict) -> dict:
    """The signal's flat channel at 4x its bandwidth (the classifier's cut), saved for the experiments."""
    from ..core.sigmf_io import SigMFRecording
    from ..dsp.dc import remove_dc
    from ..dsp.inspect import inspect
    from ..dsp.preprocess import CLASSIFIER_V1, cut
    r = SigMFRecording.open(j["path"])
    fs, fc = r.settings.sample_rate_hz, r.settings.center_freq_hz
    x = r.read(int(j["t0"] * fs), min(int(j["dur"] * fs), r.n_samples - int(j["t0"] * fs))).samples.astype(np.complex64)
    raw = r.datatype == "ci8"                                               # a capture is already the signal's own channel
    x = remove_dc(x) if raw else x
    f, bw = j["f"], j.get("obw")
    if raw and abs(f - fc) > 0.4 * fs:                                              # the app's rules: inside the trusted span ...
        return {**j, "ok": False}
    if bw is None:                                                          # measure it, as an inspection would
        q = inspect(x[:int(fs / 2)], fs, f - fc, 200e3)
        if not q.signal_found:
            return {**j, "ok": False}
        f, bw = float(q.f_center_hz + fc), float(min(q.obw_hz, 200e3))
    if raw and abs(f - fc) < 2 * bw + 2e3:                                          # ... and the receiver's own centre line outside the channel
        return {**j, "ok": False}
    lines = [l - f for l in sl.receiver_lines(f - 2 * bw, f + 2 * bw, json.loads((DATA_DIR / "receiver" / "profile.json").read_text()))]
    y, rate = cut(x, fs, f - fc, CLASSIFIER_V1, fs_out=4 * bw, notch_offsets=lines, notch_half_hz=sl.NOTCH_HALF_HZ)
    np.save(OUT / "real" / f"{j['sid']}.npy", y)
    return {**{k: v for k, v in j.items() if k != "path"}, "f": f, "obw": bw, "fs": rate, "n": len(y), "ok": True}


FM_RECS = [("2026-10-27_12-58-31", 1.0), ("2026-10-27_13-13-03", 1.0), ("2026-10-28_03-34-54", 0.0), ("23-36-12", 2.0), ("23-36-53", 2.0), ("20-31-26", 0.0),
           ("11-38-15", 2.0), ("11-38-42", 2.0)]


def pilots(force: bool = False) -> pd.DataFrame:
    """FM stations proven by their own 19 kHz pilot, in every FM recording."""
    return cached("pilots", lambda: pd.DataFrame(sum(pmap(_pilot_job, FM_RECS, 4), [])), force)


def real_signals(force: bool = False) -> pd.DataFrame:
    """Real signals whose modulation is known without the classifier: the labelled signals (in spec), every FM station proven
    by its 19 kHz pilot in all FM recordings, the 26 Dec key-fob and decoded BLE recordings, and channels under the 50 Ohm load."""
    def make():
        from ..dsp.detector_eval import find_recording
        from .signal_eval import signals
        (OUT / "real").mkdir(parents=True, exist_ok=True)
        jobs = []
        for g in signals():
            if g["label"] in ("OOK", "GFSK", "Noise"):
                r = find_recording_meta(g["meta"])
                a = min(g["starts"]) / r
                jobs.append(dict(label=g["label"], session=g["session"], source="label", path=g["meta"], f=g["f0"], obw=g["width"], t0=a, dur=min(2.0, max(g["ends"]) / r - a)))
        for a in pilots().to_dict("records"):
            p = str(find_recording(a["rec"]).meta_path)
            jobs.append(dict(label="WBFM", session=Path(p).parent.parent.name, source=f"19 kHz pilot, {a['pilot_db']:.0f} dB", path=p, rec=a["rec"], f=a["f"], obw=None, t0=a["t0"], dur=2.0))
        day = "26-12-2026-home-morning"
        for k, d in (("11-50-56", 10.0), ("11-51-48", 10.0), ("11-52-12", 10.0)):
            jobs.append(dict(label="OOK", session=day, source="key fob, own remote", path=str(find_recording(k).meta_path), f=314.3516e6, obw=18e3, t0=0.0, dur=d))
        for k, f in (("12-18-12", 2402e6), ("12-20-32", 2426e6)):
            jobs.append(dict(label="GFSK", session=day, source="decoded BLE", path=str(find_recording(k).meta_path), f=f + ESP_HZ, obw=1.045e6, t0=1.0, dur=1.0))
        for k, f in (("11-32-30", 433.5e6), ("11-33-27", 867.5e6), ("11-35-55", 316.2e6), ("11-31-40", 99.2e6)):
            for bw in (20e3, 150e3):
                jobs.append(dict(label="Noise", session=day, source="50 Ohm load", path=str(find_recording(k).meta_path), f=f, obw=bw, t0=1.0, dur=2.0))
        for i, j in enumerate(jobs):
            j["sid"] = f"R{i:03d}"
        d = pd.DataFrame(pmap(_channel_job, jobs, 3))
        d = d[d.ok].drop(columns="ok")
        d["cell"] = np.where(d.label == "WBFM", (d.f / 6e4).round(), np.arange(len(d)))       # a skirt's pilot led to its neighbour twice
        d["db"] = d.source.str.extract(r"(\d+) dB")[0].astype(float)
        return d.sort_values("db", ascending=False).drop_duplicates(["session", "rec", "cell"]).sort_values("sid").drop(columns=["cell", "db"])
    return cached("real_signals", make, force)


def _fm_truth_job(j):
    """19 kHz pilot and 57 kHz RDS of the FM signal INSIDE its own saved channel."""
    sid, fs, f0 = j
    y = channel(sid)
    u, fsb = lab.resample_fft(y, 2 * len(y)), 2 * fs
    X = np.fft.fft(u)
    X[np.abs(np.fft.fftfreq(len(u), 1 / fsb)) > 1.1e5] = 0
    u = np.fft.ifft(X)
    fi = np.angle(u[1:] * np.conj(u[:-1])) * fsb / 2 / np.pi
    f, p = sps.welch(fi, fsb, nperseg=int(fsb / 4))
    d = np.abs(f - 19e3)
    f2, p2 = sps.welch(fi, fsb, nperseg=int(fsb / 50))
    e = np.abs(f2 - 57e3)
    return [sid, f0, 10 * np.log10(p[d < 60].max() / np.median(p[(d > 200) & (d < 800)])), 10 * np.log10(p2[e < 2000].mean() / p2[(e > 3500) & (e < 6000)].mean())]


def fm_truth(force: bool = False) -> pd.DataFrame:
    """Check of the FM truth: the pilot search works on a 100 kHz grid, and a channel measured afterwards can drift to a neighbour."""
    def make():
        S = real_signals()
        d = pd.DataFrame(pmap(_fm_truth_job, [(s.sid, s.fs, s.f) for s in S[S.label == "WBFM"].itertuples()], 6), columns=["sid", "f", "pilot_db", "rds_db"])
        return d.assign(proof=np.where(d.pilot_db > 15, "own 19 kHz pilot", np.where(d.rds_db > 10, "RDS at 57 kHz (mono station)", "none")))
    return cached("fm_truth", make, force)


def find_recording_meta(path: str) -> float:
    from .real import _open
    return _open(path).settings.sample_rate_hz


def channel(sid: str) -> np.ndarray:
    return np.load(OUT / "real" / f"{sid}.npy")


LONG_CAP = 2 ** 16                                 # samples: very wide signals get a shorter window (their symbols are short too)
DURATIONS_MS = (2, 5, 10, 20, 50, 100)


def _long_starts(y, fs, k):
    """The window starts the Inspector's burst-aligned selection takes (at most k, spread evenly)."""
    _, st, _ = sl.burst_windows(y, fs, 64)
    return st[np.unique(np.linspace(0, len(st) - 1, min(k, len(st))).astype(int))] if len(st) else st


def _real_job(j):
    sid, fs, k = j
    y = channel(sid)
    rows = []
    for st in _long_starts(y, fs, k):
        for name, n in [("4096", 4096)] + [(f"{d} ms", next_fast_len(int(round(d * 1e-3 * fs)))) for d in DURATIONS_MS]:
            if n < 1024 or st + n > len(y) or n > LONG_CAP:
                continue
            rows.append([sid, int(st), name, n, *lab.features_all(y[st:st + n], fs)])
    return rows


def real_windows(per_signal: int = 16, force: bool = False) -> pd.DataFrame:
    """Every real signal at the production window and at fixed durations, all starting where the Inspector starts them."""
    def make():
        S = real_signals()
        r = pmap(_real_job, [(s.sid, s.fs, per_signal) for s in S.itertuples()])
        d = pd.DataFrame(sum(r, []), columns=["sid", "start", "window", "n", *lab.ALL_NAMES])
        return S[["sid", "label", "session", "source", "obw", "fs"]].merge(d, on="sid")
    return cached("real_windows", make, force)


# ------------------------------------------------------------------ why real FM looks different: change one thing at a time
def pink_audio(rng, n: int, fs: float, corner: float = 500.0, top: float = 15e3) -> np.ndarray:
    """Programme-like audio: energy falls 6 dB per octave above `corner`, nothing above `top`."""
    f = np.fft.rfftfreq(n, 1 / fs)
    H = (f > 30) * (f < top) / np.sqrt(1 + (f / corner) ** 2)
    return np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * H, n)


def multiplex(rng, n: int, fs: float, stereo: float = 0.35, pilot: float = 0.09, rds: float = 0.03) -> np.ndarray:
    """FM stereo multiplex: (L+R) with 50 us pre-emphasis, 19 kHz pilot, (L-R) on 38 kHz, RDS on 57 kHz; peak ~1."""
    f = np.fft.rfftfreq(n, 1 / fs)
    pre = lambda a: np.fft.irfft(np.fft.rfft(a) * np.sqrt(1 + (2 * np.pi * f * 50e-6) ** 2), n)
    norm = lambda a: a / (np.percentile(np.abs(a), 99.9) + 1e-12)
    m, s = norm(pre(pink_audio(rng, n, fs))), norm(pre(pink_audio(rng, n, fs)))
    t = np.arange(n) / fs
    bits = np.repeat(rng.choice([-1.0, 1.0], int(n / fs * 1187.5) + 2), int(np.ceil(fs / 1187.5)))[:n]
    return 0.9 * (1 - stereo) * m + pilot * np.sin(2 * np.pi * 19e3 * t) + 0.9 * stereo * s * np.sin(2 * np.pi * 38e3 * t) + rds * bits * np.sin(2 * np.pi * 57e3 * t)


def _fm_wave(msg_hz: np.ndarray, fs: float) -> dict:
    x = np.exp(2j * np.pi * np.cumsum(msg_hz) / fs)
    obw = lab.synth.obw99(x, fs)
    m = int(len(x) * 4 * obw / fs)
    return dict(label="WBFM", x=lab.resample_fft(x, m), on=np.ones(m, bool), fs=4 * obw, obw=obw)


def _fm_job(j):
    """One strong real station, stage by stage: its own I/Q; its demodulated programme put on a perfect transmitter and
    receiver; the same without anything above 15 kHz; then invented programmes."""
    sid, fs, obw = j
    y = channel(sid)
    snr = float(np.median([lab.stages(y[a:a + 4096], fs)["noise"] for a in range(0, 40960, 4096)]))
    snr = 10 * np.log10(np.mean(np.abs(y[:200000]) ** 2) / (snr * obw))
    rng = np.random.default_rng(_seed(sid))
    k = int(np.ceil(4e5 / fs))                                                      # room for the whole multiplex
    n = min(len(y), int(0.6 * fs))
    yb = lab.resample_fft(y[:n], n * k)
    F = np.fft.fftfreq(len(yb), 1 / (fs * k))
    yb = np.fft.ifft(np.fft.fft(yb) * (np.abs(F) < 1.1e5))
    fi = np.angle(yb[1:] * np.conj(yb[:-1])) * fs * k / 2 / np.pi
    fi = np.clip(fi - np.median(fi), -1e5, 1e5)                                     # clicks out
    lp = lambda v, top: np.fft.irfft(np.fft.rfft(v) * (np.fft.rfftfreq(len(v), 1 / (fs * k)) < top), len(v))
    fsb, nb = fs * k, len(fi)
    msg = lp(fi, 60e3)
    rms = msg.std()
    tr = lab.synth.audio(rng, nb, fsb, 15e3)
    V = {"1 real I/Q": None, "2 its programme, perfect radio": msg, "3 its mono sound only": lp(fi, 15e3), "4 invented stereo multiplex": multiplex(rng, nb, fsb),
         "5 invented mono, falling spectrum": pink_audio(rng, nb, fsb), "6 dataset's audio": tr}
    rows = []
    spec = {}
    for name, m in V.items():
        if m is None:
            z, f = y, fs
        else:
            m = m * rms / m.std() if name[0] in "456" else m                       # same rms deviation as the station
            w = _fm_wave(m, fsb)
            z, f = lab.receive(w, min(snr, 45), 1), w["fs"]
            P = np.abs(np.fft.rfft((m - m.mean()) * np.hanning(len(m)))) ** 2
            fr = np.fft.rfftfreq(len(m), 1 / fsb)
            spec[name] = [float(np.interp(q, np.cumsum(P) / P.sum(), fr)) for q in (.5, .9)]
        for a in range(0, min(len(z), 16 * 8192) - 4096, 8192):
            rows.append([sid, snr, name, a, rms, *spec.get(name, [np.nan, np.nan]), f, *lab.features_all(z[a:a + 4096], f)])
    return rows


def fm_causes(force: bool = False) -> pd.DataFrame:
    def make():
        W = real_windows()
        w = W[(W.label == "WBFM") & (W.window == "4096")].groupby("sid").snr_est_db.median()
        S = real_signals().set_index("sid")
        r = pmap(_fm_job, [(s, S.loc[s, "fs"], S.loc[s, "obw"]) for s in w[w >= 25].index], 6)
        return pd.DataFrame(sum(r, []), columns=["sid", "snr", "variant", "start", "rms_dev", "msg_p50", "msg_p90", "fs", *lab.ALL_NAMES])
    return cached("fm_causes", make, force)


# ------------------------------------------------------------------ two windows: short (4096) and fixed duration
LONG_MS = (5, 20, 50)


def _pool_job(j):
    label, group, split, i, imp = j
    rng = np.random.default_rng(_seed("pool", label, group, i))
    with lab.length(2 ** 17):
        x, m = lab.synth.make_example(label, rng, imp=imp)
    fs = m["fs_hz"]
    out = []
    for name, n in [("4096", 4096)] + [(f"{d} ms", min(next_fast_len(max(1024, round(d * 1e-3 * fs))), LONG_CAP)) for d in LONG_MS]:
        out.append([f"{label}-{group}-{i}", label, f"{label}-{group}", split, m["snr_db"], fs, m["obw_hz"], name, n, *lab.features_all(x[:n], fs)])
    return out


def pool(groups: int = 50, per_group: int = 10, force: bool = False) -> pd.DataFrame:
    """Longer controlled signals from the dataset's generators (the 4096-sample dataset cannot answer questions about longer
    windows): every signal measured at 4096 samples and at LONG_MS. 70 % of the groups to fit, 30 % to score."""
    def make():
        jobs = []
        for c in CLASSES:
            for g in range(groups):
                imp = lab.synth.group_impairments(np.random.default_rng(_seed("imp", c, g)))
                jobs += [(c, g, "train" if g < 0.7 * groups else "val", i, imp) for i in range(per_group)]
        r = pmap(_pool_job, jobs, 10, 4)
        return pd.DataFrame(sum(r, []), columns=["id", "label", "group", "split", "snr_db", "fs_hz", "obw_hz", "window", "n", *lab.ALL_NAMES])
    return cached("pool", make, force)


def dual(d: pd.DataFrame, key: list[str], long: str, cols: list[str]) -> pd.DataFrame:
    """The 4096 rows with `cols` replaced by their value from the window max(4096 samples, `long`)."""
    a = d[d.window == "4096"].set_index(key).copy()
    b = d[d.window == long].set_index(key)
    b = b[b.n > 4096]
    i = a.index.intersection(b.index)
    a.loc[i, cols] = b.loc[i, cols]
    return a.reset_index()


# ------------------------------------------------------------------ models (frozen configuration) and scores
THREADS = max(2, min(10, (os.cpu_count() or 4) - 4))


def fit(d: pd.DataFrame, cols: list[str], seed: int = 0):
    from . import benchmark as bm
    t = d[d.split == "train"]
    m = bm._xgb({"max_depth": 4, "learning_rate": 0.05})
    m.est.set_params(random_state=seed, n_jobs=THREADS)
    return m.fit(t[cols].to_numpy(np.float32), t.label.astype(str).to_numpy())


def score(m, d: pd.DataFrame, cols: list[str]) -> dict:
    from sklearn.metrics import f1_score
    v = d[d.split == "val"]
    P = m.predict_proba(v[cols].to_numpy(np.float32))
    pred, y = m.classes_[P.argmax(1)], v.label.astype(str).to_numpy()
    hi = (v.snr_db >= 10).to_numpy()
    return {"macro F1": f1_score(y, pred, average="macro"), "accuracy": np.mean(pred == y), "accuracy ≥10 dB": np.mean(pred[hi] == y[hi]),
            "log loss": float(-np.mean(np.log(P[np.arange(len(y)), np.searchsorted(m.classes_, y)] + 1e-9)))}


def real_decisions(m, W: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """The production vote (same window filter, same thresholds, no distance check) with model m on real 4096 windows."""
    rows = []
    P_all = m.predict_proba(W[cols].to_numpy(np.float32))
    for sid, i in W.groupby("sid", sort=False).indices.items():
        w = W.iloc[i]
        valid = (w.snr_est_db >= sl.VALID_SNR_DB).to_numpy()
        r = sl.aggregate(P_all[i], m.classes_, valid)
        lab_ = w.label.iloc[0]
        k = list(m.classes_).index(lab_)
        rows.append({"sid": sid, "label": lab_, "session": w.session.iloc[0], "decision": r.decision, "top": r.model_top, "score": r.confidence,
                     "p_true": float(P_all[i][valid][:, k].mean()) if valid.any() else np.nan,
                     "window_acc": float(np.mean(m.classes_[P_all[i][valid].argmax(1)] == lab_)) if valid.any() else np.nan,
                     "outcome": "right" if r.decision == lab_ else "unknown" if r.decision == sl.UNKNOWN else "wrong"})
    return pd.DataFrame(rows)


def auc(a: np.ndarray, b: np.ndarray) -> float:
    """Probability that a value of a exceeds one of b, folded to 0.5 (useless) .. 1 (perfect), one feature alone."""
    from scipy.stats import rankdata
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = rankdata(np.r_[a, b])
    u = (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
    return float(max(u, 1 - u))


# ------------------------------------------------------------------ importance, redundancy, feature sets
def importance(force: bool = False) -> pd.DataFrame:
    """The production features one by one: what the frozen model uses (gain; loss of validation accuracy when a column is
    shuffled), what each carries alone, and what is lost when the model is refitted without it (one refit each)."""
    def make():
        import joblib
        from sklearn.feature_selection import mutual_info_classif
        d = dataset()
        v = d[d.split == "val"]
        m = joblib.load(ML_DIR / "models" / "xgb_synthetic_v1.joblib")
        X, y = v[CLASSIFIER_FEATURES].to_numpy(np.float32), v.label.astype(str).to_numpy()
        base = np.mean(m.predict(X) == y)
        rng = np.random.default_rng(0)
        mi = mutual_info_classif(X, y, random_state=0) / np.log(2)
        full = np.mean([score(fit(d, CLASSIFIER_FEATURES, s), d, CLASSIFIER_FEATURES)["macro F1"] for s in range(3)])
        rows = []
        for k, f in enumerate(CLASSIFIER_FEATURES):
            drop = []
            for _ in range(3):
                Z = X.copy()
                Z[:, k] = rng.permutation(Z[:, k])
                drop.append(base - np.mean(m.predict(Z) == y))
            c = [g for g in CLASSIFIER_FEATURES if g != f]
            without = score(fit(d, c), d, c)["macro F1"]
            rows.append([f, float(m.est.feature_importances_[k]), 100 * np.mean(drop), mi[k], 100 * (without - full)])
        return pd.DataFrame(rows, columns=["feature", "gain", "shuffle_loss_pts", "mutual_info_bits", "refit_change_pts"])
    return cached("importance", make, force)


PAIRS = [("GFSK", "GMSK"), ("GFSK", "2FSK"), ("QPSK", "16QAM"), ("BPSK", "QPSK"), ("QPSK", "OFDM"), ("WBFM", "NBFM"), ("WBFM", "GFSK"), ("NBFM", "AM"), ("AM", "OOK"), ("OFDM", "Noise")]


def separation(d: pd.DataFrame, cols: list[str], min_snr: float = 10.0) -> pd.DataFrame:
    """How well one feature alone separates two classes (auc, 0.5 useless .. 1 perfect), signals at min_snr and above."""
    e = d[(d.snr_db >= min_snr) | (d.label == "Noise")]
    g = {c: x for c, x in e.groupby("label")}
    return pd.DataFrame({f"{a} / {b}": {f: auc(g[a][f], g[b][f]) for f in cols} for a, b in PAIRS})


# Feature sets under test. Chosen from sections 3-8 (formula, robustness, redundancy, synthetic separation), before any real score.
KEEP = ["snr_est_db", "carrier_frac", "bw26_over_obw", "env_kurtosis", "papr_db", "if_std_norm", "if_kurtosis"]
CORRECTED = {"spec_flatness": "flat_obw", "spec_peakiness_db": None, "spec_symmetry": None, "on_off_db": None, "env_cv": "m4c", "sigma_aa": None, "if_bimodality": None,
             "if_settled_frac": "settled_obw", "sigma_dp": "sigma_dp_block", "sigma_ap": None, "line2_db": "c20_line", "line4_db": "c40_line", "line8_db": None,
             "c42_norm": "c42c", "env_line_db": "clk_frac"}
NEW = ["phase_inc", "phase_slope", "fm_p50", "fm_p90", "env_p50", "fsk_clk", "x2_pair", "sync_m4"]
SETS: dict[str, list[str]] = {
    "A  production (22)": CLASSIFIER_FEATURES,
    "B  A without duplicates (14)": [f for f in CLASSIFIER_FEATURES if f not in ("spec_symmetry", "on_off_db", "sigma_aa", "if_bimodality", "sigma_ap", "spec_peakiness_db", "line8_db", "env_kurtosis")],
    "C  corrected (15)": KEEP + [v for v in CORRECTED.values() if v],
    "D  corrected + new (23)": KEEP + [v for v in CORRECTED.values() if v] + NEW,
    "E  A + new (30)": CLASSIFIER_FEATURES + NEW,
}


def _compare(d: pd.DataFrame, sets: dict[str, list[str]], W: pd.DataFrame, seeds: int):
    rows, dec = [], []
    for name, cols in sets.items():
        for s in range(seeds):
            m = fit(d, cols, s)
            r = real_decisions(m, W, cols)
            fm = r[r.label == "WBFM"]
            rows.append({"set": name, "seed": s, "features": len(cols), **score(m, d, cols), **{f"FM {k}": int((fm.outcome == k).sum()) for k in ("right", "unknown", "wrong")},
                         "FM window accuracy": fm.window_acc.mean(), "other right": int((r[r.label != "WBFM"].outcome == "right").sum()), "other": int((r.label != "WBFM").sum())})
            dec.append(r.assign(set=name, seed=s))
    return pd.DataFrame(rows), pd.concat(dec)


def sets(seeds: int = 5, force: bool = False) -> pd.DataFrame:
    """Every feature set: fitted on the dataset's train split with the frozen configuration, scored on its validation split and
    on the real signals (production vote and thresholds)."""
    def make():
        W = real_windows()
        a, b = _compare(dataset(), SETS, W[W.window == "4096"], seeds)
        b.to_csv(OUT / "sets_decisions.csv", index=False)
        return a
    return cached("sets", make, force)


PHASE = ["sigma_dp", "sigma_ap"]
TIME_A = PHASE + ["if_std_norm", "if_kurtosis", "if_bimodality", "if_settled_frac", "line2_db", "line4_db", "line8_db", "env_line_db"]
TIME_D = ["sigma_dp_block", "phase_inc", "phase_slope", "fm_p50", "fm_p90", "fsk_clk", "clk_frac", "c20_line", "c40_line", "x2_pair", "sync_m4", "settled_obw", "if_std_norm", "if_kurtosis"]
_A, _D = SETS["A  production (22)"], SETS["D  corrected + new (23)"]
DUAL = {"A, 4096 samples": (_A, None, []), "A, phase from 5 ms": (_A, "5 ms", PHASE), "A, phase from 20 ms": (_A, "20 ms", PHASE), "A, phase from 50 ms": (_A, "50 ms", PHASE),
        "A, all time features from 20 ms": (_A, "20 ms", TIME_A), "A, everything from 20 ms": (_A, "20 ms", _A),
        "D, 4096 samples": (_D, None, []), "D, time features from 5 ms": (_D, "5 ms", TIME_D), "D, time features from 20 ms": (_D, "20 ms", TIME_D),
        "D, time features from 50 ms": (_D, "50 ms", TIME_D)}


def dual_sets(seeds: int = 3, force: bool = False) -> pd.DataFrame:
    """One window or two: fitted and scored on the pool (same signals, same configuration), then on the real signals. The long
    window is max(4096 samples, the duration) and starts where the short one starts; the vote is unchanged."""
    def make():
        P, W, out = pool(), real_windows(), []
        for name, (cols, long, repl) in DUAL.items():
            p = dual(P, ["id"], long, repl) if long else P[P.window == "4096"]
            w = dual(W, ["sid", "start"], long, repl) if long else W[W.window == "4096"]
            out.append(_compare(p, {name: cols}, w, seeds)[0])
        return pd.concat(out)
    return cached("dual_sets", make, force)


# ------------------------------------------------------------------ formulas against textbook values
def theory(n: int = 4096, snr: float = 45.0) -> pd.DataFrame:
    """Signals whose feature values can be worked out on paper, measured with the production extractor."""
    fs, t = 100e3, np.arange(n) / 100e3
    rng = np.random.default_rng(0)
    noise = lambda k: (rng.standard_normal(k) + 1j * rng.standard_normal(k)) / np.sqrt(2)
    m, fa, beta = 0.6, 1500.0, 12.0
    am, fm = 1 + m * np.cos(2 * np.pi * fa * t), np.exp(1j * beta * np.sin(2 * np.pi * 400 * t))
    line = 10 * np.log10(2 * n / 3)                                       # Hann line over mean: (N/2)^2 / (3N/8)
    q = lab.waveform("QPSK", 3, n, 4.0, bursty=False)
    b = lab.waveform("BPSK", 3, n, 4.0, bursty=False)
    env = lambda a: float(np.std(np.abs(a)) / np.mean(np.abs(a)))
    ray = np.sqrt(4 / np.pi - 1)
    band = lab.resample_fft(noise(n // 4), n)
    cases = [
        ("steady carrier", np.ones(n) + 0j, fs, {"env_cv": 0, "carrier_frac": 1, "line2_db": line, "line4_db": line, "c42_norm": -2}),
        ("carrier, off centre", np.exp(2j * np.pi * .03 * fs * t), fs, {"line2_db": line, "c42_norm": -2}),
        ("AM, one tone, depth 0.6", am + 0j, fs, {"carrier_frac": 1 / (1 + m ** 2 / 2), "env_cv": m / np.sqrt(2), "env_kurtosis": 1.5, "sigma_aa": m * np.sqrt(.5 - 4 / np.pi ** 2),
                                                 "papr_db": 10 * np.log10((1 + m) ** 2 / (1 + m ** 2 / 2)), "sigma_dp": 0}),
        ("FM, one tone, index 12", fm, fs, {"env_cv": 0, "if_kurtosis": 1.5, "if_bimodality": 1 / 1.5, "sigma_dp": beta / np.sqrt(2), "sigma_ap": beta * np.sqrt(.5 - 4 / np.pi ** 2), "c42_norm": -1}),
        ("QPSK, shaped pulses", q["x"], q["fs"], {"env_cv": env(q["x"]), "c42_norm": np.mean(np.abs(q["x"]) ** 4) / np.mean(np.abs(q["x"]) ** 2) ** 2 - 2}),
        ("BPSK, no offset", b["x"], b["fs"], {"c42_norm": np.mean(np.abs(b["x"]) ** 4) / np.mean(np.abs(b["x"]) ** 2) ** 2 - 3}),
        ("BPSK, offset 3 % of OBW", b["x"] * np.exp(2j * np.pi * .03 * b["obw"] * np.arange(n) / b["fs"]), b["fs"], {"c42_norm": np.mean(np.abs(b["x"]) ** 4) / np.mean(np.abs(b["x"]) ** 2) ** 2 - 3}),
        ("noise-like signal (OFDM limit)", band / np.sqrt(np.mean(np.abs(band) ** 2)), fs, {"env_cv": ray, "env_kurtosis": 3.245, "papr_db": 10 * np.log10(np.log(1000)), "c42_norm": 0}),
        ("noise only", None, fs, {"env_cv": ray, "env_kurtosis": 3.245, "c42_norm": 0, "airtime": 1})]
    rows = []
    for name, x, f, want in cases:
        y = noise(n) if x is None else x + 10 ** (-snr / 20) * noise(n)
        got = lab.base_features(lab.stages(y, f))
        rows += [{"signal": name, "feature": k, "on paper": float(v), "measured": got[k]} for k, v in want.items()]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ which features make real FM fail: exchange one group
GROUPS = {"level": ["snr_est_db", "on_off_db"], "spectrum": ["spec_flatness", "carrier_frac", "bw26_over_obw", "spec_symmetry", "spec_peakiness_db"],
          "envelope": ["env_cv", "env_kurtosis", "papr_db", "sigma_aa", "c42_norm"], "frequency": ["if_std_norm", "if_kurtosis", "if_bimodality", "if_settled_frac"],
          "phase": ["sigma_dp", "sigma_ap"], "spectral lines": ["line2_db", "line4_db", "line8_db", "env_line_db"]}


def swap(seed: int = 0, force: bool = False) -> pd.DataFrame:
    """The frozen model on real FM, with ONE group of features replaced by values of synthetic FM (15 dB and above). If the
    answers get better, that group was what made real FM look wrong."""
    def make():
        import joblib
        m = joblib.load(ML_DIR / "models" / "xgb_synthetic_v1.joblib")
        W, d = real_windows(), dataset()
        W = W[(W.window == "4096") & (W.label == "WBFM")]
        t = d[(d.label == "WBFM") & (d.snr_db >= 15) & (d.split == "train")]
        rows = []
        for name, g in {"nothing": [], **GROUPS}.items():
            for s in range(1 if not g else 5):
                w = W.copy()
                w[g] = t[g].iloc[np.random.default_rng(seed + s).integers(0, len(t), len(w))].to_numpy()
                r = real_decisions(m, w, CLASSIFIER_FEATURES)
                rows.append([name, s, *[int((r.outcome == k).sum()) for k in ("right", "unknown", "wrong")], r.window_acc.mean()])
        return pd.DataFrame(rows, columns=["replaced", "seed", "right", "unknown", "wrong", "window_acc"])
    return cached("swap", make, force)


def distance_share() -> pd.DataFrame:
    """What the unlike-training distance of real FM is made of: median distance to the WBFM class with all features, and with one group set to
    the class average."""
    from .ood import OODGuard
    z = np.load(ML_DIR / "models" / "xgb_synthetic_v1_ood.npz", allow_pickle=True)
    g = OODGuard(z["classes"], [str(f) for f in z["features"]], z["mu0"], z["sd0"], z["loc"], z["prec"], z["wq"], z["thr"])
    W = real_windows()
    F = W[(W.window == "4096") & (W.label == "WBFM") & (W.snr_est_db >= 6)][FEATURE_NAMES].to_numpy(float)
    mean = g.loc[g._i["WBFM"]] * g.sd0 + g.mu0
    rows = [["nothing", float(np.median(g.window_distance(F, "WBFM")))]]
    for name, cols in GROUPS.items():
        Q = F.copy()
        for c in cols:
            Q[:, FEATURE_NAMES.index(c)] = mean[g.features.index(c)]
        rows.append([name, float(np.median(g.window_distance(Q, "WBFM")))])
    return pd.DataFrame(rows, columns=["set to the training average", "distance"])


# ------------------------------------------------------------------ which additions earn their place, what can go
_E = SETS["E  A + new (30)"]
GO = ["spec_symmetry", "on_off_db", "sigma_ap", "sigma_aa", "if_bimodality"]            # no modulation information, or a copy of another feature
_F = [f for f in _E if f not in GO]
_swap = lambda cols, **m: [m.get(c, c) for c in cols]
LADDER = {"E  A + new (30)": _E, "F  E without 5 copies (25)": _F, "G  F, phase per block (25)": _swap(_F, sigma_dp="sigma_dp_block"),
          "H  G, C42 at the best offset (25)": _swap(_F, sigma_dp="sigma_dp_block", c42_norm="c42c"),
          "I  H, lines as fractions (25)": _swap(_F, sigma_dp="sigma_dp_block", c42_norm="c42c", line2_db="c20_line", line4_db="c40_line", line8_db="line1_frac", env_line_db="clk_frac"),
          "J  H without the SNR (24)": [f for f in _swap(_F, sigma_dp="sigma_dp_block", c42_norm="c42c") if f != "snr_est_db"]}


def additions(force: bool = False) -> pd.DataFrame:
    """The production set plus ONE new feature, and plus all but one."""
    def make():
        W = real_windows()
        s = {f"A + {f}": CLASSIFIER_FEATURES + [f] for f in NEW} | {f"E - {f}": [c for c in _E if c != f] for f in NEW}
        return _compare(dataset(), s, W[W.window == "4096"], 1)[0]
    return cached("additions", make, force)


def ladder(seeds: int = 3, force: bool = False) -> pd.DataFrame:
    def make():
        W = real_windows()
        a, b = _compare(dataset(), LADDER, W[W.window == "4096"], seeds)
        b.to_csv(OUT / "ladder_decisions.csv", index=False)
        return a
    return cached("ladder", make, force)


# ------------------------------------------------------------------ diagnostic: is it the window, or the training programme?
_I = LADDER["I  H, lines as fractions (25)"]
TIME_I = ["sigma_dp_block", "phase_inc", "phase_slope", "fm_p50", "fm_p90", "fsk_clk", "clk_frac", "c20_line", "c40_line", "line1_frac", "x2_pair", "sync_m4", "if_std_norm",
          "if_kurtosis", "if_settled_frac"]


def radio(rng) -> "lab.synth.Clean":
    """FM broadcast as the standard describes it (nothing taken from our recordings): multiplex power within 3 dB of the
    ITU-R BS.412 reference (19 kHz rms deviation), never beyond 75 kHz, 19 kHz pilot at 8-10 % of 75 kHz, stereo difference on 38 kHz,
    RDS on 57 kHz, 50 us pre-emphasis; programme spectra from speech-like to bright, sometimes mono."""
    n, fs = lab.synth.N, rng.uniform(3.5, 5.5) * rng.uniform(110e3, 190e3)
    f = np.fft.rfftfreq(n, 1 / fs)
    pre = np.sqrt(1 + (2 * np.pi * f * 50e-6) ** 2)
    norm = lambda a: a / (np.percentile(np.abs(a), 99.9) + 1e-12)
    prog = lambda: norm(np.fft.irfft(np.fft.rfft(pink_audio(rng, n, fs, 10 ** rng.uniform(2.3, 3.5))) * pre, n))
    t, stereo = np.arange(n) / fs, rng.random() < 0.85
    m, sub = prog(), 0.0
    if stereo:
        d = rng.uniform(0, 0.5)
        m = (1 - d) * m + d * prog() * np.sin(4 * np.pi * 19e3 * t)
        sub = rng.uniform(.08, .10) * np.sin(2 * np.pi * 19e3 * t)
        bits = np.repeat(rng.choice([-1.0, 1.0], int(n / fs * 1187.5) + 2), int(np.ceil(fs / 1187.5)))[:n]
        sub = sub + (rng.random() < .8) * rng.uniform(.027, .1) * bits * np.sin(6 * np.pi * 19e3 * t)
    dev = 19e3 * 10 ** (rng.uniform(-3, 3) / 20)
    m = np.clip(m / m.std() * dev + 75e3 * sub, -75e3, 75e3)
    return lab.synth.Clean(np.exp(2j * np.pi * np.cumsum(m) / fs), fs, np.ones(n, bool), {"rms_deviation_hz": dev, "stereo": bool(stereo)})


def _radio_job(j):
    old, lab.synth.GENERATORS["WBFM"] = lab.synth.GENERATORS["WBFM"], radio
    try:
        return _pool_job(j)
    finally:
        lab.synth.GENERATORS["WBFM"] = old


def pool_radio(groups: int = 50, per_group: int = 10, force: bool = False) -> pd.DataFrame:
    """The pool's WBFM signals again (same receiver conditions), modulated by radio() instead of the dataset's audio."""
    def make():
        jobs = []
        for g in range(groups):
            imp = lab.synth.group_impairments(np.random.default_rng(_seed("imp", "WBFM", g)))
            jobs += [("WBFM", g, "train" if g < 0.7 * groups else "val", i, imp) for i in range(per_group)]
        return pd.DataFrame(sum(pmap(_radio_job, jobs, 6, 4), []), columns=["id", "label", "group", "split", "snr_db", "fs_hz", "obw_hz", "window", "n", *lab.ALL_NAMES])
    return cached("pool_radio", make, force)


PHASE_I = ["sigma_dp_block", "phase_inc", "phase_slope", "fm_p50", "fm_p90"]


def programme(seeds: int = 2, force: bool = False) -> pd.DataFrame:
    """Window x training programme x feature set, on the pool and on the real signals."""
    def make():
        P0, W, out, dec = pool(), real_windows(), [], []
        P1 = pd.concat([P0[P0.label != "WBFM"], pool_radio()])
        for prog, P in (("dataset's audio", P0), ("broadcast programme", P1)):
            for fs_, cols, times, phase in (("A", _A, TIME_A, PHASE), ("I", _I, TIME_I, PHASE_I)):
                for name, repl in (("4096", []), ("phase from 20 ms", phase), ("all time features from 20 ms", times)):
                    p = dual(P, ["id"], "20 ms", repl) if repl else P[P.window == "4096"]
                    w = dual(W, ["sid", "start"], "20 ms", repl) if repl else W[W.window == "4096"]
                    r, q = _compare(p, {fs_: cols}, w, seeds)
                    out.append(r.assign(programme=prog, window=name))
                    dec.append(q.assign(programme=prog, window=name))
        pd.concat(dec).to_csv(OUT / "programme_decisions.csv", index=False)
        return pd.concat(out)
    return cached("programme", make, force)
