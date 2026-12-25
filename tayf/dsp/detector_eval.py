"""Validation of the detector pipeline against known truth (notebook 04_detector_validation).

Measures only: the detector, tracker and thresholds are used exactly as the app uses them
(tayf.dsp.engine.detect_recording / DetectionEngine / detect). Variants for ablations go through their public
parameters (DetectorConfig, nfft, hold=False, shorter spectra), never through changed code.

SNR scale used everywhere ("SNR per bin"):
    SNR = P_on / (N0 * max(OBW, RBW))
power while transmitting, over the noise in the signal's own 99 % bandwidth, or in one FFT bin's
resolution bandwidth for signals narrower than that. For a flat signal it is the height of its spectrum over the
noise, so it compares directly with the detector's 6 dB rule. The detector sees signal PLUS noise:
measured level over the floor = 10 log10(1 + SNR).
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
from scipy import fft as sfft

from ..core.models import IQBlock, ReceiverSettings, SpectrumFrame
from ..core.sigmf_io import SigMFRecording
from ..paths import DATA_DIR
from ..receiver.profile import load_profile
from . import track as _track
from .ble import SPS, find_packets
from .detect import DetectorConfig, detect
from .engine import NFFT, STEP_S, DetectionEngine, block_len, detect_recording, merge_intervals, tiles

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
FC = 100e6


def pmap(fn, jobs, workers: int | None = None) -> list:
    """Run fn over jobs in processes (order kept)."""
    jobs = list(jobs)
    workers = workers or max(1, min(8, (os.cpu_count() or 4) // 2))
    if workers == 1 or len(jobs) < 2:
        return [fn(j) for j in jobs]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(fn, jobs, chunksize=max(1, len(jobs) // (8 * workers))))


# ------------------------------------------------------------------ signals with known truth
def _place(x: np.ndarray, fs_lo: float, n: int, fs: float, offset: float) -> np.ndarray:
    """Band-limited upsampling of x (rate fs_lo) to n samples at fs, moved to `offset` (one FFT, no filter skirts)."""
    X, m = sfft.fft(x), len(x)
    Y = np.zeros(n, np.complex64)
    k = np.fft.fftfreq(m, 1 / m).astype(int) + int(round(offset * n / fs))
    ok = np.abs(k) < n // 2                                   # what falls outside the span is not received
    Y[k[ok] % n] = X[ok]
    return (sfft.ifft(Y) * (n / m)).astype(np.complex64)


def _rrc(sym: np.ndarray, sps: int, beta: float) -> np.ndarray:
    n = len(sym) * sps
    x = np.zeros(n, complex)
    x[::sps] = sym
    f = np.abs(np.fft.fftfreq(n, 1 / sps))
    H = np.where(f <= (1 - beta) / 2, 1.0, np.where(f >= (1 + beta) / 2, 0.0,
                 np.cos(np.pi / (2 * beta) * (f - (1 - beta) / 2))))
    return np.fft.ifft(np.fft.fft(x) * H)


def waveform(kind: str, bw: float, n: int, fs: float, rng) -> tuple[np.ndarray, float]:
    """(complex samples, their rate) of a continuous signal of roughly bandwidth bw."""
    T = n / fs
    if kind == "tone":
        return np.ones(max(16, int(T * 2000)), np.complex64), max(16, int(T * 2000)) / T
    if kind in ("flat", "bell"):                              # noise-like: rectangular or bell-shaped spectrum
        fl = min(fs, 2 * bw) if kind == "flat" else min(fs, 5 * bw)
        m = int(T * fl)
        f = np.fft.fftfreq(m, T / m)
        H = (np.abs(f) <= bw / 2) if kind == "flat" else np.exp(-0.5 * (f / (bw / 4)) ** 2)
        return np.fft.ifft((rng.normal(size=m) + 1j * rng.normal(size=m)) * H), m / T
    if kind == "qpsk":
        r = bw / 1.25
        sym = np.exp(1j * (np.pi / 4 + np.pi / 2 * rng.integers(0, 4, int(T * r) + 1)))
        x = _rrc(sym, 4, 0.25)
        return x, 4 * r
    if kind == "ofdm":                                        # 802.11g numerology scaled to bw (52 of 64 carriers)
        sp = bw / 52.8
        k = np.r_[-26:0, 1:27]
        ns = int(T * sp / 1.25) + 1
        X = np.zeros((ns, 64), complex)
        X[:, k] = np.exp(1j * (np.pi / 4 + np.pi / 2 * rng.integers(0, 4, (ns, 52))))
        x = np.fft.ifft(X, axis=1)
        return np.concatenate([x[:, -16:], x], 1).ravel(), 64 * sp
    fl = min(fs, 8 * bw)                                      # frequency-modulated kinds
    m = int(T * fl)
    if kind == "fm":                                          # speech/music-like audio, Carson bandwidth ~ bw
        aud, dev = 15e3 * bw / 200e3, 85e3 * bw / 200e3 / 2.5
        f = np.fft.rfftfreq(m, 1 / fl)
        a = np.fft.irfft((rng.normal(size=len(f)) + 1j * rng.normal(size=len(f))) * (f < aud) / (1 + (f / (aud / 5)) ** 2), m)
        inst = np.clip(a / a.std(), -2.5, 2.5) * dev
    elif kind in ("gfsk", "fsk2"):                            # BLE-like (h 0.5) or two separate tones (h 6)
        h = 0.5 if kind == "gfsk" else 6.0
        r = bw / (1.05 if kind == "gfsk" else h + 1.5)
        b = 2 * rng.integers(0, 2, int(T * r) + 2) - 1
        inst = b[(np.arange(m) / fl * r).astype(int)].astype(float) * h * r / 2
        if kind == "gfsk":
            s = fl / r * 0.1874 / 0.5
            inst = np.fft.irfft(np.fft.rfft(inst) * np.exp(-2 * (np.pi * np.fft.rfftfreq(m) * s) ** 2), m)
    else:
        raise ValueError(kind)
    return np.exp(2j * np.pi * np.cumsum(inst) / fl), fl


def obw99(x: np.ndarray, fl: float) -> tuple[float, float]:
    """(99 % occupied bandwidth, centre of it relative to 0) of a clean signal."""
    n = min(4096, len(x))
    seg = x[:len(x) // n * n].reshape(-1, n)[:400] * np.hanning(n)
    p = np.fft.fftshift((np.abs(np.fft.fft(seg, axis=1)) ** 2).mean(0))
    c = np.cumsum(p) / p.sum()
    f = (np.arange(n) - n // 2) * fl / n
    lo, hi = np.interp([0.005, 0.995], c, f)
    return float(hi - lo), float((hi + lo) / 2)


def rbw(fs: float, nfft: int = NFFT) -> float:
    return 1.5 * fs / nfft


def make(fs: float, dur: float, signals: list[dict], seed: int = 0, noise_dbfs: float = -40.0, floor=None,
         quantize: bool = False, impulses: list | None = None) -> tuple[np.ndarray, list[dict]]:
    """Noise + signals -> (samples, truth). A signal: {kind, f (offset, Hz), bw, snr, on: [[t0, t1], ...] or None,
    drift (Hz/s), echo (delay s, relative amplitude)}. floor(f_norm) -> dB shapes the noise (f_norm -0.5..0.5); impulses: [(t, dBFS), ...] one-sample clicks."""
    rng = np.random.default_rng(seed)
    n = sfft.next_fast_len(int(fs * dur))
    s0 = 10 ** (noise_dbfs / 20)
    x = np.empty(n, np.complex64)
    x.real, x.imag = (rng.standard_normal(n, np.float32) * np.float32(s0 / np.sqrt(2)) for _ in range(2))
    lvl = 0.0
    if floor is not None:
        g = 10 ** (floor(np.fft.fftfreq(n)) / 20).astype(np.float32)
        x = sfft.ifft(sfft.fft(x) * g).astype(np.complex64)
    n0 = s0 ** 2 / fs                                           # noise density before shaping
    truth = []
    for i, s in enumerate(signals):
        w, fl = waveform(s["kind"], s.get("bw", 0.0), n, fs, rng)
        w = w / np.sqrt(np.mean(np.abs(w) ** 2))
        bw, off = (0.0, 0.0) if s["kind"] == "tone" else obw99(w, fl)
        if floor is not None:
            lvl = float(floor(np.array([s["f"] / fs]))[0])
        p = 10 ** ((s["snr"] + lvl) / 10) * n0 * max(bw, rbw(fs))
        y = _place(w, fl, n, fs, s["f"])
        if s.get("drift"):
            t = np.arange(n) / fs
            y = y * np.exp(1j * np.pi * s["drift"] * t ** 2).astype(np.complex64)
        if s.get("echo"):                                       # one reflection: notches every 1/delay across the band
            d = int(round(s["echo"][0] * fs))
            y = (y + s["echo"][1] * np.roll(y, d)) / np.sqrt(1 + s["echo"][1] ** 2)
        on = s.get("on")
        if on is not None:
            g = np.zeros(n, np.float32)
            for a, b in on:                                     # cosine ramps (as transmitters do): a hard edge would splatter
                p0, p1 = int(a * fs), min(n, int(b * fs))
                r = max(2, min(int(50e-6 * fs), (p1 - p0) // 10))
                w = 0.5 - 0.5 * np.cos(np.pi * (np.arange(r) + 0.5) / r)
                g[p0:p1] = 1
                if p1 - p0 > 2 * r:
                    g[p0:p0 + r], g[p1 - r:p1] = w, w[::-1]
            y = y * g
        x += np.float32(np.sqrt(p)) * y
        truth.append({"id": i, "kind": s["kind"], "f": FC + s["f"] + off, "bw": bw, "snr": s["snr"],
                      "on": [[0.0, n / fs]] if on is None else [list(v) for v in on], "drift": s.get("drift", 0.0)})
    for t, db in impulses or []:
        x[int(t * fs)] += 10 ** (db / 20)
    if quantize:
        x = ((np.clip(np.round(x.real * 128), -128, 127) + 1j * np.clip(np.round(x.imag * 128), -128, 127)) / 128).astype(np.complex64)
    return x, truth


class ArrayRecording:
    """Samples in memory with the interface detect_recording needs."""
    raw_adc = False

    def __init__(self, x: np.ndarray, fs: float, fc: float = FC, hardware: str = "synthetic", name: str = "synthetic"):
        self.x, self.name, self.n_samples, self.duration_s = x, name, len(x), len(x) / fs
        self.settings = ReceiverSettings(fc, fs, hardware=hardware)
        self.raw_adc = "HackRF" in hardware

    def segments(self):
        return [(0, self.n_samples)]

    def discontinuities(self):
        return []

    def read(self, start: int, count: int) -> IQBlock:
        s = self.settings
        return IQBlock(self.x[start:start + count], s.sample_rate_hz, s.center_freq_hz,
                       T0 + timedelta(seconds=start / s.sample_rate_hz), start)


# ------------------------------------------------------------------ scoring
def _over(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def match(truth: list[dict], tracks: list[dict], df: float) -> dict:
    """One-to-one assignment by frequency. A track is a candidate for a truth when they share at least half of the
    narrower one (bands padded to 3 bins). Leftovers are named: a truth is 'merged' (its only track serves
    another truth) or 'missed'; a track is a 'fragment' (extra piece of a truth) or 'false' (no truth there)."""
    pad = 1.5 * df
    cand = {}
    for i, t in enumerate(truth):
        d = abs(t.get("drift", 0.0)) * (t["on"][-1][1] if t["on"] else 0)
        a0, a1 = t["f"] - max(t["bw"] / 2, pad), t["f"] + max(t["bw"] / 2, pad) + d
        for j, r in enumerate(tracks):
            m = max(0.0, pad - (r["f_hi_hz"] - r["f_lo_hz"]) / 2)
            b0, b1 = r["f_lo_hz"] - m, r["f_hi_hz"] + m
            if _over(a0, a1, b0, b1) >= 0.5 * min(a1 - a0, b1 - b0):
                cand[i, j] = abs(r["f_center_hz"] - t["f"]) + 0.25 * abs((b1 - b0) - (a1 - a0))
    pairs, ui, uj = [], set(), set()
    for (i, j), _ in sorted(cand.items(), key=lambda kv: kv[1]):
        if i not in ui and j not in uj:
            pairs.append((i, j)); ui.add(i); uj.add(j)
    ti, tj = {i for i, _ in cand}, {j for _, j in cand}
    return {"pairs": pairs, "missed": [i for i in range(len(truth)) if i not in ti],
            "merged": [i for i in ti if i not in ui], "fragment": [j for j in tj if j not in uj],
            "false": [j for j in range(len(tracks)) if j not in tj]}


def score(ms: list[dict]) -> dict:
    s = {k: sum(len(m[k]) for m in ms) for k in ("pairs", "missed", "merged", "fragment", "false")}
    tp, nt, nd = s["pairs"], s["pairs"] + s["missed"] + s["merged"], s["pairs"] + s["fragment"] + s["false"]
    p, r = tp / nd if nd else np.nan, tp / nt if nt else np.nan
    return {"truth": nt, "tracks": nd, "found": tp, **{k: s[k] for k in ("missed", "merged", "fragment", "false")},
            "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if tp else 0.0}


OLD = DetectorConfig(rejoin_medium=False)           # the detector sections 1-13 describe
NEW = dict(neighbours=True, floor_first=True, cfg=dict(rejoin_medium=True))      # the three fixes, as the app runs them


def _cfg(d: dict | None) -> DetectorConfig:
    return replace(OLD, **(d or {}))


def trace(rec, cfg: DetectorConfig | None = None, nfft: int = NFFT, block: int | None = None, hold: bool = True,
          profile: dict | None = None, t0: float = 0.0, dur: float | None = None, workers: int = 2,
          fragment_db: float | None = None, neighbours: bool = False, floor_first: bool = False) -> dict:
    """detect_recording's loop (same engine, same steps), keeping what it does not return: every step's raw detections
    and full presence intervals. block: samples per spectrum (the engine always uses block_len); hold=False: no peak-hold;
    neighbours, floor_first: the 2026-12-25 fixes (section 16); off by default so that sections 1-13 keep
    describing the detector they were written for. fragment_db: the tracker's 'weaker piece belongs to its neighbour' limit for this run only (99 = rule off)."""
    if fragment_db is not None:
        keep, _track.FRAGMENT_DB = _track.FRAGMENT_DB, fragment_db
        try:
            return trace(rec, cfg, nfft, block, hold, profile, t0, dur, workers, None, neighbours, floor_first)
        finally:
            _track.FRAGMENT_DB = keep
    eng, fs = DetectionEngine(cfg or OLD, nfft, floor_before_hold=floor_first), rec.settings.sample_rate_hz
    eng.tracker.keep_neighbours = neighbours
    n = block_len(fs, nfft) // 4 // 1024 * 1024 if block == "1/4" else block or block_len(fs, nfft)
    m = max(1, round(fs * STEP_S / n))
    hackrf = "HackRF" in (rec.settings.hardware or "") and rec.raw_adc
    a, b = int(t0 * fs), rec.n_samples if dur is None else min(rec.n_samples, int((t0 + dur) * fs))
    jobs = tiles(a, b, n, nfft)

    def spectrum(ab):
        blk = rec.read(ab[0], ab[1] - ab[0])
        return None if rec.raw_adc and eng.too_clipped(blk) else eng.frame(blk)

    steps, present, skipped, cost = [], {}, 0, 0.0
    with ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(jobs), 8 * m):
            got = list(zip(jobs[i:i + 8 * m], ex.map(spectrum, jobs[i:i + 8 * m])))
            for k in range(0, len(got), m):
                used = [(ab, f) for ab, f in got[k:k + m] if f is not None]
                skipped += len(got[k:k + m]) - len(used)
                if not used:
                    continue
                t = time.perf_counter()
                pairs = eng.process_step([f for _, f in used], profile, hackrf, hold=hold)
                cost += time.perf_counter() - t
                steps.append({"t": (used[0][0][0] / fs, used[-1][0][1] / fs), "dets": pairs})
                for tid, on in eng.on_now.items():
                    present.setdefault(tid, []).extend([used[q][0][0] / fs, used[q][0][1] / fs] for q in on)
    eng.tracker.close_all()
    tracks = [{**tr, "present_s": merge_intervals(present.get(tr["id"], []), gap=1e-6)} for tr in eng.tracker.take_closed()]
    tracks.sort(key=lambda t: -t["max_snr_db"])
    return {"tracks": tracks, "steps": steps, "blocks": len(jobs), "clipped_blocks": skipped, "detect_s": cost, "block_s": n / fs}


def seen_raw(f: float, bw: float, steps: list[dict], df: float) -> float:
    """Share of the steps in which the DETECTOR (before the tracker) had its own detection at f."""
    tol = max(bw / 4, 3 * df)
    return float(np.mean([any(abs(d.f_center_hz - f) <= tol for d, _ in s["dets"]) for s in steps])) if steps else 0.0


def run_scene(job: dict) -> dict:
    """One synthetic scene through the pipeline. job: make() arguments + cfg (DetectorConfig fields), nfft, block, hold, tag."""
    kw = {k: job[k] for k in ("fs", "dur", "signals", "seed", "noise_dbfs", "quantize", "impulses") if k in job}
    x, truth = make(**kw, floor=FLOORS[job["floor"]] if job.get("floor") else None)
    out = []
    for v in job.get("variants", [{}]):                       # the same samples through several settings
        o = {**{k: job[k] for k in ("cfg", "nfft", "block", "hold", "fragment_db", "neighbours", "floor_first") if k in job}, **v}
        nfft = o.get("nfft", NFFT)
        r = trace(ArrayRecording(x, job["fs"]), _cfg(o.get("cfg")), nfft, o.get("block"), o.get("hold", True), workers=1,
                  fragment_db=o.get("fragment_db"), neighbours=o.get("neighbours", False), floor_first=o.get("floor_first", False))
        df = job["fs"] / nfft
        raw = [seen_raw(t["f"], t["bw"], r["steps"], df) for t in truth]
        out.append({"tag": job.get("tag"), "variant": o.get("name", "current"), "truth": truth, "tracks": r["tracks"], "raw": raw,
                    "match": match(truth, r["tracks"], df), "fs": job["fs"], "dur": job["dur"], "block_s": r["block_s"]})
    return out if "variants" in job else out[0]


# noise-floor shapes (dB against normalised frequency -0.5..0.5)
FLOORS = {
    "flat": lambda u: 0 * u,
    "tilt 6 dB": lambda u: 6 * u,
    "tilt 12 dB": lambda u: 12 * u,
    "filter edges -6 dB": lambda u: -6 * np.clip((np.abs(u) - 0.35) / 0.15, 0, 1) ** 2,
    "ripple 2 dB, 4 periods": lambda u: 1.0 * np.sin(2 * np.pi * 4 * u),
    "ripple 4 dB, 16 periods": lambda u: 2.0 * np.sin(2 * np.pi * 16 * u),
    "step 4 dB": lambda u: 4.0 * (u > 0.1),
    "step 8 dB": lambda u: 8.0 * (u > 0.1),
}


# ------------------------------------------------------------------ spectra with known statistics (stage experiments)
def noise_spectrum(rng, k_eff: float, nfft: int = NFFT, floor_db=0.0, n_held: int = 1) -> np.ndarray:
    """Linear bin powers of averaged noise, Gamma(k_eff), as the maximum of n_held of them (peak-hold)."""
    x = rng.gamma(k_eff, 1 / k_eff, (n_held, nfft)).max(0) if n_held > 1 else rng.gamma(k_eff, 1 / k_eff, nfft)
    return x * 10 ** (np.asarray(floor_db) / 10)


def as_frame(p: np.ndarray, fs: float, n_avg: int, fc: float = FC) -> SpectrumFrame:
    n = len(p)
    return SpectrumFrame(np.fft.fftshift(np.fft.fftfreq(n, 1 / fs)) + fc, (10 * np.log10(p)).astype(np.float32),
                         rbw(fs, n), fc, T0, 0.0, n_avg)


def frames_of(x: np.ndarray, fs: float, nfft: int = NFFT, block: int | None = None) -> list[SpectrumFrame]:
    """The engine's spectra of x (block: samples per spectrum, default the engine's)."""
    rec, eng, n = ArrayRecording(x, fs), DetectionEngine(nfft=nfft), block or block_len(fs, nfft)
    return [eng.frame(rec.read(a, n)) for a in range(0, len(x) - n + 1, n - nfft // 2)]


# ------------------------------------------------------------------ random scenes
BW = {"tone": (0, 0), "flat": (10e3, 1.5e6), "qpsk": (20e3, 1e6), "fm": (12e3, 200e3), "gfsk": (200e3, 1.2e6),
      "fsk2": (20e3, 200e3), "ofdm": (300e3, 9e6)}


def random_scene(seed: int, fs: float, dur: float = 0.6, n=(3, 9), snr=(3, 30), kinds=tuple(BW), min_gap: float = 0.3) -> list[dict]:
    """A crowded but separable scene: signals of random kind, width, SNR; a third of them bursts. The gap between
    neighbours is at least min_gap x the narrower one's width (and 8 bins). Widths up to 45 % of the span."""
    rng = np.random.default_rng(10_000 + seed)
    out, taken, target = [], [(-6 * fs / NFFT, 6 * fs / NFFT)], int(rng.integers(*n))
    for _ in range(200):
        if len(out) == target:
            break
        k = str(rng.choice(kinds))
        lo, hi = BW[k]
        hi = min(hi, 0.45 * fs)
        if hi < lo:
            continue
        bw = float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if hi else 0.0
        half = max(bw * 0.6, 3 * fs / NFFT)
        f = float(rng.uniform(-0.46 * fs + half, 0.46 * fs - half)) if half < 0.45 * fs else 0.0
        if any(f + half + max(8 * fs / NFFT, min_gap * min(2 * half, b - a)) > a and
               f - half - max(8 * fs / NFFT, min_gap * min(2 * half, b - a)) < b for a, b in taken):
            continue
        s = {"kind": k, "f": f, "bw": bw, "snr": float(rng.uniform(*snr))}
        if rng.random() < 1 / 3:
            d, t = float(np.exp(rng.uniform(np.log(1e-3), np.log(0.1)))), rng.uniform(0.0, 0.1)
            s["on"] = [[t, t + d]]
            if rng.random() < 0.5:                              # repeated
                p = d + float(np.exp(rng.uniform(np.log(5e-3), np.log(0.2))))
                s["on"] = [[a, a + d] for a in np.arange(t, dur - d, p)]
        out.append(s)
        taken.append((f - half, f + half))
    return out


# ------------------------------------------------------------------ real recordings
def fm_pilots(rec, t0: float = 2.0, dur: float = 4.0) -> list[dict]:
    """FM stations proven without the detector: each 100 kHz channel (+-75 kHz) is FM-demodulated and searched for the
    19 kHz stereo pilot. Every transmitter's pilot is off by its own fraction of a hertz (4 s resolve ~0.01 Hz), so channels
    showing the SAME pilot frequency within 300 kHz are one station: the one with the clearest pilot counts, the others are its
    skirts (or a relay) and are not proven."""
    s = rec.settings
    fs, fc = s.sample_rate_hz, s.center_freq_hz
    dur = min(dur, int(2 * (rec.n_samples / fs - t0)) / 2)         # a short recording: what there is, in half seconds
    X = sfft.fft(rec.read(int(t0 * fs), int(fs * dur)).samples.astype(np.complex64), workers=4)
    rate, m = 2.4e5, int(2.4e5 * dur)
    k = np.arange(-m // 2, m // 2)
    out = []
    for f in np.arange(np.ceil((fc - fs / 2 + 1e5) / 1e5), np.floor((fc + fs / 2 - 1e5) / 1e5) + 1) * 1e5:
        Y = np.zeros(m, np.complex64)
        Y[k % m] = X[(int(round((f - fc) * dur)) + k) % len(X)] * (np.abs(k / dur) <= 75e3)
        y = sfft.ifft(Y)
        d = np.angle(y[1:] * np.conj(y[:-1]))
        D = np.abs(sfft.rfft(d * np.hanning(len(d)))) ** 2
        fr = np.arange(len(D)) * rate / len(d)
        i = np.flatnonzero(np.abs(fr - 19000) <= 3)
        j = i[np.argmax(D[i])]
        away = np.abs(fr - 19000)
        q = np.log(D[j - 1:j + 2])
        out.append({"f": float(f), "power_db": float(10 * np.log10(np.sum(np.abs(Y) ** 2))),
                    "pilot_db": float(10 * np.log10(D[j] / np.median(D[(away > 20) & (away < 400)]))),
                    "pilot_hz": float(fr[j] + 0.5 * (q[0] - q[2]) / (q[0] - 2 * q[1] + q[2]) * (fr[1] - fr[0]))})
    for a in out:                                               # the clearest pilot of each frequency is the station
        same = [b for b in out if b is not a and abs(b["f"] - a["f"]) <= 3.5e5 and b["pilot_db"] > a["pilot_db"]
                and abs(b["pilot_hz"] - a["pilot_hz"]) <= 0.03]
        a["status"] = "no pilot" if a["pilot_db"] < 35 else "same pilot as a neighbour" if same else "station"
    return out


def inject(back: np.ndarray, fs: float, signal: np.ndarray, fl: float, f: float, snr_db: float, bw: float, t: float = 0.0) -> np.ndarray:
    """Add a (real or synthetic) signal at rate fl, unit mean power, to real background noise at a known SNR per bin.
    Noise density: median of the background's spectrum within +-150 kHz of f."""
    p = np.median(np.stack([10 ** (fr.power_dbfs / 10) for fr in frames_of(back[:int(fs * 0.6)], fs)]), 0)
    fx = np.fft.fftshift(np.fft.fftfreq(NFFT, 1 / fs))
    dens = np.median(p[np.abs(fx - f) <= 150e3])                # power in one bin (noise bandwidth RBW)
    n = min(int(len(signal) / fl * fs), len(back) - int(t * fs))
    y = _place(signal[:int(n / fs * fl)], fl, n, fs, f)
    out = back.copy()
    a = int(t * fs)
    out[a:a + n] += np.float32(np.sqrt(10 ** (snr_db / 10) * dens * max(bw, rbw(fs)) / rbw(fs))) * y
    return out


def find_recording(name: str) -> SigMFRecording:
    """A recording of data/sessions by a part of its file name (e.g. '23-36-12')."""
    hits = sorted((DATA_DIR / "sessions").glob(f"*/recordings/*{name}*.sigmf-meta"))
    if len(hits) != 1:
        raise FileNotFoundError(f"{len(hits)} recordings match {name!r} under {DATA_DIR / 'sessions'}")
    return SigMFRecording.open(hits[0])


def real_trace(job: dict) -> dict:
    """trace() on a stretch of a real recording. job: rec (name part), t0, dur, plus variant settings."""
    return {**trace(find_recording(job["rec"]), _cfg(job.get("cfg")), job.get("nfft", NFFT), job.get("block"),
                    job.get("hold", True), load_profile(), job.get("t0", 0.0), job.get("dur"), 2, job.get("fragment_db"),
                    job.get("neighbours", False), job.get("floor_first", False)), "job": job}


def pilots_of(name: str) -> list[dict]:
    return fm_pilots(find_recording(name))


def spectra_of(name: str, t0: float, dur: float) -> tuple[np.ndarray, np.ndarray, SpectrumFrame]:
    """(frequencies, dBFS spectra [time, bin], one frame) of a stretch: for plots."""
    rec = find_recording(name)
    fs = rec.settings.sample_rate_hz
    e, n = DetectionEngine(), block_len(fs)
    fr = [e.frame(rec.read(a, n)) for a, _ in tiles(int(t0 * fs), int((t0 + dur) * fs), n)]
    return fr[0].freqs_hz, np.stack([f.power_dbfs for f in fr]), fr[-1]


def key_presses() -> list[dict]:
    """The labelled real key-fob captures (own channel at ~1.67 MS/s) with their measured frequency and width."""
    out = []
    for p in sorted((DATA_DIR / "sessions" / "16-11-2026-home-whip-window" / "captures").glob("*.sigmf-meta")):
        r = SigMFRecording.open(p)
        a = [a for a in r.meta["annotations"] if a.get("core:label") == "OOK"]
        if a and a[0]["tayf:evidence"].get("signal_found"):
            e = a[0]["tayf:evidence"]
            out.append({"path": str(p), "f": e["f_center_hz"], "bw": e["obw_hz"], "snr_db": e["snr_db"]})
    return out


def inject_job(job: dict) -> dict:
    """Signals of known SNR added to the REAL 315.4 MHz background (no key pressed; its noise, spurs and floor shape).
    job: seed, snr, source 'fob' (a real key press, cut to +-30 kHz) or a waveform kind; dur; variants."""
    rng = np.random.default_rng(job["seed"])
    rec = find_recording("23-38-21")
    fs, fc = rec.settings.sample_rate_hz, rec.settings.center_freq_hz
    n = sfft.next_fast_len(int(job.get("dur", 1.0) * fs))
    x = rec.read(int(rng.uniform(0, rec.duration_s - job.get("dur", 1.0) - 0.1) * fs), n).samples.astype(np.complex64)
    truth = []
    for i, c in enumerate(np.array([-3.6e6, -1.8e6, 1.2e6, 2.8e6]) + rng.uniform(-2e5, 2e5, 4)):    # clear of the LO and of 320 MHz
        if job["source"] == "fob":
            fob = job["fobs"][int(rng.integers(len(job["fobs"])))]
            r = SigMFRecording.open(fob["path"])
            fl = r.settings.sample_rate_hz
            y = r.read(0, r.n_samples).samples.astype(np.complex64)
            k = np.fft.fftfreq(len(y), 1 / fl)
            off = fob["f"] - r.settings.center_freq_hz
            y = sfft.ifft(sfft.fft(y) * (np.abs(k - off) <= 30e3)) * np.exp(-2j * np.pi * off * np.arange(len(y)) / fl)
            y, bw, o = y[int(0.06 * fl):int(0.5 * fl)], fob["bw"], 0.0                                  # inside the press
        else:
            m = int(0.44 * fs)
            y, fl = waveform(job["source"], job["bw"], m, fs, rng)
            bw, o = (0.0, 0.0) if job["source"] == "tone" else obw99(y, fl)
        y = y / np.sqrt(np.mean(np.abs(y) ** 2))
        x = inject(x, fs, y, fl, c, job["snr"], bw, 0.2)
        truth.append({"id": i, "kind": job["source"], "f": fc + c + o, "bw": bw, "snr": job["snr"], "on": [[0.2, 0.64]]})
    out = []
    for v in job.get("variants", [{}]):
        r = trace(ArrayRecording(x, fs, fc, "HackRF One"), _cfg(v.get("cfg")), hold=v.get("hold", True),
                  neighbours=v.get("neighbours", False), floor_first=v.get("floor_first", False), profile=load_profile(), workers=1, block=v.get("block"))
        out.append({"snr": job["snr"], "source": job["source"], "variant": v.get("name", "current"), "truth": truth, "tracks": r["tracks"],
                    "match": match(truth, r["tracks"], fs / NFFT)})
    return out


def ble_job(job: dict) -> dict:
    """Decoded BLE packets (CRC correct) of a stretch, with the times the detector says channel 37 was active."""
    rec = find_recording(job["rec"])
    fs, fc = rec.settings.sample_rate_hz, rec.settings.center_freq_hz
    n = int(job["dur"] * fs)
    X = sfft.fft(rec.read(int(job["t0"] * fs), n).samples.astype(np.complex64), workers=2)
    m = int(job["dur"] * SPS * 1e6)
    k = np.arange(-m // 2, m // 2)
    Y = np.zeros(m, np.complex64)
    Y[k % m] = X[(int(round((2402e6 - fc) * job["dur"])) + k) % n] * (np.abs(k / job["dur"]) <= 0.8e6)
    del X
    y = sfft.ifft(Y)
    pk = [{"t": job["t0"] + p["t_s"], "dur": (p["bits"] + 8) * 1e-6, "adva": p["adva"], "name": p["name"]}
          for p in find_packets(y, SPS * 1e6) if p["crc_ok"]]
    return {"packets": pk, "envelope": np.abs(y[::4]).astype(np.float32), **real_trace(job)}


def speed(fs: float, n_signals: int = 5, seconds: float = 1.0) -> dict:
    """Cost of each stage per second of signal (one thread; sequential)."""
    rng = np.random.default_rng(0)
    sig = [{"kind": "flat", "f": f * fs, "bw": 0.02 * fs, "snr": 15} for f in np.linspace(-0.42, 0.42, n_signals) if abs(f) > 0.03]
    x, _ = make(fs, seconds, sig, 0)
    rec, eng, n = ArrayRecording(x, fs), DetectionEngine(), block_len(fs)
    m = max(1, round(fs * STEP_S / n))
    t = {"spectra": 0.0, "peak-hold + detector": 0.0, "tracker": 0.0}
    js = tiles(0, len(x), n)
    eng.frame(rec.read(0, n))
    for i in range(0, len(js), m):
        a = time.perf_counter(); fr = [eng.frame(rec.read(j[0], n)) for j in js[i:i + m]]
        b = time.perf_counter(); held, nh = eng._held(fr); d, _ = detect(held, eng.cfg, lo_hz=FC, n_held=nh)
        c = time.perf_counter(); eng.tracker.update(d, held.time.timestamp(), (float(held.freqs_hz[0]), float(held.freqs_hz[-1])))
        e = time.perf_counter()
        t["spectra"] += b - a; t["peak-hold + detector"] += c - b; t["tracker"] += e - c
    return {"fs": fs, "signals": len(sig), **{k: 1e3 * v / rec.duration_s for k, v in t.items()}, "steps_per_s": len(js) / m / rec.duration_s}


# ------------------------------------------------------------------ the fixed benchmark (before / after a change)
SCENE_KINDS = ("tone", "flat", "qpsk", "fm", "gfsk", "ofdm")
FM_PARTS = [("23-36-12", 2.0), ("23-36-53", 2.0)]                                    # the stretches section 11 used
FM_HELD_OUT = [("23-36-12", 12.0), ("23-36-53", 12.0), ("2026-10-27_12-58-31", 2.0), ("2026-10-27_13-13-03", 2.0), ("20-31-26", 0.0)]
WIFI = {"23-23-33": 2462e6, "00-51-46": 2442e6, "01-13-49": 2437e6, "01-14-14": 2437e6, "01-23-03": 2412e6, "01-53-40": 2412e6}


def _bench_scenes() -> list[dict]:
    """Synthetic jobs with fixed seeds. group = what the scene is for; one = every truth should give exactly one track."""
    J = [dict(group="random scenes", tag=(fs, s), fs=fs, dur=.6, seed=s, signals=random_scene(s, fs, kinds=SCENE_KINDS))
         for fs, n in ((2e6, 40), (10e6, 40), (20e6, 16)) for s in range(n)]
    for sp in (100, 150, 200, 300, 400, 600):                       # section 7a, but 0.8 s
        for dl in (0, 3, 6, 10, 20, 30):
            for s in range(3):
                J.append(dict(group="FM pairs", tag=(sp, dl), fs=2e6, dur=.8, seed=11 * s + 1, signals=[
                    dict(kind="fm", f=-7e5 + 5e4 * s, bw=2e5, snr=12 + dl), dict(kind="fm", f=-7e5 + 5e4 * s + sp * 1e3, bw=2e5, snr=12)]))
    for bw in (.3e6, .5e6, .7e6, .8e6, .9e6, 1e6, 1.1e6, 1.2e6, 1.4e6, 3e6, 8e6):       # one OFDM signal = one track
        for snr in (8, 15, 25):
            for r in range(3):
                J.append(dict(group="one OFDM signal", tag=(bw / 1e6, snr), fs=10e6, dur=.6, seed=int(snr + 100 * r),
                              signals=[dict(kind="ofdm", bw=bw, f=1.7e5 if bw > 2e6 else 1.6e6 + 7e4 * r, snr=snr)]))
    for kind in ("flat", "qpsk", "ofdm", "fm"):                       # two DIFFERENT signals close together: must stay two
        for gap in (.05, .1, .2, .4):
            for dl in (0, 2):
                for r in range(2):
                    J.append(dict(group="false-merge traps", tag=(kind, gap, dl), fs=10e6, dur=.6, seed=31 + r, signals=[
                        dict(kind=kind, bw=5e5, f=1e6, snr=15), dict(kind=kind, bw=5e5, f=1e6 + 5e5 * (1 + gap), snr=15 + dl)]))
    for r in range(4):                                                # networks taking turns: never all on, never an empty 0.3 s
        on = lambda k: [[a + k * 6e-3, a + k * 6e-3 + 5e-3] for a in np.arange(0, .98, 18e-3)]
        J.append(dict(group="crowded Wi-Fi-like band", tag=r, fs=20e6, dur=1.0, seed=50 + r, signals=[
            dict(kind="ofdm", bw=b, f=f + 5e4 * r, snr=18 + 2 * k, on=on(k)) for k, (b, f) in enumerate(((8.4e6, 0.0), (4.6e6, -7.1e6), (4.6e6, 7.1e6)))]))
    for fs, d in ((2e6, 6.0), (10e6, 1.5)):
        J += [dict(group="noise only", tag=fs, fs=fs, dur=d, signals=[], seed=s) for s in range(3)]
    J += [dict(group="shaped noise", tag=k, fs=10e6, dur=.5, signals=[], floor=k, seed=1) for k in FLOORS]
    for d in (1, 3, 10, 30):
        for snr in (6, 9, 12, 15, 18, 21):
            J.append(dict(group="bursts", tag=(d, snr), fs=10e6, dur=.7, seed=int(7 * d + snr), signals=[
                dict(kind="flat", f=(i - 1.5) * 2.1e6 + 3e5, bw=1e5, snr=snr, on=[[.11 + .087 * i, .11 + .087 * i + d / 1e3]]) for i in range(4)]))
    return J


def _bench_scene(job: dict) -> list[dict]:
    out = []
    for r in run_scene(job):
        t = r["tracks"]
        out.append({"group": job["group"], "tag": job["tag"], "variant": r["variant"], "match": r["match"], "truth": r["truth"], "raw": r["raw"],
                    "tracks": [{k: q[k] for k in ("f_center_hz", "bandwidth_hz", "f_lo_hz", "f_hi_hz", "max_snr_db", "hits", "duty")} for q in t]})
    return out


def _bench_real(job: dict) -> dict:
    r = real_trace(job)
    c, whole, pieces = job.get("channel"), None, None
    if c:
        near = [[d for d, _ in s["dets"] if abs(d.f_center_hz - c) < 9e6] for s in r["steps"]]
        # one box over >= 80 % of the 16.6 MHz channel, and not much wider than it (a box over everything is no success)
        whole = float(np.mean([any(_over(d.f_lo_hz, d.f_hi_hz, c - 8.3e6, c + 8.3e6) >= .8 * 16.6e6 and d.bandwidth_hz <= 1.25 * 16.6e6 for d in n) for n in near]))
        pieces = float(np.median([len(n) for n in near]))
    return {"group": job["group"], "rec": job["rec"], "t0": job["t0"], "variant": job["name"], "whole": whole, "pieces": pieces,
            "tracks": [{**{k: q[k] for k in ("f_center_hz", "bandwidth_hz", "f_lo_hz", "f_hi_hz", "max_snr_db", "hits", "duty")},
                        "on_s": sum(b - a for a, b in q["present_s"])} for q in r["tracks"]]}


def _pilot_job(a: tuple) -> dict:
    return {"rec": a[0], "t0": a[1], "pilots": fm_pilots(find_recording(a[0]), a[1], 4.0)}


def benchmark(variants: list[dict], parts: tuple = ("synthetic", "real"), groups: tuple | None = None) -> dict:
    """Every variant on the same samples (synthetic: same seeds; real: same stretches). variants: [{name, ...settings}]."""
    todo = [j for j in _bench_scenes() if groups is None or j["group"] in groups] if "synthetic" in parts else []
    syn = [q for r in pmap(_bench_scene, [{**j, "variants": variants} for j in sorted(todo, key=lambda j: -j["fs"] * j["dur"])]) for q in r]
    if "real" not in parts:
        return {"synthetic": syn}
    jobs = [dict(group="FM", rec=q, t0=t, dur=4.0, **v) for q, t in FM_PARTS + FM_HELD_OUT for v in variants]
    jobs += [dict(group="Wi-Fi", rec=q, t0=0.0, dur=2.0, channel=c, **v) for q, c in WIFI.items() for v in variants]
    jobs += [dict(group="BLE", rec=q, t0=1.0, dur=3.0, **v) for q in ("22-01-01", "22-01-25", "22-01-52") for v in variants]
    jobs += [dict(group="empty band", rec="23-38-21", t0=0.0, dur=None, **v) for v in variants]
    return {"synthetic": syn, "real": pmap(_bench_real, jobs, 5), "pilots": pmap(_pilot_job, FM_PARTS + FM_HELD_OUT, 3)}


def duplicates(tracks: list[dict]) -> int:
    """Pairs of reported tracks of which more than half of the narrower one lies inside the other."""
    return sum(_over(p["f_lo_hz"], p["f_hi_hz"], q["f_lo_hz"], q["f_hi_hz"]) > .5 * min(p["f_hi_hz"] - p["f_lo_hz"], q["f_hi_hz"] - q["f_lo_hz"])
               for i, p in enumerate(tracks) for q in tracks[i + 1:])


def summary(b: dict, variant: str) -> dict:
    """Key numbers of one variant."""
    S = lambda g, f=lambda q: True: [q for q in b["synthetic"] if q["variant"] == variant and q["group"] == g and f(q)]
    R = lambda g: [q for q in b["real"] if q["variant"] == variant and q["group"] == g]
    out, sc = {}, score([q["match"] for q in S("random scenes")])
    out |= {"scenes recall %": 100 * sc["recall"], "scenes precision %": 100 * sc["precision"], "scenes F1 %": 100 * sc["f1"], "scenes fragments": sc["fragment"], "scenes false": sc["false"]}
    pr = [q for q in S("FM pairs") if q["tag"][0] >= 200]
    out["FM pairs >= 200 kHz: both kept %"] = 100 * float(np.mean([len(q["match"]["pairs"]) == 2 for q in pr]))
    out["one OFDM: exactly 1 track %"] = 100 * float(np.mean([len(q["tracks"]) == 1 for q in S("one OFDM signal")]))
    out["traps: two signals merged %"] = 100 * float(np.mean([len(q["tracks"]) < 2 for q in S("false-merge traps")]))
    cw = score([q["match"] for q in S("crowded Wi-Fi-like band")])
    out |= {"crowded band recall %": 100 * cw["recall"], "crowded band extra tracks": cw["fragment"] + cw["false"]}
    out["bursts found %"] = 100 * score([q["match"] for q in S("bursts")])["recall"]
    out["false in noise"] = sum(len(q["tracks"]) for q in S("noise only"))
    out["false in shaped noise"] = sum(len(q["tracks"]) for q in S("shaped noise"))
    for name, parts in (("FM", FM_PARTS), ("FM held-out", FM_HELD_OUT)):
        n = k = tr = dup = off = two = 0
        for q, t0 in parts:
            t = next(r for r in R("FM") if r["rec"] == q and r["t0"] == t0)["tracks"]
            st = [a["f"] for a in next(p for p in b["pilots"] if p["rec"] == q and p["t0"] == t0)["pilots"] if a["status"] == "station"]
            n, k, tr = n + len(st), k + sum(any(abs(x["f_center_hz"] - f) <= 5e4 for x in t) for f in st), tr + len(t)
            dup += len(t) - len({round(x["f_center_hz"] / 1e5) for x in t})
            two += sum(sum(x["f_lo_hz"] <= f <= x["f_hi_hz"] for f in st) > 1 for x in t)
            off += sum(abs(x["f_center_hz"] / 1e5 - round(x["f_center_hz"] / 1e5)) > .2 for x in t)
        out |= {f"{name}: proven stations": n, f"{name}: found": k, f"{name}: tracks": tr, f"{name}: second track in a channel": dup, f"{name}: off raster": off, f"{name}: one track over two stations": two}
    out["Wi-Fi: channel whole %, per recording"] = " / ".join(f"{100*r['whole']:.0f}" for r in R("Wi-Fi"))
    out["Wi-Fi: channel whole %, mean"] = 100 * float(np.mean([r["whole"] for r in R("Wi-Fi")]))
    out["Wi-Fi: tracks in the channels"] = sum(abs(x["f_center_hz"] - WIFI[r["rec"]]) < 9e6 for r in R("Wi-Fi") for x in r["tracks"])
    ch = [[x for x in r["tracks"] if abs(x["f_center_hz"] - 2402e6) < 3e5] for r in R("BLE")]
    out |= {"BLE: tracks on channel 37 (off / 1 m / 3 m)": " / ".join(str(len(c)) for c in ch), "BLE: tracks in the span": sum(len(r["tracks"]) for r in R("BLE"))}
    out |= {f"overlapping track pairs, {g}": sum(duplicates(r["tracks"]) for r in R(g)) for g in ("FM", "Wi-Fi", "BLE")}
    out["overlapping track pairs, synthetic"] = sum(duplicates(q["tracks"]) for q in b["synthetic"] if q["variant"] == variant)
    out["BLE: reported on-time %, 1 m / 3 m"] = " / ".join(f"{100 * sum(x['on_s'] for x in c) / 3:.0f}" for c in ch[1:])
    out["real empty band"] = ", ".join(f"{x['f_center_hz']/1e6:.3f}" for x in R("empty band")[0]["tracks"])
    return out
