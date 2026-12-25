"""Detection engine: samples in, tracked signals out. Independent of the display.

It has its own FFT size, its own DC removal and its own sample accounting, so changing what the screen
shows (FFT size, frame rate, pause) cannot change what is detected.

Noise before peak-hold. Signals are looked for on a peak-hold of the last 0.3 s, but the noise floor comes
from single spectra: where several networks take turns the hold has no empty bin left, while every single
spectrum still has some. Per step the emptiest spectrum gives a floor; the lowest one per bin over the hold
(signals only add power), lifted by what holding does to noise, is the floor of the held spectrum.

  DetectionEngine.process_block   every sample of the block it is given
  detect_recording                a whole recording, first sample to last

Coverage. Welch averages Hann-windowed segments of N samples every N/2 samples. The Hann window is
zero at a segment's ends, but the two windows over a sample add up to a constant, w[i] + w[i + N/2] = 1,
so with 50 % overlap every sample counts the same. That holds across block borders only if
consecutive blocks overlap by N/2 too: `tiles` does that, and moves the last block back so that it
ends on the last sample. (Only the outer N/2 samples of the whole stretch have less weight.)

Steps. The detector runs once per 50 ms of signal (STEP_S, the display's old frame interval, so the
tracker's "3 of the last 5" keeps its meaning at every sample rate). Above ~5 MS/s a step holds several
spectra of at most MAX_BLOCK samples; all of them enter the peak-hold the detector works on.

Blocks in which more than CLIP_DETECT_PCT of the samples are clipped are examined but give no
detections (their spectrum holds false lines); they are counted and located, not silently dropped.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import islice

import numpy as np

from ..core.models import IQBlock, SpectrumFrame
from ..core.quality import clipped_mask, merge_intervals
from .dc import remove_dc
from .detect import DetectorConfig, detect, held_rise_db, noise_floor, shape_for
from .spectrum import spectrum_frame
from .track import Tracker

NFFT = 2048                         # detection FFT (was: whatever the display used; 2048 is its default)
STEP_S = 0.05                       # the detector runs once per 50 ms; one spectrum covers at most that ...
WORKERS = 4                         # threads computing spectra (NumPy/SciPy release Python's lock)
MAX_BLOCK = 262_144                 # ... at most this many (K = 255 averages)
HOLD_S = 0.3                        # detection runs on a peak-hold of this much recent spectrum
CLIP_DETECT_PCT = 0.01              # blocks clipping more than this give no detections


def block_len(fs: float, nfft: int = NFFT) -> int:
    """Samples per detection spectrum: STEP_S, capped, rounded down to whole half-segments."""
    n = min(MAX_BLOCK, int(fs * STEP_S))
    return max(nfft, n // (nfft // 2) * (nfft // 2))


def blocks_per_step(fs: float, nfft: int = NFFT) -> int:
    return max(1, round(fs * STEP_S / block_len(fs, nfft)))


def step_len(fs: float, nfft: int = NFFT) -> int:
    """Samples of one detection step (its blocks overlap by nfft/2)."""
    return blocks_per_step(fs, nfft) * (block_len(fs, nfft) - nfft // 2) + nfft // 2


@lru_cache(maxsize=1)
def _pool() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(WORKERS, thread_name_prefix="spectra")


def tiles(start: int, end: int, n: int, nfft: int = NFFT) -> list[tuple[int, int]]:
    """Blocks of n samples covering [start, end): each overlaps the one before by nfft/2, the last ends at `end`."""
    if end - start <= n:
        return [(start, end)] if end > start else []
    step = n - nfft // 2
    out = [(a, a + n) for a in range(start, end - n + 1, step)]
    if out[-1][1] < end:
        out.append((end - n, end))
    return out


@dataclass
class Coverage:
    received: int = 0               # samples the source delivered (or the recording holds)
    examined: int = 0               # samples that went through a detection spectrum
    clipped_out: int = 0            # examined, but in blocks too clipped to give detections
    too_short: int = 0              # stretches shorter than one FFT

    def as_dict(self) -> dict:
        r = max(1, self.received)
        return {**self.__dict__, "examined_pct": round(100 * self.examined / r, 3),
                "usable_pct": round(100 * (self.examined - self.clipped_out) / r, 3)}


@dataclass
class DetectionEngine:
    cfg: DetectorConfig = field(default_factory=DetectorConfig)
    nfft: int = NFFT
    tracker: Tracker = field(default_factory=Tracker)
    coverage: Coverage = field(default_factory=Coverage)
    _setting: object = None
    floor_before_hold: bool = True      # False: floor of the peak-held spectrum (before 2026-12-25)

    def __post_init__(self) -> None:
        self._hold: dict | None = None
        self._shapes: dict = {}
        self.boxes: list[dict] = []
        self.on_now: dict = {}               # track -> which spectra of the last step it is in (not only held)
        self.floor_dbfs: float | None = None
        self.cost_s = 0.0

    def reset(self) -> None:
        """New session: no held spectra, floor shapes, boxes or counts (tracks: the caller closes them)."""
        self._hold, self._shapes, self.boxes, self.coverage = None, {}, [], Coverage()

    def drop_hold(self) -> None:
        """After a gain change or a break: spectra from before must not be mixed with new ones."""
        self._hold = None

    def at_setting(self, setting) -> None:
        """The receiver settings of the samples that follow; the peak-hold starts over when they change."""
        if self.floor_before_hold and setting != self._setting:
            self.drop_hold()
        self._setting = setting

    # ------------------------------------------------------------ spectra
    def frame(self, block: IQBlock) -> SpectrumFrame:
        b = IQBlock(remove_dc(block.samples), block.sample_rate_hz, block.center_freq_hz, block.start_time, block.start_index)
        return spectrum_frame(b, self.nfft)

    def _step_floor(self, frames: list[SpectrumFrame], shape, lo: float | None) -> np.ndarray:
        """Noise of the emptiest single spectrum of the last step, remembered as long as the hold."""
        f = min(frames, key=lambda f: float(np.percentile(f.power_dbfs[::4], 10)))
        t, h = frames[-1].time.timestamp(), self._hold
        h.setdefault("floors", []).append((t, noise_floor(f, self.cfg, shape, lo)))
        h["floors"] = [(tt, p) for tt, p in h["floors"] if t - tt <= HOLD_S]
        return np.min(np.stack([p for _, p in h["floors"]]), axis=0)

    def _held(self, frames: list[SpectrumFrame]) -> tuple[SpectrumFrame, int]:
        """Bin-wise maximum of the spectra of the last HOLD_S on the same grid: a bursty signal (Wi-Fi at
        a few % airtime) leaves only pieces of packets in one block, but its full shape within 0.3 s.
        Starts over on a retune, a new rate / FFT size, or when time goes backwards."""
        frame = frames[-1]
        key = (len(frame.freqs_hz), round(float(frame.freqs_hz[0])), float(frame.freqs_hz[1] - frame.freqs_hz[0]))
        t, h = frame.time.timestamp(), self._hold
        if h is None or h["key"] != key or frames[0].time.timestamp() < h["frames"][-1][0]:
            h = self._hold = {"key": key, "frames": []}
        h["frames"] += [(f.time.timestamp(), f.power_dbfs) for f in frames]
        h["frames"] = [(tt, p) for tt, p in h["frames"] if t - tt <= HOLD_S]
        if len(h["frames"]) == 1:
            return frame, 1
        held = np.max(np.stack([p for _, p in h["frames"]]), axis=0)
        return SpectrumFrame(frame.freqs_hz, held, frame.rbw_hz, frame.center_freq_hz, frame.time,
                             frame.offset_s, frame.n_averages), len(h["frames"])

    # ------------------------------------------------------------ detection
    def process_frame(self, frame: SpectrumFrame, *a, **k) -> list[tuple]:
        return self.process_step([frame], *a, **k)

    def process_step(self, frames: list[SpectrumFrame], profile: dict | None = None, hackrf_iq: bool = False,
                      has_lo: bool = True, track: bool = True, hold: bool = True) -> list[tuple]:
        """Detect once on the spectra of one step (oldest first); returns [(Detection, track id or None)]. hackrf_iq: I/Q spectrum from
        this HackRF, so its measured floor shape applies; has_lo=False for sweeps (no DC spike)."""
        t0 = time.perf_counter()
        shape, frame = None, frames[-1]
        if hackrf_iq:
            key = (len(frame.freqs_hz), float(frame.freqs_hz[1] - frame.freqs_hz[0]))
            if key not in self._shapes:
                self._shapes[key] = shape_for(profile or {}, frame)
            shape = self._shapes[key]
        spurs = [c["freq_hz"] for c in (profile or {}).get("internal_carriers", [])]
        lo = frame.center_freq_hz if has_lo else None
        n_held, floor = 1, None
        if track and hold:
            frame, n_held = self._held(frames)
            if self.floor_before_hold:
                low = self._step_floor(frames, shape, lo)
                if n_held > 1:
                    floor = low + held_rise_db(max(1.0, frame.n_averages * self.cfg.welch_overlap_k), n_held)
        dets, info = detect(frame, self.cfg, shape_db=shape, spurs_hz=spurs, lo_hz=lo, n_held=n_held, floor_db=floor)
        if track:
            pairs = self.tracker.update(dets, frame.time.timestamp(), (float(frame.freqs_hz[0]), float(frame.freqs_hz[-1])))
        else:
            pairs = [(d, None) for d in dets]
        confirmed = {tid for tid, tr in self.tracker.tracks.items() if tr.confirmed}
        self.boxes = [{**d.to_dict(), "track": tid, "confirmed": tid in confirmed} for d, tid in pairs]
        # the peak-hold keeps a burst for HOLD_S after it ended: when it was on is judged per spectrum
        f0, df = frame.freqs_hz[0], frame.freqs_hz[1] - frame.freqs_hz[0]
        level = np.stack([f.power_dbfs for f in frames]) - (shape if shape is not None else 0.0) - info["floor_db"]
        self.on_now = {}
        for d, tid in pairs:
            if tid is not None:
                part = level[:, max(0, int(round((d.f_lo_hz - f0) / df))):int(round((d.f_hi_hz - f0) / df)) + 1]
                on = np.flatnonzero(part.max(axis=1, initial=-99.0) >= self.cfg.min_snr_db)
                self.on_now[tid] = sorted({*self.on_now.get(tid, []), *on.tolist()})
        self.floor_dbfs = info["floor_dbfs"]
        self.cost_s = time.perf_counter() - t0
        return pairs

    def too_clipped(self, block: IQBlock) -> bool:
        return len(block) > 0 and 100 * float(clipped_mask(block.samples).mean()) > CLIP_DETECT_PCT

    def prepare(self, block: IQBlock) -> dict:
        """The spectra of every sample of `block` (threads; touches no detector state, so no lock is needed)."""
        n, fs = len(block), block.sample_rate_hz
        jobs = tiles(0, n, block_len(fs, self.nfft), self.nfft) if n >= self.nfft else []

        def one(ab):
            a, b = ab
            piece = IQBlock(block.samples[a:b], fs, block.center_freq_hz, block.time_at(a), block.start_index + a)
            return None if self.too_clipped(piece) else self.frame(piece)
        frames = list(_pool().map(one, jobs)) if len(jobs) > 1 else [one(j) for j in jobs]
        return {"n": n, "frames": frames, "clipped": sum(b - a for (a, b), f in zip(jobs, frames) if f is None),
                "per_step": blocks_per_step(fs, self.nfft)}

    def process(self, prepared: dict, profile: dict | None = None, hackrf_iq: bool = False) -> list[tuple]:
        """Detect and track on prepared spectra. Returns the last step's detections."""
        t0, pairs, c, frames = time.perf_counter(), [], self.coverage, prepared["frames"]
        c.received += prepared["n"]
        if frames:
            c.examined += prepared["n"]
            c.clipped_out = min(c.examined, c.clipped_out + prepared["clipped"])
        else:
            c.too_short += prepared["n"]
        m = prepared["per_step"]
        for i in range(0, len(frames), m):
            step = [f for f in frames[i:i + m] if f is not None]
            if step:
                pairs = self.process_step(step, profile, hackrf_iq)
        self.cost_s = time.perf_counter() - t0
        return pairs

    def process_block(self, block: IQBlock, profile: dict | None = None, hackrf_iq: bool = False) -> list[tuple]:
        return self.process(self.prepare(block), profile, hackrf_iq)


def detect_recording(rec, cfg: DetectorConfig | None = None, nfft: int = NFFT, profile: dict | None = None,
                     progress=None, cancelled=None, workers: int | None = None) -> dict:
    """Detect over ALL samples of an opened SigMF recording (the play position plays no part).

    Works through the stretches between known breaks (retunes, lost samples), so no FFT spans two
    settings. The spectra are computed on a few threads, the detector and tracker run in time order. Returns
    coverage, every confirmed signal with the times it was present, and the stretches too clipped to use."""
    t_start = time.perf_counter()
    workers = workers or max(2, min(8, (os.cpu_count() or 4) // 2))
    eng = DetectionEngine(cfg or DetectorConfig(), nfft)
    fs, hackrf = rec.settings.sample_rate_hz, "HackRF" in (rec.settings.hardware or "") and rec.raw_adc
    n, m = block_len(fs, nfft), blocks_per_step(fs, nfft)
    cov, clipped_iv, present, state = eng.coverage, [], {}, "done"
    cov.received = rec.n_samples
    starts = set()                                          # first sample of each stretch
    steps = []                                              # each: its blocks (first sample, end)
    for a, b in rec.segments():
        if b - a < nfft:
            cov.too_short += b - a
        else:
            t = tiles(a, b, n, nfft)
            starts.add(a)
            steps += [t[i:i + m] for i in range(0, len(t), m)]

    def spectrum(job):
        block = rec.read(job[0], job[1] - job[0])
        return None if rec.raw_adc and eng.too_clipped(block) else eng.frame(block)

    it, done_to = iter(steps), 0
    with ThreadPoolExecutor(workers) as pool:
        while batch := list(islice(it, 2 * workers)):
            if cancelled and cancelled():
                state = "cancelled"
                break
            spectra = pool.map(spectrum, [j for st in batch for j in st])
            for st in batch:
                got = [(ab, next(spectra)) for ab in st]
                for (a, b), frame in got:
                    new = b - max(a, done_to)                   # without the overlap
                    cov.examined += new
                    done_to = b
                    if frame is None:
                        cov.clipped_out += new
                        clipped_iv.append([a / fs, b / fs])
                used = [(ab, f) for ab, f in got if f is not None]
                if st[0][0] in starts and eng.floor_before_hold:
                    eng.drop_hold()                             # a new stretch: other gain, frequency, or a gap
                if used:
                    eng.process_step([f for _, f in used], profile, hackrf)
                    for tid, on in eng.on_now.items():
                        present.setdefault(tid, []).extend([used[k][0][0] / fs, used[k][0][1] / fs] for k in on)
            if progress:
                progress(cov.examined / max(1, rec.n_samples))
    eng.tracker.close_all()
    tracks = []
    for tr in eng.tracker.take_closed():
        iv = merge_intervals(present.get(tr["id"], []), gap=1e-6)
        tracks.append({**tr, "present_s": [[round(a, 4), round(b, 4)] for a, b in iv[:200]], "n_present": len(iv)})
    tracks.sort(key=lambda t: -t["max_snr_db"])
    return {"state": state, "name": rec.name, "duration_s": round(rec.duration_s, 4), "nfft": nfft, "block_samples": n,
            "blocks": sum(map(len, steps)), "steps": len(steps), "hold_s": HOLD_S, "min_snr_db": eng.cfg.min_snr_db, "coverage": cov.as_dict(), "tracks": tracks,
            "clipped_s": [[round(a, 4), round(b, 4)] for a, b in merge_intervals(clipped_iv, 1e-6)[:200]],
            "breaks": rec.discontinuities(), "cost_s": round(time.perf_counter() - t_start, 2)}
