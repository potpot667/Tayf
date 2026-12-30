"""Live I/Q from a radio.

A reader thread pulls samples from the radio continuously into a ring buffer, so
the USB stream never stalls while the app is busy. The display takes the newest
samples from the buffer; when it is slower than the radio, older samples are
simply overwritten (that is a display skip, not a hardware loss).

Offset tuning: the radio's local oscillator (LO) is tuned a little away from the
frequency you ask for, so the DC spike (always at the LO) does not land on the
signal you are looking at. The spectrum is drawn at true frequencies.
"""
from __future__ import annotations

import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from ..core.models import IQBlock, ReceiverSettings, utc_now
from ..core.sigmf_io import SigMFWriter, to_complex
from .clock import WINDOW_S, StreamClock
from .radio import FREQ_RANGE, Gains, Radio

# Samples just after a retune or gain change are discarded. USB transfers already
# in flight still carry old samples: measured on this HackRF, the new setting shows
# up 9-49 ms after the call (2-20 MS/s), so 60 ms covers it.
SETTLE_S = 0.06


def offset_for(sample_rate_hz: float) -> float:
    """LO offset: 10 % of the sample rate, at least 100 kHz (200 kHz at 2 MS/s)."""
    return max(100e3, round(0.1 * sample_rate_hz / 10e3) * 10e3)


def _estimate(lost_s: float | None) -> dict:
    """The radio never says how much an overflow lost: `lost` stays None, and this is Tayf's estimate."""
    return {} if lost_s is None else {"lost_s": lost_s, "estimated": True}


@dataclass
class RawBlock:
    """Samples as the radio delivers them: interleaved int8 I, Q."""
    samples: np.ndarray
    sample_rate_hz: float
    center_freq_hz: float
    start_index: int


class LiveSource:
    kind = "live"
    seekable = False

    def __init__(self, radio: Radio, tuned_hz: float, sample_rate_hz: float, gains: Gains,
                 antenna_id: str | None = None, offset_tuning: bool = True,
                 buffer_s: float = 0.5):
        self.radio = radio
        self.antenna_id = antenna_id
        self.offset_tuning = offset_tuning
        self.buffer_s = buffer_s
        self.gains = gains
        self.overflows = 0                # times the radio reported lost samples
        self._breaks: deque = deque(maxlen=10_000)     # stream positions where samples were lost
        self._rec: SigMFWriter | None = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self.sample_rate_hz = float(sample_rate_hz)
        self._alloc()
        self.tuned_hz = float(tuned_hz)
        radio.set_sample_rate(self.sample_rate_hz)
        radio.set_gains(gains)
        self._apply_frequency()

    # --- settings -------------------------------------------------------
    @property
    def offset_hz(self) -> float:
        return offset_for(self.sample_rate_hz) if self.offset_tuning else 0.0

    @property
    def lo_hz(self) -> float:
        return self.tuned_hz + self.offset_hz

    @property
    def settings(self) -> ReceiverSettings:
        return ReceiverSettings(self.lo_hz, self.sample_rate_hz, self.gains.amp,
                                self.gains.lna_db, self.gains.vga_db, self.antenna_id,
                                hardware=self.radio.name)

    def _alloc(self) -> None:
        self._size = int(self.buffer_s * self.sample_rate_hz)
        self._buf = np.zeros(2 * self._size, dtype=np.int8)
        self._total = 0                   # samples written since start
        self._breaks.clear()
        self.clock = StreamClock(self.sample_rate_hz)
        self._valid_from = 0              # first sample after the last setting change

    def _invalidate(self) -> None:
        """Discard samples taken before a setting change, plus a short settling time (and whatever a stalled
        reader or a slow call to the radio still has to deliver)."""
        self._valid_from = self._total + int(SETTLE_S * self.sample_rate_hz) + self.clock.late()
        if self._rec is not None:
            # In the recording: the old segment ends here, the new one begins at the first settled sample, and
            # what lies between is marked as settling. Positions in the FILE (a slow disk may have dropped some).
            at = self._rec_in_file
            self._rec.new_capture(at + self._valid_from - self._total, self.settings, changed_at=at)

    def _apply_frequency(self) -> None:
        self.radio.set_frequency(self.lo_hz)

    def tune(self, hz: float) -> None:
        lo, hi = FREQ_RANGE
        with self._lock:
            self.tuned_hz = float(np.clip(hz, lo, hi - self.offset_hz))
            self._apply_frequency()
            self._invalidate()

    def set_offset_tuning(self, on: bool) -> None:
        with self._lock:
            self.offset_tuning = bool(on)
            self._apply_frequency()
            self._invalidate()

    def set_gains(self, gains: Gains) -> None:
        with self._lock:
            self.gains = gains
            self.radio.set_gains(gains)
            self._invalidate()

    def set_sample_rate(self, hz: float) -> None:
        # The stream must be stopped to change the rate safely.
        was_running = self._running
        self.stop()
        with self._lock:
            self.sample_rate_hz = float(hz)
            self.radio.set_sample_rate(self.sample_rate_hz)
            self._alloc()
            self._apply_frequency()       # the offset depends on the rate
            self._invalidate()
        if was_running:
            self.start()

    # --- streaming ------------------------------------------------------
    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self.radio.start()
        self._thread = threading.Thread(target=self._reader, name="radio-reader", daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        chunk = np.empty(2 * 131_072, dtype=np.int8)
        while self._running:
            n = self.radio.read(chunk)
            if n < 0:
                self.overflows += 1
                with self._lock:          # the next sample does not follow the last one: remember where
                    self._breaks.append(self._total)
                    self.clock.add_break(self._total)
                    if self._rec is not None:
                        self._mark_in_recording("overflow", None)
                continue
            if n == 0:
                continue
            with self._lock:
                if 2 * n > len(self._buf):        # rate changed under us; drop this chunk
                    continue
                start = (self._total % self._size) * 2
                end = start + 2 * n
                if end <= len(self._buf):
                    self._buf[start:end] = chunk[:2 * n]
                else:
                    k = len(self._buf) - start
                    self._buf[start:] = chunk[:k]
                    self._buf[:end - len(self._buf)] = chunk[k:2 * n]
                self._total += n
                self.clock.add(self._total, n)
                if self._rec is not None:
                    self._queue_for_recording(chunk[:2 * n])

    def breaks_between(self, a: int, b: int) -> list[dict]:
        """Lost-sample positions a < p < b of the stream, counted from a (tayf.core.quality)."""
        return [{"sample": p - a, "kind": "overflow", "lost": None, **_estimate(self.clock.lost_s(p))}
                for p in list(self._breaks) if a < p < b]

    def time_of(self, pos: int) -> datetime:
        """Wall-clock time of the sample at stream position pos."""
        return self.clock.time_of(pos) or utc_now() - timedelta(seconds=(self._total - pos) / self.sample_rate_hz)

    @property
    def position(self) -> int:
        """Stream position of the newest sample."""
        return self._total

    def take(self, pos: int | None, n: int, raw: bool = False) -> tuple[IQBlock | RawBlock | None, int | None, int]:
        """The n samples after stream position pos, for a consumer that follows the stream (the
        detector): (block or None if not there yet, next position, samples skipped). Starts at the
        newest samples when pos is None, and jumps to them when it fell behind half the ring buffer.
        raw: a RawBlock instead (listening mixes the bytes itself, cheaper)."""
        with self._lock:
            n = min(n, self._size // 2)
            skipped = 0
            if pos is not None and pos > self._total:          # the stream was restarted (new sample rate)
                pos = None
            start = max(self._total - n, self._valid_from) if pos is None else max(pos, self._valid_from)
            if self._total - start > (0.85 if raw else 0.5) * self._size:
                skipped = self._total - n - start
                start += skipped
            if self._total - start < n:
                return None, start, skipped
            data = self._copy(start, start + n)
            s, t, gaps = self.settings, self.time_of(start), self.breaks_between(start, start + n)
        if raw:
            return RawBlock(data, s.sample_rate_hz, s.center_freq_hz, start), start + n, skipped
        return IQBlock(to_complex(data, "ci8"), s.sample_rate_hz, s.center_freq_hz, t, start,
                       gaps=gaps, gaps_known=True, raw_adc=True, settings=s), start + n, skipped

    def latest(self, n: int) -> IQBlock | None:
        """The newest n samples, or None if fewer than n have arrived since the
        last setting change."""
        with self._lock:
            n = min(n, self._size)
            if self._total - self._valid_from < n:
                return None
            end = (self._total % self._size) * 2
            start = end - 2 * n
            raw = self._buf[start:end].copy() if start >= 0 else \
                np.concatenate([self._buf[start:], self._buf[:end]])
            s, a = self.settings, self._total - n
            t, gaps = self.time_of(a), self.breaks_between(a, a + n)
        return IQBlock(to_complex(raw, "ci8"), s.sample_rate_hz, s.center_freq_hz, t, a,
                       gaps=gaps, gaps_known=True, raw_adc=True, settings=s)

    def _copy(self, a: int, b: int) -> np.ndarray:
        """Raw samples a..b (absolute stream indices) from the ring buffer; caller holds the lock."""
        s, e = (a % self._size) * 2, (b % self._size) * 2
        return self._buf[s:e].copy() if s < e else np.concatenate([self._buf[s:], self._buf[:e]])

    def capture(self, seconds: float, timeout_s: float | None = None) -> IQBlock:
        """Collect `seconds` of fresh samples, longer than the ring buffer if needed:
        new samples are copied out as they arrive. A setting change (retune, gain)
        meanwhile restarts the capture, so it is all at one setting."""
        fs = self.sample_rate_hz
        n_want = int(seconds * fs)
        t_end = time.time() + (timeout_s or seconds * 3 + 2)
        parts, got, pos, valid, settings = [], 0, None, None, None
        while got < n_want:
            if time.time() > t_end:
                raise RuntimeError("Timed out collecting samples")
            time.sleep(0.05)
            with self._lock:
                if self.sample_rate_hz != fs:
                    raise RuntimeError("The sample rate changed during the capture")
                if pos is None or self._valid_from != valid:          # (re)start after a setting change
                    valid = self._valid_from
                    pos = max(self._total, valid)
                    parts, got, settings = [], 0, self.settings
                    continue
                if self._total - pos > self._size:           # part of what is still needed was overwritten already
                    raise RuntimeError("The capture fell behind the radio (PC too busy): inspect again")
                end = min(self._total, pos + n_want - got)
                if end > pos:
                    parts.append(self._copy(pos, end))
                    got += end - pos
                    pos = end
                if got >= n_want:
                    facts = self.facts(pos - got, pos)
        return IQBlock(to_complex(np.concatenate(parts), "ci8"), fs, settings.center_freq_hz, start_index=pos - got,
                       gaps_known=True, raw_adc=True, settings=settings, **facts)

    def facts(self, a: int, b: int) -> dict:
        """What an IQBlock of stream samples a .. b-1 says about them; caller holds the lock."""
        return {"start_time": self.time_of(a), "gaps": self.breaks_between(a, b), "in_recording": self._in_recording(a, b)}

    def read_block(self, n_samples: int) -> IQBlock | None:
        return self.latest(n_samples)

    # --- recording ------------------------------------------------------
    # The reader thread only hands raw chunks to a queue; a separate writer thread
    # does the disk writes, so a slow disk never stalls the USB stream.
    @property
    def recording(self) -> bool:
        return self._rec is not None

    def start_recording(self, base_path, description: str = "", seconds: float | None = None) -> SigMFWriter:
        """seconds: stop taking samples after exactly this much (the caller then finishes the file)."""
        with self._lock:
            if self._rec is not None:
                raise RuntimeError("Already recording")
            t0 = self.clock.time_of(self._total)
            writer = SigMFWriter(base_path, self.settings, "ci8", t0 or utc_now(), description)
            writer.extra_global["tayf:offset_tuning_hz"] = self.offset_hz
            self._rec_queue: queue.Queue = queue.Queue()
            self._rec_queued = 0              # samples waiting in the queue
            self.rec_dropped = 0              # samples lost because the disk could not keep up
            self._rec_in_file = 0             # samples accepted for the file so far
            self._rec_limit = None if seconds is None else max(1, int(round(seconds * self.sample_rate_hz)))
            self._rec_map = [(0, self._total)]     # (file position, stream position); one more after each disk drop
            self._rec_marks: list = []        # overflow marks whose length is still to be estimated: (mark, stream position)
            self._rec_t0_known = t0 is not None
            self._rec_t0 = time.perf_counter()
            self._rec = writer
            if self._valid_from > self._total:      # started while a change was still settling
                writer.new_capture(self._valid_from - self._total, self.settings, changed_at=0)
        self._rec_thread = threading.Thread(target=self._writer, args=(writer,),
                                            name="recording-writer", daemon=True)
        self._rec_thread.start()
        return writer

    def limit_reached(self) -> bool:
        return self._rec is not None and self._rec_limit is not None and self._rec_in_file >= self._rec_limit

    def _in_recording(self, a: int, b: int) -> dict | None:
        """Where stream samples a .. b-1 are in the recording being made; None unless all of them are, in one piece."""
        if self._rec is None:
            return None
        k = max((i for i, (_, s) in enumerate(self._rec_map) if s <= a), default=None)
        if k is None:
            return None
        f = self._rec_map[k][0] + a - self._rec_map[k][1]
        end = self._rec_map[k + 1][0] if k + 1 < len(self._rec_map) else self._rec_in_file
        if f + b - a > end:
            return None
        seg = [c for c in self._rec.captures if c["core:sample_start"] <= f][-1]
        return {"recording_id": self._rec.recording_id, "segment_id": seg["tayf:segment_id"],
                "sample_start": int(f), "sample_end": int(f + b - a)}

    def _estimate_marks(self, everything: bool = False) -> None:
        """How long each overflow was, once enough samples have followed it (or now, at the end)."""
        while self._rec_marks and (everything or self._total - self._rec_marks[0][1] > WINDOW_S * self.sample_rate_hz):
            mark, pos = self._rec_marks.pop(0)
            mark.update(_estimate(self.clock.lost_s(pos)))

    def _queue_for_recording(self, raw: np.ndarray) -> None:
        self._estimate_marks()
        if self._rec_limit is not None:
            raw = raw[:2 * max(0, self._rec_limit - self._rec_in_file)]
            if not len(raw):
                return
        if self._rec_queued > 2 * self.sample_rate_hz:      # > 2 s behind: disk too slow
            self.rec_dropped += len(raw) // 2
            self._mark_in_recording("disk too slow", len(raw) // 2)
            if self._rec_map[-1][0] == self._rec_in_file:
                self._rec_map.pop()
            self._rec_map.append((self._rec_in_file, self._total))
            return
        self._rec_in_file += len(raw) // 2
        self._rec_queued += len(raw) // 2
        self._rec_queue.put(raw.copy())

    def _mark_in_recording(self, kind: str, lost: int | None) -> None:
        """Note a break at the current end of the file (one entry per place)."""
        marks = self._rec.extra_global["tayf:discontinuities"]
        if marks and marks[-1]["sample"] == self._rec_in_file and marks[-1]["kind"] == kind:
            if lost is None or marks[-1]["lost"] is None:
                return                                   # the same overflow, reported again
            marks[-1]["lost"] += lost
        else:
            marks.append({"sample": self._rec_in_file, "kind": kind, "lost": lost})
            if lost is None:
                self._rec_marks.append((marks[-1], self._total))
        if lost is not None:
            marks[-1]["lost_s"] = round(marks[-1]["lost"] / self.sample_rate_hz, 6)

    def _writer(self, writer: SigMFWriter) -> None:
        while True:
            raw = self._rec_queue.get()
            if raw is None:
                return
            writer.write_raw(raw)
            self._rec_queued -= len(raw) // 2

    def recording_status(self) -> dict | None:
        w = self._rec
        if w is None:
            return None
        return {"name": w.meta_path.name.removesuffix(".sigmf-meta"),
                "seconds": round(time.perf_counter() - self._rec_t0, 1),
                "mbytes": round(w.n_bytes / 1e6, 1), "segments": sum(not c.get("tayf:settling") for c in w.captures),
                "dropped_samples": self.rec_dropped,
                "limit_s": None if self._rec_limit is None else round(self._rec_limit / self.sample_rate_hz, 3)}

    def stop_recording(self) -> Path | None:
        """Finish the recording and return its meta path (None if not recording)."""
        with self._lock:
            writer, self._rec = self._rec, None
            if writer is not None:
                self._estimate_marks(everything=True)
                if not self._rec_t0_known:           # the recording began before the first sample came
                    writer.start_time = self.clock.time_of(self._rec_map[0][1]) or writer.start_time
        if writer is None:
            return None
        self._rec_queue.put(None)
        self._rec_thread.join()
        if self.rec_dropped:
            writer.extra_global["tayf:dropped_samples"] = self.rec_dropped
        return writer.close()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
            self._thread = None
        self.radio.stop()

    def close(self) -> None:
        self.stop_recording()
        self.stop()
        self.radio.close()
