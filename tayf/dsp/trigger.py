"""Burst trigger: wait for RF activity in a band, then capture the whole burst.

Fed with consecutive I/Q blocks (live or from a file), it measures the power inside
the band in short windows (one batched FFT per block: each window's bins inside the
band are summed) and compares it with the band's noise level:

  - noise reference: FCME over the recent window powers (the detector's method), so
    bursts during arming do not raise it; refreshed while armed;
  - trigger: the level stays over the threshold for CONFIRM consecutive windows (a
    single noise spike never triggers; those are counted as "ignored"), right after at
    least QUIET_S of quiet: a burst's START. Armed while a transmission is already on, it
    waits for the next start instead of capturing from the middle of a frame;
  - end: the level stays under threshold - 3 dB for `post_s` (the hang time, so the
    gaps inside a frame do not end the capture), or the capture reaches `max_s`;
  - the capture runs from `pre_s` before the trigger to the end.

It only decides sample indices; the caller keeps the samples.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy import fft as sp_fft

from .detect import fcme, threshold_factor

CONFIRM = 2              # consecutive windows over the threshold to trigger
LEARN_S = 0.2            # noise reference needs this much signal-free time first
REF_EVERY_S = 0.25       # reference refresh while armed
REF_SPAN_S = 2.0         # ... from this much history
HYSTERESIS_DB = 3.0      # the burst continues while over threshold - this
QUIET_S = 0.01           # quiet needed before a start: longer than the gaps between pulses
                         # (~1 ms), shorter than the gaps between a key fob's frames (10+ ms)


@dataclass
class TriggerConfig:
    offset_hz: float                 # band centre relative to the I/Q centre
    bw_hz: float                     # band width
    threshold_db: float = 10.0       # over the noise reference
    pre_s: float = 0.05
    post_s: float = 0.2
    max_s: float = 3.0


def window_len(fs: float, bw_hz: float) -> int:
    """Window length: >= 4 FFT bins inside the band, and >= 0.25 ms; a power of two."""
    n = max(4 * fs / max(bw_hz, 1.0), 0.25e-3 * fs, 64)
    return int(2 ** np.ceil(np.log2(n)))


class BurstTrigger:
    def __init__(self, fs: float, cfg: TriggerConfig, prior: "BurstTrigger | None" = None):
        """prior: the trigger that just captured a burst ("keep waiting"): its noise history is
        taken over, so the new one is armed at once instead of learning the noise again (a
        burst during that learning time would be missed)."""
        if cfg.threshold_db < 3:
            raise ValueError("The threshold must be at least 3 dB over the noise")
        self.fs, self.cfg = fs, cfg
        self.W = window_len(fs, cfg.bw_hz)
        f = np.fft.fftfreq(self.W, 1 / fs)
        self.bins = np.abs(f - cfg.offset_hz) <= cfg.bw_hz / 2
        if self.bins.sum() < 1:
            raise ValueError("The band is narrower than one FFT bin")
        self.k_eff = max(1.0, self.bins.sum() / 1.5)          # Hann window: neighbouring bins are correlated
        self.win = np.hanning(self.W).astype(np.float32)
        self.win_s = self.W / fs
        self._rest = np.zeros(0, np.complex64)
        self._rest_start = 0
        self._hist: deque = deque(maxlen=int(REF_SPAN_S / self.win_s))
        self._since_ref = 0
        self.ref: float | None = None                          # noise power per window (linear)
        self.level_db: float | None = None                     # latest window over the reference
        self.peak_db: float | None = None                      # highest while capturing
        self.state = "learning"                                # learning, armed, capturing, done
        self.trigger_index: int | None = None                  # first sample of the triggering window
        self.start_index: int | None = None                    # capture start (trigger - pre)
        self.end_index: int | None = None
        self.ignored = 0                                       # single-window spikes that did not trigger
        self._run = 0
        self._quiet = 0                                        # windows under threshold - hysteresis, in a row
        self._pre_quiet = 0                                    # ... just before the current run over threshold
        self._need_quiet = max(1, int(np.ceil(QUIET_S / self.win_s)))
        self.busy = False                                      # already on when armed: waiting for a pause
        self._last_active: int | None = None
        self._act_start: int | None = None                     # first active window after >= QUIET_S of quiet
        if prior is not None and prior.ref is not None and prior.W == self.W:
            self._hist.extend(prior._hist)
            self.ref = prior.ref
            self.state = "armed"
            self._quiet = self._need_quiet                     # the capture ended with post_s of quiet

    def feed(self, x: np.ndarray, start: int) -> str:
        """Process samples x whose first sample has stream index `start` (contiguous with the
        previous call). Returns the state."""
        if self.state == "done":
            return self.state
        if len(self._rest) and self._rest_start + len(self._rest) != start:
            self._rest = np.zeros(0, np.complex64)                 # not contiguous: start fresh
        if not len(self._rest):
            self._rest_start = start
        x = np.concatenate([self._rest, x.astype(np.complex64, copy=False)])
        n = len(x) // self.W
        if n == 0:
            self._rest = x
            return self.state
        X = sp_fft.fft(x[:n * self.W].reshape(n, self.W) * self.win, axis=1, workers=-1)
        p = (np.abs(X[:, self.bins]) ** 2).sum(axis=1)
        base = self._rest_start
        self._rest, self._rest_start = x[n * self.W:], base + n * self.W
        for i, pw in enumerate(p):
            self._window(float(pw), base + i * self.W)
            if self.state == "done":
                break
        return self.state

    def _update_ref(self) -> None:
        h = np.array(self._hist)
        noise, _ = fcme(h, threshold_factor(1e-3, self.k_eff))
        self.ref = float(noise)

    def _window(self, pw: float, idx: int) -> None:
        c = self.cfg
        if self.state in ("learning", "armed"):
            self._hist.append(pw)
            self._since_ref += 1
            if self.state == "learning":
                if len(self._hist) * self.win_s >= LEARN_S:
                    self._update_ref()
                    self.state = "armed"
                return
            if self._since_ref * self.win_s >= REF_EVERY_S:
                self._update_ref()
                self._since_ref = 0
        self.level_db = 10 * np.log10(pw / self.ref + 1e-30)
        if self.state == "armed":
            if self.level_db >= c.threshold_db:
                if self._run == 0:
                    self._pre_quiet = self._quiet
                if self._quiet >= self._need_quiet:
                    # activity after real quiet: a burst may start here, even if its first pulse
                    # is a single window (short OOK pulses are "spikes" until the run confirms)
                    self._act_start = idx
                self._run += 1
                self._quiet = 0
                if self._run >= CONFIRM and self._act_start is None:
                    self.busy = True                               # mid-transmission: not a start
                elif self._run >= CONFIRM:
                    self.state = "capturing"
                    self.trigger_index = self._act_start
                    self.start_index = max(0, self.trigger_index - int(c.pre_s * self.fs))
                    self._last_active = idx
                    self.peak_db = self.level_db
            else:
                if 0 < self._run < CONFIRM:
                    self.ignored += 1
                self._run = 0
                if self.level_db < c.threshold_db - HYSTERESIS_DB:
                    self._quiet += 1
                    if self._quiet >= self._need_quiet:
                        self.busy = False
                        self._act_start = None                     # a lone spike, then quiet again: forget it
                else:
                    self._quiet = 0
            return
        # capturing
        self.peak_db = max(self.peak_db, self.level_db)
        if self.level_db >= c.threshold_db - HYSTERESIS_DB:
            self._last_active = idx
        end = idx + self.W
        if end - self._last_active - self.W >= c.post_s * self.fs or end - self.trigger_index >= c.max_s * self.fs:
            self.end_index = end
            self.state = "done"

    def status(self) -> dict:
        return {"state": self.state, "level_db": None if self.level_db is None else round(self.level_db, 1),
                "peak_db": None if self.peak_db is None else round(self.peak_db, 1),
                "noise_dbfs": None if self.ref is None else round(10 * np.log10(self.ref / self.W ** 2 / 0.375 + 1e-30), 1),
                "threshold_db": self.cfg.threshold_db, "window_ms": round(1e3 * self.win_s, 3), "ignored": self.ignored,
                "busy": self.busy}
