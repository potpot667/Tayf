"""When was each sample of a live stream received, and how much was lost in an overflow?

The radio numbers nothing and reports an overflow without saying how long it was. What Tayf does know is when each
chunk arrived. With T samples received at time t, the offset t - T/fs is the start of the stream plus the delivery
delay. The delay varies (it is never negative), so the smallest offset of the last seconds is the best estimate.
Lost samples make that smallest offset jump, by exactly the time that is missing.

So every time here is an estimate, good to a few ms while the PC keeps up, and is stored as one.
"""
from __future__ import annotations

import time
from collections import deque
from datetime import datetime, timedelta

from ..core.models import utc_now

BIN_S = 0.25            # one smallest offset is kept per this much signal
WINDOW_S = 3.0          # offsets this close to a sample say when it came (longer: the radio's own clock drifts)
MAX_BINS = 2400         # ten minutes


class StreamClock:
    """Not locked: the caller holds the source's lock."""

    def __init__(self, fs: float):
        self.fs = fs
        self.last_t: float | None = None                # when the newest chunk arrived, and its size
        self.last_n = 0
        self._bins: deque = deque(maxlen=MAX_BINS)       # [stretch, position, smallest offset]
        self._starts: deque = deque([(0, 0)], maxlen=10_000)      # (stretch, first position): a new one after each loss

    def add(self, total: int, n: int, t: float | None = None) -> None:
        """A chunk of n samples arrived; total: samples received so far, this chunk included."""
        t = time.perf_counter() if t is None else t
        self.last_t, self.last_n = t, n
        k, off = self._starts[-1][0], t - total / self.fs
        if self._bins and self._bins[-1][0] == k and total - self._bins[-1][1] < BIN_S * self.fs:
            self._bins[-1][2] = min(self._bins[-1][2], off)
        else:
            self._bins.append([k, total, off])

    def add_break(self, pos: int) -> None:
        """Samples are missing just before stream position pos."""
        if self._starts[-1][1] != pos:
            self._starts.append((self._starts[-1][0] + 1, pos))

    def _offset(self, k: int, pos: int) -> float | None:
        """Smallest offset of stretch k near pos (the nearest one there is, if none is close)."""
        best, near = None, None
        for s, p, off in reversed(self._bins):
            if s < k:
                break
            if s > k:
                continue
            d = abs(p - pos)
            if d <= WINDOW_S * self.fs:
                best = off if best is None else min(best, off)
            elif best is not None and p < pos:
                break
            if near is None or d < near[0]:
                near = (d, off)
        return best if best is not None else near and near[1]

    def time_of(self, pos: int) -> datetime | None:
        """Wall-clock time of the sample at stream position pos; None while nothing is known."""
        k = next((s for s, p in reversed(self._starts) if p <= pos), None)
        off = None if k is None else self._offset(k, pos)
        if off is None:
            return None
        return utc_now() - timedelta(seconds=time.perf_counter() - (off + pos / self.fs))

    def lost_s(self, pos: int) -> float | None:
        """Estimated seconds missing just before pos; None when nothing arrived on one of the two sides."""
        k = next((s for s, p in reversed(self._starts) if p == pos), None)
        if not k:
            return None
        before, after = self._offset(k - 1, pos), self._offset(k, pos)
        return None if before is None or after is None else round(max(0.0, after - before), 6)

    def late(self) -> int:
        """Samples that should have arrived by now but have not, beyond one normal chunk (a stall, or a slow
        call to the radio): they still belong to whatever was set before."""
        if self.last_t is None:
            return 0
        return max(0, int(min(1.0, time.perf_counter() - self.last_t) * self.fs) - self.last_n)
