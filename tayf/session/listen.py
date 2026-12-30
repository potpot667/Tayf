"""Listening to one signal, live or from a recording: a thread that follows the samples at its own pace
(like the detector's) and keeps the last seconds of sound for the browser connection (/ws/audio).

Live: reads the ring buffer; when the PC falls behind it skips ahead, and the time skipped is counted and
filled with silence. Recording: the sound sets the pace (1x) and the display follows it (`audible`).
It never takes the session's lock.
"""
from __future__ import annotations

import itertools
import sys
import threading
import time
from collections import deque
from datetime import timedelta

import numpy as np

from ..dsp.audio import FS_AUDIO, MODES, AudioDemod

BLOCK_S = 0.05
HEAD_START_S = 0.3              # live: begin this far back in the ring buffer, so the sound starts at once
LEAD_S = 0.4                    # recordings: sound is prepared this far ahead
OUT_OF_RANGE_S = 1.0            # a retune may leave the signal out for this long before listening stops
HAND_OVER_S = 0.0005            # threads share Python in turns of 5 ms by default: too long to wait many times per block
NO_CLIENT_S = 10.0              # nobody connected: stop


def in_range(f_hz: float, mode: str, fs: float, center: float) -> bool:
    return abs(f_hz - center) + 0.35 * MODES[mode].width_hz <= 0.5 * fs


class Listener:
    _ids = itertools.count(1)

    def __init__(self, source, recording: bool, f_hz: float, mode: str, squelch: bool = True, playback=None, on_end=None):
        self.src, self.recording, self.playback, self.on_end = source, recording, playback, on_end
        self.f_hz, self.mode, self.squelch = float(f_hz), mode, squelch
        self.id = next(self._ids)
        self.ended: str | None = None               # why it stopped
        self.skipped_s = 0.0
        self.demod: AudioDemod | None = None
        self.center_in_channel = False
        self.chunks: deque = deque(maxlen=int(4 / BLOCK_S))         # (sequence number, int16 bytes)
        self.seq = 0
        self.gen = 0                                # +1: what the browser still holds is out of date
        self.clients = 0
        self._last_client = time.monotonic()
        self._stop = threading.Event()
        self._jump: int | None = None
        self._move: float | None = None             # go to this frequency at the next step
        self.heard: deque = deque(maxlen=50)        # radios: transmissions, [{"at", "seconds", "snr_db"}], newest last
        self._over: dict | None = None              # the one being heard now
        self._out_since: float | None = None
        self._pos = source.position if recording else None
        self._base = (time.monotonic(), self._pos)
        self._thread = threading.Thread(target=self._run, name="listener", daemon=True)

    # --- control ----------------------------------------------------------
    def start(self) -> "Listener":
        self._setup(*self._tuning())                # an impossible request fails here, not in the thread
        self._thread.start()
        return self

    def stop(self, reason: str = "Stopped") -> None:
        if self.ended is None:
            self.ended = reason
            self._stop.set()
            if self.on_end:
                self.on_end()

    def jump(self, pos: int) -> None:
        """Recording: the play position was moved."""
        self._jump = int(pos)

    def time_at(self, pos: int):
        if self.recording:
            rec = self.src.recording
            return rec.start_time + timedelta(seconds=pos / self.src.settings.sample_rate_hz)
        return self.src.time_of(pos)

    def move(self, f_hz: float) -> None:
        """Another signal of the same kind, without stopping."""
        self.f_hz = self._move = float(f_hz)

    @property
    def rds(self):
        d = self.demod                              # a decoder belongs to one frequency, also in the middle of a move
        return d.rds if d and getattr(d, "f_hz", None) == self.f_hz else None

    @property
    def audible(self) -> int:
        """Recording: the sample being heard now (what the display should show)."""
        if self._jump is not None:
            return self._jump
        t, p = self._base
        return int(max(p, min(self._pos, p + (time.monotonic() - t) * self.src.settings.sample_rate_hz)))

    def status(self) -> dict:
        d = self.demod
        snr = d.snr_db if d else None
        good, fair = (20, 12) if self.mode == "WBFM" else (15, 8)
        return {"id": self.id, "active": self.ended is None, "ended": self.ended, "f_hz": self.f_hz, "mode": self.mode,
                "label": MODES[self.mode].label, "width_hz": MODES[self.mode].width_hz, "squelch": self.squelch,
                "snr_db": round(snr, 1) if snr is not None else None, "open": bool(d and d.open),
                "quality": None if snr is None else "good" if snr >= good else "fair" if snr >= fair else "weak",
                "station": self.rds.status() if self.rds else None,
                "heard": list(self.heard) if self.mode != "WBFM" else None,
                "skipped_s": round(self.skipped_s, 2), "center_in_channel": self.center_in_channel,
                "paused": bool(self.recording and self.playback and not self.playback.playing)}

    def since(self, seq: int) -> list:
        return [c for c in list(self.chunks) if c[0] > seq]

    # --- the thread ---------------------------------------------------------
    def _tuning(self) -> tuple[float, float]:
        s = self.src.settings if not self.recording else self.src.recording.settings_at(min(self._pos, self.src.recording.n_samples - 1))
        return s.sample_rate_hz, s.center_freq_hz

    def _setup(self, fs: float, center: float) -> bool:
        """Demodulator for these receiver settings; False when the signal is outside the received range."""
        off = self.f_hz - center
        if not in_range(self.f_hz, self.mode, fs, center):
            self._out_since = self._out_since or time.monotonic()
            if self.demod is None or time.monotonic() - self._out_since > OUT_OF_RANGE_S:
                raise RuntimeError(f"{self.f_hz / 1e6:.3f} MHz is outside the received range: tune closer to it")
            return False
        self._out_since = None
        if self.demod is None or self._key[0] != fs:
            self.demod = AudioDemod(self.mode, fs, off, self.squelch)
            self.demod.f_hz = self.f_hz
        elif self._key[1] != center:
            self.demod.channel.set_offset(off)
        self._key = (fs, center)
        self.center_in_channel = abs(off) < 0.5 * MODES[self.mode].width_hz
        return True

    def _do_move(self) -> None:
        self._move = None
        self.demod = self._new_demod()
        self._out_since, self._over = None, None
        self.heard.clear()
        self.gen += 1
        if self.recording:
            self._pos = self.audible
            self._base = (time.monotonic(), self._pos)
        else:
            self._pos = self._head_start()

    def _new_demod(self) -> AudioDemod:
        f = self.f_hz
        d = AudioDemod(self.mode, *self._demod_args(f))
        d.f_hz = f
        return d

    def _demod_args(self, f_hz: float) -> tuple:
        fs, center = self._tuning()
        self._key = (fs, center)
        lim = 0.5 * fs                              # out of range for a moment (the retune is on its way): any legal offset
        return fs, float(np.clip(f_hz - center, -lim, lim)), self.squelch

    def _head_start(self) -> int | None:
        fs = self.src.sample_rate_hz
        return max(0, self.src.position - int(HEAD_START_S * fs)) if fs else None

    def _note_transmission(self, seconds: float) -> None:
        """Radios: when somebody talked, how long, how strong."""
        if self.mode == "WBFM":
            return
        if self.demod.open:
            if self._over is None:
                self._over = {"at": self.time_at(self._pos).astimezone().strftime("%H:%M:%S"), "seconds": 0.0, "snr_db": -99.0}
                self.heard.append(self._over)
            self._over["seconds"] = round(self._over["seconds"] + seconds, 2)
            self._over["snr_db"] = round(max(self._over["snr_db"], self.demod.snr_db), 1)
        else:
            self._over = None

    def _emit(self, audio: np.ndarray) -> None:
        if len(audio):
            self.seq += 1
            self.chunks.append((self.seq, (audio * 32767).astype("<i2").tobytes()))

    def _silence(self, seconds: float) -> None:
        self._emit(np.zeros(int(seconds * FS_AUDIO), np.float32))

    ready = staticmethod(lambda: True)          # set by the session: other heavy work has paused

    def _run(self) -> None:
        sys.setswitchinterval(HAND_OVER_S)
        t = time.monotonic()
        while not self.ready() and time.monotonic() - t < 5 and not self._stop.is_set():
            time.sleep(0.02)
        self._base = (time.monotonic(), self._pos)
        if not self.recording:
            self._pos = self._head_start()
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                if self.clients:
                    self._last_client = now
                elif now - self._last_client > NO_CLIENT_S:
                    self.stop("No browser is listening")
                    break
                if self._move is not None:
                    self._do_move()
                if not (self._step_recording() if self.recording else self._step_live()):
                    time.sleep(0.005)
        except RuntimeError as e:
            self.stop(str(e))
        except Exception as e:                      # said, never a silent end
            self.stop(f"Listening failed: {type(e).__name__}: {e}")
        finally:
            if not any(t.name == "listener" and t is not threading.current_thread() for t in threading.enumerate()):
                sys.setswitchinterval(0.005)

    def _step_live(self) -> bool:
        src = self.src
        fs = src.sample_rate_hz
        if not fs:
            return False
        waiting = src.position - self._pos if self._pos is not None else 0
        n = int(min(max(BLOCK_S * fs, waiting), 4 * BLOCK_S * fs))          # late: one large step is cheaper than many
        block, nxt, skipped = src.take(self._pos, n, raw=True)
        if block is None:
            if self._pos is None:
                self._pos = nxt
            return False
        fs = block.sample_rate_hz
        if self._pos is not None and block.start_index != self._pos:        # settings changed, or fell behind
            gap = (block.start_index - self._pos) / fs
            self.skipped_s += skipped / fs
            if self.demod:
                self.demod.reset()
            if 0 < gap < 0.5:
                self._silence(gap)
        self._pos = nxt
        if self._setup(fs, block.center_freq_hz):
            self._emit(self.demod.process(block.samples))
            self._note_transmission(n / fs)
        else:
            self._silence(BLOCK_S)
        return True

    def _step_recording(self) -> bool:
        rec, fs = self.src.recording, self.src.settings.sample_rate_hz
        if self._jump is not None:
            self._pos, self._jump = self._jump, None
            self._base = (time.monotonic(), self._pos)
            self.gen += 1
            self.demod.reset()
        if not self.playback.playing:
            if self._pos != self.audible or self._base[1] != self._pos:     # just paused: back to what was heard
                p = self.audible
                self._pos = p
                self.gen += 1
                self.demod.reset()
            self._base = (time.monotonic(), self._pos)
            return False
        t, p = self._base
        ahead = (self._pos - p) / fs - (time.monotonic() - t)
        if self._pos >= rec.n_samples:
            if ahead <= -0.2:
                self.stop("End of the recording")
            return False
        if ahead > LEAD_S:
            return False
        if ahead < 0:                               # the PC did not keep up: go on from here
            self._base = (time.monotonic(), self._pos)
        seg = rec.segment_at(self._pos)
        n = min(int(BLOCK_S * fs), seg["end"] - self._pos)
        if seg["start"] == self._pos:
            self.demod.reset()
        if seg["capture"].get("tayf:settling") or not self._setup(fs, rec.frequency_at(self._pos)):
            self._silence(n / fs)
        else:
            x = np.frombuffer(rec.raw_bytes(self._pos, self._pos + n), np.int8) if rec.datatype == "ci8" else rec.read(self._pos, n).samples
            self._emit(self.demod.process(x))
            self._note_transmission(n / fs)
        self._pos += n
        return True
