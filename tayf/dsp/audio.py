"""Sound from one signal: broadcast FM, narrow FM (two-way radios) and AM, block after block, 48 kHz mono.

FM: the audio is the speed at which the phase turns. AM: it is the strength around the carrier.
Each block also reports the signal-to-noise ratio, which drives the squelch (silence when nobody transmits).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from .rds import RDS
from .stream import ChannelStream, Resampler

FS_AUDIO = 48_000


@dataclass(frozen=True)
class Mode:
    label: str
    width_hz: float
    fs_hz: float                # sample rate of the cut-out channel
    audio_hz: float             # highest audio frequency kept
    taps: int
    highpass_hz: float


MODES = {
    # 16.75 kHz: halfway between the audio (15 kHz) and the stereo pilot (19 kHz)
    "WBFM": Mode("FM broadcast", 200e3, 250e3, 16.75e3, 224, 20),
    "NBFM": Mode("Narrow FM", 16e3, 50e3, 3.6e3, 128, 300),        # 300 Hz: removes squelch tones (67-254 Hz)
    "AM": Mode("AM", 10e3, 50e3, 4.2e3, 128, 120),
}
FM_BAND = (87.5e6, 108e6)
FM_RASTER_HZ = 100e3
SNR_OPEN_DB, SNR_CLOSE_DB = 6.0, 3.0            # squelch, narrow FM and AM
WB_OPEN_DB, WB_CLOSE_DB = 3.0, 1.0             # broadcast FM: silence between stations
SQ_BLOCK_S, SQ_AHEAD = 0.01, 5                  # judged every 10 ms, 50 ms ahead: closes before the noise is heard
SQ_KEY_BLOCKS = 3
LEVEL_DB, LEVEL_BOOST_DB, LEVEL_GATE_DB = -20.0, 18.0, -42.0    # narrow FM: automatic volume (quiet speakers)


def guess_mode(f_hz: float, bw_hz: float | None = None) -> str:
    """Best starting guess when no classifier answer is there."""
    if FM_BAND[0] <= f_hz <= FM_BAND[1] or (bw_hz or 0) >= 80e3:
        return "WBFM"
    return "AM" if 108e6 < f_hz <= 137e6 else "NBFM"


def station_frequency(f_hz: float, mode: str) -> float:
    """Broadcast stations sit on a 100 kHz grid; a measured centre is a few kHz off (the programme moves it)."""
    near = round(f_hz / FM_RASTER_HZ) * FM_RASTER_HZ
    return near if mode == "WBFM" and FM_BAND[0] <= f_hz <= FM_BAND[1] and abs(near - f_hz) <= 30e3 else f_hz


def snr_constant_envelope(y: np.ndarray) -> np.ndarray:
    """SNR in the channel (dB), one per row, from how steady the envelope is: FM is steady, noise is not
    (M2M4 estimator)."""
    p = np.abs(y) ** 2
    m2 = np.maximum(p.mean(1), 1e-30)
    s = np.sqrt(np.clip(2 - (p ** 2).mean(1) / m2 ** 2, 1e-4, 0.9999))    # signal share of the power
    return 10 * np.log10(s / (1 - s))


def snr_carrier(y: np.ndarray, share: float = 1.0) -> np.ndarray:
    """Carrier over the noise in the channel (dB), one per row: the strongest line of the spectrum against
    all the rest estimated from its median bin. Noise alone has no line that stands out.
    share: the part of the spectrum the channel filter lets through."""
    n = y.shape[1]
    P = np.abs(np.fft.fft(y * np.hanning(n))) ** 2
    P = np.fft.fftshift(P, axes=1)[:, np.abs(np.fft.fftshift(np.fft.fftfreq(n))) <= share / 2]
    noise = np.maximum(np.median(P, axis=1) / np.log(2), 1e-30)
    k = P.argmax(1)
    line = sum(P[np.arange(len(P)), np.clip(k + j, 0, P.shape[1] - 1)] for j in (-1, 0, 1)) - 3 * noise
    return 10 * np.log10(np.maximum(line, 1e-30) / (noise * P.shape[1]))


class AudioDemod:
    """process(x): wide complex samples in, 48 kHz audio in -1..1 out."""

    def __init__(self, mode: str, fs_hz: float, offset_hz: float, squelch: bool = True):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {list(MODES)}")
        self.mode, self.m, self.squelch = mode, MODES[mode], squelch
        self.channel = ChannelStream(fs_hz, offset_hz, self.m.width_hz, self.m.fs_hz)
        fs = self.channel.fs
        self._rs = Resampler(fs, FS_AUDIO, self.m.audio_hz, self.m.taps)
        self._hp = signal.butter(1 if mode == "WBFM" else 4, self.m.highpass_hz, "highpass", fs=FS_AUDIO, output="sos")
        if mode != "AM":                        # undo the transmitter's treble boost
            tau = 50e-6 if mode == "WBFM" else 1 / (2 * np.pi * 300)
            a = np.exp(-1 / (fs * tau))
            self._de = ([1 - a], [1, -a])
            self._gain = 0.6 / 75e3 if mode == "WBFM" else 0.5 / 2.5e3 * np.hypot(1, 1e3 / 300)    # unity at 1 kHz
        self.rds = RDS(fs) if mode == "WBFM" else None      # station name and text
        self.snr_db = -20.0
        self.reset()

    def reset(self) -> None:
        self.channel.reset()
        self._rs.reset()
        if self.rds:
            self.rds.reset()
        self._last, self._carrier = None, None
        self._zde, self._zhp = np.zeros(1), np.zeros((len(self._hp), 2))
        self._y, self._d, self._snr = np.empty(0, np.complex64), np.empty(0), np.empty(0)     # waiting for the squelch
        self.open, self._wait, self._g, self._boost_db = False, 0, 0.0, 6.0

    def process(self, x: np.ndarray) -> np.ndarray:
        y = self.channel.process(x)
        if not len(y):
            return np.empty(0, np.float32)
        d = self._detect(y)
        if self.mode == "WBFM":
            self.snr_db = float(snr_constant_envelope(y[None])[0])
            self.open = self.snr_db >= (WB_CLOSE_DB if self.open else WB_OPEN_DB)
            d = self._fade(d[None], np.array([self.open or not self.squelch]))
        else:
            d = self._gate(y, d)
        if not len(d):
            return np.empty(0, np.float32)
        a, self._zhp = signal.sosfilt(self._hp, self._rs.process(d), zi=self._zhp)
        if self.mode == "NBFM" and len(a):
            a = self._auto_volume(a)
        return np.clip(a, -1, 1).astype(np.float32)

    def _detect(self, y: np.ndarray) -> np.ndarray:
        fs = self.channel.fs
        if self.mode == "AM":
            a = np.exp(-1 / (fs * 0.15))        # the carrier's level, over 0.15 s: also the volume control
            out = []
            for e in np.array_split(np.abs(y), max(1, int(len(y) / fs / SQ_BLOCK_S))):
                m = float(e.mean())
                if self._carrier is None or not 0.5 < m / max(self._carrier, 1e-12) < 2:
                    self._carrier = m           # a transmission starts or ends: go there at once
                c, z = signal.lfilter([1 - a], [1, -a], e, zi=[a * self._carrier])
                self._carrier = float(z[0] / a)
                out.append(0.7 * (e / np.maximum(c, 1e-9) - 1))
            return np.concatenate(out)
        prev = np.concatenate([[self._last if self._last is not None else y[0]], y[:-1]])
        self._last = y[-1]
        f = np.angle(y * np.conj(prev)) * fs / (2 * np.pi)
        if self.rds:
            self.rds.process(f)
        d, self._zde = signal.lfilter(*self._de, f * self._gain, zi=self._zde)
        return d

    def _gate(self, y: np.ndarray, d: np.ndarray) -> np.ndarray:
        """Squelch: every 10 ms block is kept back until the next 5 are judged. Opens on two good blocks in
        a row (plus 30 ms for the click of the key), closes just before the last good one when the 4 after it
        are bad too (a short fade does not cut)."""
        B = int(round(SQ_BLOCK_S * self.channel.fs))
        self._y, self._d = np.concatenate([self._y, y]), np.concatenate([self._d, d])
        n = len(self._y) // B
        if n:
            rows, self._y = self._y[:n * B].reshape(n, B), self._y[n * B:]
            new = snr_carrier(rows, 0.9 * self.m.width_hz / self.channel.fs) if self.mode == "AM" else snr_constant_envelope(rows)
            self._snr = np.concatenate([self._snr, new])
            self.snr_db = float(np.median(self._snr[-10:]))
        k = len(self._snr) - SQ_AHEAD
        if k <= 0:
            return np.empty(0)
        on = np.zeros(k, bool)
        for i in range(k):
            ahead = self._snr[i:i + SQ_AHEAD]
            was = self.open
            self.open = bool((ahead[1:] >= SNR_CLOSE_DB).any() if was else (ahead[:2] >= SNR_OPEN_DB).all())
            self._wait = 0 if not self.open else self._wait - 1 if was else SQ_KEY_BLOCKS
            on[i] = (self.open and self._wait <= 0) or not self.squelch
        out = self._fade(self._d[:k * B].reshape(k, B), on)
        self._d, self._snr = self._d[k * B:], self._snr[k:]
        return out

    def _fade(self, rows: np.ndarray, on: np.ndarray) -> np.ndarray:
        """Switch blocks on and off with 5 ms ramps, so it never clicks."""
        n = min(rows.shape[1], int(0.005 * self.channel.fs))
        before = np.concatenate([[self._g], on[:-1].astype(float)])[:, None]
        after = on.astype(float)[:, None]
        g = np.repeat(after, rows.shape[1], axis=1)
        g[:, :n] = before + (after - before) * (np.arange(1, n + 1) / n)
        self._g = float(on[-1])
        return (rows * g).ravel()

    def _auto_volume(self, a: np.ndarray) -> np.ndarray:
        """Quiet speakers up, loud ones down: down within a few tenths of a second, up slowly (10 dB/s), and only
        while someone talks."""
        rms = 10 * np.log10(np.mean(a ** 2) + 1e-12)
        want = np.clip(LEVEL_DB - rms, -10, LEVEL_BOOST_DB)
        old = self._boost_db
        if rms > LEVEL_GATE_DB:
            t = len(a) / FS_AUDIO
            self._boost_db = float(np.clip(want, old - 60 * t, old + 10 * t))
        ramp = np.minimum(np.arange(1, len(a) + 1) / (0.005 * FS_AUDIO), 1)
        return a * 10 ** ((old + (self._boost_db - old) * ramp) / 20)
