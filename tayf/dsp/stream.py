"""One signal, followed without gaps: cut one channel out of the wide stream, block after block.

Two stages (ChannelStream): a coarse one that works on the raw 20 MS/s cheaply, and a fine one with the
sharp filter. Fine stage: overlap-save fast convolution: one FFT of the wide block, keep the bins around the signal, apply the
channel filter to them, short inverse FFT. The output is the signal at 0 Hz at a low sample rate, and
consecutive outputs join exactly (filter history and oscillator phase carry over). Every live
demodulator (docs/live_demodulation_plan.md) starts from this.
"""
from __future__ import annotations

import numpy as np
from scipy import fft as sfft
from scipy import signal


class FineChannel:
    M = 1024                                    # output samples per FFT; a quarter of them is filter history

    def __init__(self, fs_hz: float, offset_hz: float, width_hz: float, fs_out_hz: float):
        self.D = max(1, int(round(fs_hz / fs_out_hz)))
        self.fs_in, self.fs = float(fs_hz), fs_hz / self.D
        if self.fs < 1.05 * width_hz:
            raise ValueError(f"The sample rate ({fs_hz / 1e3:.0f} kHz) is too low for a {width_hz / 1e3:.0f} kHz channel")
        self.width = float(width_hz)
        self.N, self.hop = self.M * self.D, 3 * self.M * self.D // 4
        h = signal.firwin(self.M // 4 + 1, width_hz / 2, window=("kaiser", 8.0), fs=self.fs)
        self._H = (np.fft.fft(h, self.M) / self.D).astype(np.complex64)
        self._k = np.fft.fftfreq(self.M, 1 / self.M).astype(int)
        self.set_offset(offset_hz)
        self.reset()

    def set_offset(self, offset_hz: float) -> None:
        self.offset = float(offset_hz)
        self._k0 = int(round(offset_hz * self.N / self.fs_in))
        self._idx = (self._k + self._k0) % self.N
        self._fine = 2 * np.pi * (offset_hz - self._k0 * self.fs_in / self.N) / self.fs     # rad per output sample

    def reset(self) -> None:
        """Forget the past (the next samples do not follow the last ones)."""
        self._buf = np.zeros(self.N - self.hop, np.complex64)
        self._b, self._phase = 0, 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        buf = np.concatenate([self._buf, x.astype(np.complex64, copy=False)])
        out, p = [], 0
        while len(buf) - p >= self.N:
            Y = sfft.fft(buf[p:p + self.N])[self._idx]
            Y *= self._H
            y = sfft.ifft(Y)[self.M // 4:]
            out.append(y * np.complex64(np.exp(-0.5j * np.pi * (3 * self._k0 * self._b % 4))))
            self._b += 1
            p += self.hop
        self._buf = buf[p:].copy()
        if not out:
            return np.empty(0, np.complex64)
        y = np.concatenate(out)
        y = y * np.exp(-1j * (self._phase + self._fine * np.arange(len(y)))).astype(np.complex64)
        self._phase = (self._phase + self._fine * len(y)) % (2 * np.pi)
        return y


class CoarseStage:
    """Shift the signal to 0 Hz and reduce the rate by D with a short filter (8 D long), as one matrix
    product on the raw samples. Only the signal's own band has to stay clean; the fine stage does the rest."""
    SEG = 8

    def __init__(self, fs_hz: float, D: int, width_hz: float, offset_hz: float):
        self.fs_in, self.D, self.fs = float(fs_hz), D, fs_hz / D
        self._h = signal.firwin(self.SEG * D, self.fs / 2, window=("kaiser", 7.0), fs=fs_hz)
        self.set_offset(offset_hz)
        self.reset()

    def set_offset(self, offset_hz: float) -> None:
        self.w = 2 * np.pi * offset_hz / self.fs_in
        D, S = self.D, self.SEG
        # y[k] = sum over the last S frames of D samples; each frame gets its own piece of the filter
        c = (self._h[::-1] * np.exp(-1j * self.w * np.arange(S * D))).reshape(S, D)
        C = np.empty((2 * D, 2 * S), np.float32)            # (I, Q) in, (re, im) of every piece out
        C[0::2, 0::2], C[0::2, 1::2] = c.real.T, c.imag.T
        C[1::2, 0::2], C[1::2, 1::2] = -c.imag.T, c.real.T
        self._C = C

    def reset(self) -> None:
        self._left = np.empty(0, np.float32)
        self._past = np.zeros((self.SEG - 1, 2 * self.SEG), np.float32)
        self._phase = 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        """x: complex samples, or raw interleaved int8 as the HackRF delivers them."""
        v = x.astype(np.float32) / np.float32(128) if x.dtype == np.int8 else \
            np.ascontiguousarray(x, np.complex64).view(np.float32)
        if len(self._left):
            v = np.concatenate([self._left, v])
        K = len(v) // (2 * self.D)
        self._left = v[2 * self.D * K:].copy()
        if not K:
            return np.empty(0, np.complex64)
        P = np.concatenate([self._past, v[:2 * self.D * K].reshape(K, 2 * self.D) @ self._C])
        self._past = P[K:].copy()
        P = P.view(np.complex64)
        y = np.zeros(K, np.complex64)
        for j in range(self.SEG):
            y += P[j:j + K, j]
        rot = self.w * self.D
        y = y * np.exp(-1j * (self._phase + rot * np.arange(K))).astype(np.complex64)
        self._phase = (self._phase + rot * K) % (2 * np.pi)
        return y


class ChannelStream:
    """The two stages together: process(wide samples) -> the signal at 0 Hz, at self.fs samples per second."""

    def __init__(self, fs_hz: float, offset_hz: float, width_hz: float, fs_out_hz: float):
        D = int(fs_hz // max(480e3, 2.4 * width_hz))
        self.coarse = CoarseStage(fs_hz, D, width_hz, offset_hz) if D >= 2 else None
        self.fine = FineChannel(fs_hz / D if self.coarse else fs_hz, 0.0 if self.coarse else offset_hz, width_hz, fs_out_hz)
        self.fs, self.width = self.fine.fs, self.fine.width

    def set_offset(self, offset_hz: float) -> None:
        (self.coarse or self.fine).set_offset(offset_hz)

    def reset(self) -> None:
        self.fine.reset()
        if self.coarse:
            self.coarse.reset()

    def process(self, x: np.ndarray) -> np.ndarray:
        if self.coarse:
            return self.fine.process(self.coarse.process(x))
        if x.dtype == np.int8:
            x = (x.astype(np.float32) / np.float32(128)).view(np.complex64)
        return self.fine.process(x)


class Resampler:
    """Low-pass and change the sample rate by any ratio, block after block (a table of 256 shifted filters)."""
    PHASES = 256

    def __init__(self, fs_in: float, fs_out: float, cutoff_hz: float, taps: int):
        self.step, self.L = fs_in / fs_out, taps
        h = signal.firwin(taps * self.PHASES, cutoff_hz, window=("kaiser", 6.0), fs=fs_in * self.PHASES)
        self._bank = (h.reshape(taps, self.PHASES).T[:, ::-1] * self.PHASES).astype(np.float32)
        self.reset()

    def reset(self) -> None:
        self._buf, self._t = np.zeros(self.L, np.float32), 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        buf = np.concatenate([self._buf, x.astype(np.float32, copy=False)])
        n = int(np.ceil((len(buf) - self.L - self._t) / self.step))
        if n <= 0:
            self._buf = buf
            return np.empty(0, np.float32)
        t = self._t + self.step * np.arange(n)
        i = t.astype(int)
        ph = ((t - i) * self.PHASES).astype(int)
        win = np.lib.stride_tricks.sliding_window_view(buf, self.L)
        y = np.einsum("ij,ij->i", win[i], self._bank[ph])
        end = self._t + self.step * n
        k = min(int(end), len(buf))
        self._buf, self._t = buf[k:], end - k
        return y
