"""Channel extraction: the one place where a signal's channel is cut out of a capture.

Every channel in Tayf is the same linear operation, done in the frequency domain. For a capture
x[0..n-1] at rate fs and a signal at offset f0 from the capture's centre:

    X[k]  = FFT(x)                                      whole capture, one FFT
    k0    = round(f0 / fs * n)                          the bin that becomes 0 Hz (error <= fs / 2n)
    Y[j]  = X[k0 + j] * W[j],   j = -m/2 .. m/2 - 1     keep m bins: this IS the shift and the decimation
    y     = IFFT(Y) * m / n                             a tone keeps its amplitude; rate fs * m / n

Three uses of it exist, with different m, W and input length. They are written down here as named,
versioned specs instead of three separate copies of the code. The specs reproduce the code of
commit 61820ac bit for bit (tests/test_arch_preprocess.py): the frozen model was evaluated with
them, so a new spec gets a new id and an experiment before anything uses it.

  inspector-v1   measuring. >= 3x the requested width, whole-number decimation, edges tapered
                 (Tukey 0.2: the outer 10 % on each side) so the cut does not ring; the Inspector
                 then only analyses |f| < 0.4 of the rate. NOT usable for the features: the taper looks
                 like a lower noise floor.
  classifier-v1  the model at inspection time. 4x the occupied bandwidth, no taper (flat noise to the
                 edges, as in the synthetic examples), capture cut to a fast FFT length, receiver
                 lines replaced by noise.
  dataset-v1     cutting labelled recordings into examples (tayf.ml.real, signal_eval). As
                 classifier-v1 but whole capture, double precision, no line replacement.

The measured effect of the differences: docs/architecture_corrections.md, section 3.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import fft as sp_fft
from scipy import signal as sps


@dataclass(frozen=True)
class ChannelSpec:
    id: str
    purpose: str
    ratio: float                    # channel rate / signal width
    width_is: str                   # which width the ratio multiplies
    taper: float                    # Tukey fraction of the kept band (0 = flat to the edges)
    integer_decimation: bool        # rate = fs / whole number (else any rate)
    fast_length: bool               # cut the capture and the channel to FFT-friendly lengths
    double: bool                    # double-precision FFT
    replaces_lines: bool            # receiver-made lines replaced by noise
    min_width_hz: float = 0.0       # the channel is at least this wide
    min_samples: int = 0            # ... and at least this many samples long
    dc: str = "mean of the whole capture subtracted before the cut (dsp.dc.remove_dc)"

    def as_dict(self) -> dict:
        return asdict(self)


INSPECTOR_V1 = ChannelSpec("inspector-v1", "measuring", 3.0, "requested width", 0.2, True, False, False, False,
                           min_width_hz=20e3)
CLASSIFIER_V1 = ChannelSpec("classifier-v1", "model input at inspection", 4.0, "occupied bandwidth (<= requested width)",
                            0.0, False, True, False, True, min_samples=4096)
DATASET_V1 = ChannelSpec("dataset-v1", "examples from labelled recordings", 4.0, "labelled or measured width", 0.0,
                         False, False, True, False, min_samples=4096,
                         dc="not removed (channels containing the LO are refused)")
SPECS = {s.id: s for s in (INSPECTOR_V1, CLASSIFIER_V1, DATASET_V1)}


def cut(x: np.ndarray, fs: float, offset_hz: float, spec: ChannelSpec, width_hz: float | None = None,
        fs_out: float | None = None, notch_offsets=(), notch_half_hz: float = 0.0,
        seed: int = 0) -> tuple[np.ndarray, float]:
    """(channel, its sample rate) for the signal at offset_hz. Give the signal's width_hz (integer-
    decimation specs) or the wanted rate fs_out (the others). notch_offsets: receiver lines to replace,
    in Hz from the channel's centre."""
    n = len(x)
    if spec.integer_decimation:
        dec = max(1, int(fs // max(spec.ratio * width_hz, spec.min_width_hz)))
        m, rate = n // dec, fs / dec
        taper = sps.windows.tukey(m, spec.taper) if dec > 1 and spec.taper else 1.0   # dec 1: nothing is cut
    elif spec.fast_length:
        n = sp_fft.prev_fast_len(n)
        m = min(sp_fft.next_fast_len(max(spec.min_samples, int(round(n * fs_out / fs)))), n)
        rate, taper = fs * m / n, 1.0
    else:
        m = max(spec.min_samples, min(n, int(round(n * fs_out / fs))))
        rate, taper = fs * m / n, 1.0
    if spec.double:
        fwd, inv = np.fft.fft, np.fft.ifft
    else:
        fwd, inv = (lambda a: sp_fft.fft(a, workers=-1)), (lambda a: sp_fft.ifft(a, workers=-1))
    X = fwd(x[:n].astype(np.complex64) if spec.fast_length else x)
    k0 = int(round(offset_hz / fs * n))
    Y = X[(k0 + np.arange(-(m // 2), m - m // 2)) % n] * taper
    if spec.replaces_lines and len(notch_offsets):
        Y = replace_lines(Y, (np.arange(m) - m // 2) * (fs / n), notch_offsets, notch_half_hz, seed)
    y = inv(np.fft.ifftshift(Y)) * (m / n)
    return y.astype(np.complex64), rate


def replace_lines(Y: np.ndarray, f: np.ndarray, offsets_hz, half_hz: float, seed: int = 0) -> np.ndarray:
    """Bins within half_hz of each line get random phase at the rms level of the bins around them
    (half_hz .. 4 half_hz): the line's power goes, the noise density stays."""
    rng = np.random.default_rng(seed)
    for off in offsets_hz:
        d = np.abs(f - off)
        hit, ring = d <= half_hz, (d > half_hz) & (d <= 4 * half_hz)
        if hit.any() and ring.any():
            Y[hit] = np.sqrt(np.mean(np.abs(Y[ring]) ** 2)) * np.exp(2j * np.pi * rng.random(hit.sum()))
    return Y
