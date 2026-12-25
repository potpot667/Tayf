"""One channel extractor for measuring, inference and dataset building (tayf.dsp.preprocess): the
v1 specs must equal the three separate implementations of commit 61820ac bit for bit, because the
frozen model was evaluated with them. The old code is kept here verbatim as the reference."""
import numpy as np
import pytest
from scipy import fft as sp_fft
from scipy import signal as sps

import tayf  # noqa: F401
from tayf.dsp import preprocess as pp
from tayf.dsp.inspect import channelize
from tayf.ml import signal_level as sl
from tayf.ml.classify import channel
from tayf.ml.real import flat_channel


def old_channelize(x, fs, offset_hz, width_hz):
    n = len(x)
    want = max(3 * width_hz, 20e3)
    dec = max(1, int(fs // want))
    m = n // dec
    X = sp_fft.fft(x, workers=-1)
    k0 = int(round(offset_hz / fs * n))
    idx = (k0 + np.arange(-(m // 2), m - m // 2)) % n
    taper = sps.windows.tukey(m, 0.2) if dec > 1 else 1.0
    Y = np.fft.ifftshift(X[idx] * taper)
    y = sp_fft.ifft(Y, workers=-1) * (m / n)
    return y.astype(np.complex64), fs / dec


def old_channel(x, fs, offset_hz, fs_out, notch_offsets=(), half_hz=sl.NOTCH_HALF_HZ, seed=0):
    n = sp_fft.prev_fast_len(len(x))
    m = sp_fft.next_fast_len(max(sl.SNIPPET_LEN, int(round(n * fs_out / fs))))
    m = min(m, n)
    X = sp_fft.fft(x[:n].astype(np.complex64), workers=-1)
    k0 = int(round(offset_hz / fs * n))
    Y = X[(k0 + np.arange(-(m // 2), m - m // 2)) % n]
    df = fs / n
    f = (np.arange(m) - m // 2) * df
    rng = np.random.default_rng(seed)
    for off in notch_offsets:
        d = np.abs(f - off)
        hit, ring = d <= half_hz, (d > half_hz) & (d <= 4 * half_hz)
        if hit.any() and ring.any():
            Y[hit] = np.sqrt(np.mean(np.abs(Y[ring]) ** 2)) * np.exp(2j * np.pi * rng.random(hit.sum()))
    y = sp_fft.ifft(sp_fft.ifftshift(Y), workers=-1) * (m / n)
    return y.astype(np.complex64), fs * m / n


def old_flat_channel(x, fs, offset_hz, fs_out):
    n = len(x)
    m = max(4096, min(n, int(round(n * fs_out / fs))))
    k0 = int(round(offset_hz / fs * n))
    X = np.fft.fft(x)
    idx = (k0 + np.arange(-(m // 2), m - m // 2)) % n
    y = np.fft.ifft(np.fft.ifftshift(X[idx])) * (m / n)
    return y.astype(np.complex64), fs * m / n


@pytest.fixture(scope="module")
def x():
    r = np.random.default_rng(3)
    n = 1_000_003                                             # an awkward length on purpose
    return ((r.normal(size=n) + 1j * r.normal(size=n)) * 0.1).astype(np.complex64)


@pytest.mark.parametrize("off,w", [(1.2e6, 200e3), (-3.9e6, 3e3), (0.0, 9e6)])
def test_specs_equal_the_old_code_bit_for_bit(x, off, w):
    fs = 10e6
    for new, old in ((channelize(x, fs, off, w), old_channelize(x, fs, off, w)),
                     (channel(x, fs, off, min(fs, 4 * w)), old_channel(x, fs, off, min(fs, 4 * w))),
                     (channel(x, fs, off, min(fs, 4 * w), [1e3, -2e4], seed=5), old_channel(x, fs, off, min(fs, 4 * w), [1e3, -2e4], seed=5)),
                     (flat_channel(x, fs, off, min(fs, 4 * w)), old_flat_channel(x, fs, off, min(fs, 4 * w)))):
        assert new[1] == old[1] and np.array_equal(new[0], old[0])


def test_a_tone_keeps_its_level_and_place_in_every_spec():
    fs, n = 10e6, 1_000_000
    x = (0.3 * np.exp(2j * np.pi * 1.234e6 * np.arange(n) / fs)).astype(np.complex64)
    for spec, kw in ((pp.INSPECTOR_V1, {"width_hz": 100e3}), (pp.CLASSIFIER_V1, {"fs_out": 400e3}), (pp.DATASET_V1, {"fs_out": 400e3})):
        y, fsc = pp.cut(x, fs, 1.2e6, spec, **kw)
        Y = np.abs(np.fft.fft(y * np.hanning(len(y))))
        f = np.fft.fftfreq(len(y), 1 / fsc)[Y.argmax()]
        assert abs(f - 34e3) < 2 * fsc / len(y)
        assert np.sqrt(np.mean(np.abs(y) ** 2)) == pytest.approx(0.3, rel=1e-3)
