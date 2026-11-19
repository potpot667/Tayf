"""Signal-level classification: whole windows only, label-blind window filter, vote rules."""
import numpy as np

import tayf  # noqa: F401  (DLL path before SciPy)
from tayf.ml import signal_level as sl
from tayf.ml.spec import SNIPPET_LEN as W


def _noise(n, rng, p=1.0):
    return (rng.normal(size=n) + 1j * rng.normal(size=n)) * np.sqrt(p / 2)


def test_whole_windows_only_tail_dropped():
    y = np.arange(3 * W + 1000).astype(np.complex64)
    w, s = sl.cut_windows(y)
    assert w.shape == (3, W) and list(s) == [0, W, 2 * W]
    assert sl.cut_windows(y[:W - 1])[0].shape == (0, W)          # shorter than one window: none
    w, s = sl.cut_windows(np.zeros(200 * W, np.complex64), max_windows=10)
    assert len(w) == 10 and s[0] == 0 and s[-1] == 199 * W           # spread over the whole capture


def test_gaps_are_excluded_without_the_label():
    rng = np.random.default_rng(1)
    fs = 100e3
    n = 8 * W
    y = _noise(n, rng)
    t = np.arange(n) / fs
    on = np.zeros(n, bool)
    for k in (1, 2, 5, 6):                                              # 4 windows hold a burst
        on[k * W:(k + 1) * W] = True
    y = y + on * 10 ** (20 / 20) * np.exp(2j * np.pi * 3e3 * t)        # tone 20 dB over the noise per sample
    w, _ = sl.cut_windows(y.astype(np.complex64))
    valid = sl.valid_windows(sl.window_features(w, fs))
    assert list(np.flatnonzero(valid)) == [1, 2, 5, 6]


def test_vote_rules():
    cls = np.array(["A", "B", "Noise"])
    P = np.array([[0.9, 0.1, 0.0]] * 8 + [[0.2, 0.8, 0.0]] * 2)
    r = sl.aggregate(P, cls, np.ones(10, bool))
    assert r.decision == "A" and abs(r.agreement - 0.8) < 1e-9 and r.votes == {"A": 0.8, "B": 0.2}
    assert sl.aggregate(P, cls, np.zeros(10, bool)).decision == "Noise"                 # no signal anywhere
    assert sl.aggregate(P[:2], cls, np.ones(2, bool)).decision == "Unknown"              # too few windows
    split = np.array([[0.65, 0.35, 0]] * 5 + [[0.3, 0.7, 0]] * 5)                        # mean 0.475 vs 0.525
    assert sl.aggregate(split, cls, np.ones(10, bool)).decision == "Unknown"
    disagree = np.array([[0.95, 0.05, 0]] * 5 + [[0.45, 0.55, 0]] * 5)                   # mean A 0.70, votes 50/50
    r = sl.aggregate(disagree, cls, np.ones(10, bool))
    assert r.decision == "Unknown" and r.model_top == "A" and "disagree" in r.basis


def test_pure_noise_capture_is_noise():
    rng = np.random.default_rng(2)
    w, _ = sl.cut_windows(_noise(20 * W, rng).astype(np.complex64))
    assert not sl.valid_windows(sl.window_features(w, 100e3)).any()


def _bursty(rng, n, bursts, fs=4e6, snr_db=20.0, f_off=0.0):
    """Noise + constant-envelope bursts [(start, length)] in the band (|f| << 0.3 fs)."""
    y = _noise(n, rng)
    t = np.arange(n) / fs
    for s, L in bursts:
        y[s:s + L] += 10 ** (snr_db / 20) * np.exp(2j * np.pi * (f_off * t[s:s + L] + 0.1 * np.cumsum(rng.normal(size=L)) / 50))
    return y.astype(np.complex64)


def test_burst_windows_sit_on_bursts_whole_and_disjoint():
    rng = np.random.default_rng(3)
    n = 400_000
    bursts = [(20_000 + 37_000 * k, 1100) for k in range(10)]           # ~275 us packets in long gaps
    y = _bursty(rng, n, bursts)
    w, s, info = sl.burst_windows(y, 4e6)
    assert info["mode"] == "burst" and info["bursts"] == 10
    assert w.shape == (10, W)                                            # one complete window per burst
    assert np.all(np.diff(s) >= W) and s.min() >= 0 and s.max() + W <= n  # no overlap, no padding
    for (b0, L), st in zip(bursts, s):
        assert st <= b0 and b0 + L <= st + W                              # the whole burst is inside its window
    assert sl.valid_windows(sl.window_features(w, 4e6)).all()            # grid windows would mostly be noise


def test_long_burst_gets_back_to_back_windows_and_continuous_keeps_grid():
    rng = np.random.default_rng(4)
    y = _bursty(rng, 200_000, [(50_000, 5 * W)])
    w, s, info = sl.burst_windows(y, 4e6)
    assert info["mode"] == "burst" and len(w) >= 4 and np.all(np.diff(s) == W)
    y = _bursty(rng, 200_000, [(0, 200_000)])
    w, s, info = sl.burst_windows(y, 4e6)
    assert info["mode"].startswith("grid") and len(w) == 200_000 // W


def test_dominant_emitter_only():
    rng = np.random.default_rng(5)
    strong = [(20_000 + 40_000 * k, 1100) for k in range(6)]
    weak = [(40_000 + 40_000 * k, 1100) for k in range(6)]               # another device, 8 dB weaker
    y = _bursty(rng, 300_000, strong + [(b, L) for b, L in weak])
    for b, L in weak:                                                      # scale the weak device's bursts down
        y[b:b + L] = _noise(L, rng) + y[b:b + L] * 10 ** (-8 / 20)
    w, s, info = sl.burst_windows(y.astype(np.complex64), 4e6)
    assert info["bursts"] == 12 and info["dominant_bursts"] == 6
    assert all(any(st <= b0 < st + W for st in s) for b0, _ in strong)


def test_out_of_spec_is_refused():
    r, _ = sl.classify_channel(None, np.zeros(10 * W, np.complex64), 20e6, oversampling=1.2)
    assert r.decision == "Unknown" and "out of spec" in r.basis
