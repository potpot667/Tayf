"""The detector fixes of 2026-12-25 (notebook 04, section 16): weaker neighbours, noise before peak-hold, medium-width OFDM."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from tayf.core.models import SpectrumFrame
from tayf.dsp import detector_eval as ev
from tayf.dsp.detect import Detection, DetectorConfig
from tayf.dsp.engine import DetectionEngine, detect_recording
from tayf.dsp.track import Tracker

T0, SPAN = datetime(2026, 1, 1, tzinfo=timezone.utc), (90e6, 110e6)


def det(fc, bw, snr, wide=False):
    return Detection(fc - bw / 2, fc + bw / 2, fc, bw, -60.0, snr, 10, wide=wide)


def follow(present, wide=False, bw=60e3, **k):
    """A strong station every step and, where present[i], a 20 dB weaker piece 200 kHz beside it."""
    tr = Tracker(**k)
    tr.update([det(98.5e6, 250e3, 35.0, wide)], 0.0, SPAN)
    ids = [tr.update([det(98.5e6, 250e3, 35.0, wide)] + [det(98.68e6, bw, 15.0, wide)] * bool(p), .05 * (i + 1), SPAN) for i, p in enumerate(present)]
    return tr.table(), ids


def test_steady_weaker_neighbour_gets_its_own_track():
    table, ids = follow([1] * 20)
    assert sorted(round(t["f_center_hz"] / 1e4) for t in table) == [9850, 9868]
    assert ids[0][1][1] == ids[0][0][1]                 # until it is proven it is shown as part of the station
    assert ids[-1][1][1] != ids[-1][0][1]
    assert len(follow([1] * 20, keep_neighbours=False)[0]) == 1      # the rule before the fix


def test_passing_fragment_and_sliver_are_no_neighbours():
    assert len(follow([0, 0] + [1] * 6 + [0] * 12)[0]) == 1          # one event, as long as the peak-hold shows it
    assert len(follow([1, 0] * 10)[0]) == 1                          # comes and goes
    assert len(follow([1] * 20, wide=True, bw=20e3)[0]) == 1         # scrap of a wide signal


def frames(level_db, n=24, bins=2048, k=120, fs=20e6, t0=0.0, seed=0):
    """Gamma(k) noise at 0 dB plus level_db(i) extra per bin in spectrum i."""
    rng, f = np.random.default_rng(seed), 100e6 + (np.arange(bins) - bins / 2) * fs / bins
    return [SpectrumFrame(f, 10 * np.log10(rng.gamma(k, 1 / k, bins)) + level_db(i), 1.5 * fs / bins, 100e6,
                          T0 + timedelta(seconds=t0 + .0131 * i), 0.0, k) for i in range(n)]


def test_floor_survives_networks_taking_turns():
    # each third of the span is busy in turn: every spectrum has empty bins, the 0.3 s peak-hold has none
    busy = lambda i: np.where(np.arange(2048) // 683 == i % 3, 20.0, 0.0)
    got = {}
    for fix in (True, False):
        eng = DetectionEngine(DetectorConfig(), floor_before_hold=fix)
        for i in range(0, 24, 4):
            eng.process_step(frames(busy)[i:i + 4])
        got[fix] = eng.floor_dbfs
    assert got[True] == pytest.approx(0.8, abs=0.6)      # noise, lifted by the peak-hold
    assert got[False] > 10


def test_gain_change_starts_the_hold_over():
    eng = DetectionEngine()
    eng.at_setting("LNA 16")
    eng.process_step(frames(lambda i: 0.0))
    eng.at_setting("LNA 32")
    assert eng.process_step(frames(lambda i: 16.0, t0=.4, seed=1)[:4]) == []


@pytest.mark.parametrize("signals,n", [
    ([dict(kind="ofdm", bw=.9e6, f=1.6e6, snr=15)], 1),
    ([dict(kind="fm", bw=2e5, f=1e6, snr=15), dict(kind="fm", bw=2e5, f=1.2e6, snr=15)], 2),
    ([dict(kind="ofdm", bw=5e5, f=1e6, snr=15), dict(kind="ofdm", bw=5e5, f=1.6e6, snr=15)], 2)])
def test_medium_ofdm_is_one_signal_and_neighbours_stay_two(signals, n):
    x, _ = ev.make(10e6, .5, signals, 4)
    assert len(detect_recording(ev.ArrayRecording(x, 10e6))["tracks"]) == n
