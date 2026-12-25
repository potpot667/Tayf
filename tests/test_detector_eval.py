"""The validation code itself (tayf.dsp.detector_eval): its truth and scoring must be right before its results mean anything."""
import numpy as np
import pytest

from tayf.dsp import detector_eval as ev
from tayf.dsp.detect import DetectorConfig
from tayf.dsp.engine import detect_recording

FS = 2e6


def track(f, bw):
    return {"f_center_hz": f, "f_lo_hz": f - bw / 2, "f_hi_hz": f + bw / 2}


def test_match_names_every_kind_of_error():
    truth = [{"f": f, "bw": 1e5, "on": [[0, 1]]} for f in (0.0, 1e6, 2e6, 2.1e6)]
    tracks = [track(0, 9e4), track(4.5e4, 1e4), track(2.05e6, 2e5), track(5e6, 1e4)]
    m = ev.match(truth, tracks, 1e3)
    assert m["missed"] == [1] and len(m["merged"]) == 1 and m["fragment"] == [1] and m["false"] == [3]
    s = ev.score([m])
    assert (s["found"], s["truth"], s["tracks"]) == (2, 4, 4) and s["recall"] == s["precision"] == 0.5


def test_generated_level_width_and_ids():
    x, truth = ev.make(FS, 0.3, [{"kind": "flat", "f": 3e5, "bw": 1e5, "snr": 20, "on": [[0.1, 0.2]]}, {"kind": "tone", "f": -3e5, "snr": 20}], 0)
    assert [t["id"] for t in truth] == [0, 1] and truth[0]["bw"] == pytest.approx(1e5, rel=0.03)
    f, on = ev.frames_of(x[int(.1 * FS):int(.2 * FS)], FS)[0], 10 ** (-40 / 10) * ev.rbw(FS) / FS
    band = 10 ** (f.power_dbfs[np.abs(f.freqs_hz - 100.3e6) < 4e4] / 10)
    assert 10 * np.log10(band.mean() / on - 1) == pytest.approx(20, abs=0.4)
    assert 10 * np.log10(10 ** (f.power_dbfs.max() / 10) / on) == pytest.approx(20.5, abs=1.6)     # tone: up to 1.4 dB scalloping


def test_trace_is_the_apps_search():
    x, _ = ev.make(FS, 0.5, ev.random_scene(3, FS), 3)
    rec, key = ev.ArrayRecording(x, FS), lambda r: [(t["f_center_hz"], t["bandwidth_hz"], t["hits"]) for t in r["tracks"]]
    assert key(detect_recording(rec)) == key(ev.trace(rec, DetectorConfig(), neighbours=True, floor_first=True)) != []
