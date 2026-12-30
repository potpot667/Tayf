"""Detection is separate from the display and covers complete recordings (tayf.dsp.engine), and
acquisition quality (clipping, lost samples) travels with the samples (tayf.core.quality)."""
import json
import time

import numpy as np
import pytest

import tayf  # noqa: F401
from tayf.core.models import IQBlock, ReceiverSettings, utc_now
from tayf.core.quality import measure_quality, touched
from tayf.core.sigmf_io import SigMFRecording, SigMFWriter, write_recording
from tayf.dsp.engine import NFFT, DetectionEngine, block_len, detect_recording, tiles
from tayf.session.manager import MAX_SAMPLES_PER_FRAME, SessionManager
from tayf.sources.live import LiveSource
from tayf.sources.radio import Gains
from tayf.store.db import Store

FS, FC = 10e6, 100e6


def _noise(n, seed=0, a=0.02):
    r = np.random.default_rng(seed)
    return ((r.normal(size=n) + 1j * r.normal(size=n)) * a).astype(np.complex64)


@pytest.fixture(scope="module")
def hidden_burst(tmp_path_factory):
    """10 MS/s, 1.5 s: a 12 ms burst at +2 MHz in the part of a 50 ms display frame that is never drawn
    (only its first 262144 samples = 26 ms are), i.e. invisible to the baseline's detection."""
    n = int(1.5 * FS)
    x = _noise(n)
    a = int(0.5 * FS) + 320_000
    k = np.arange(120_000)
    x[a:a + len(k)] += 0.05 * np.exp(2j * np.pi * 2e6 / FS * k).astype(np.complex64)
    p = tmp_path_factory.mktemp("r") / "hidden"
    write_recording(p, x, ReceiverSettings(FC, FS, hardware="test"))
    return p


def test_tiles_cover_every_sample():
    for start, end, n in ((0, 100_001, 8192), (7, 20_000, 4096), (0, 5000, 8192), (3, 8195, 8192)):
        t = tiles(start, end, n)
        assert t[0][0] == start and t[-1][1] == end
        for (a0, b0), (a1, _) in zip(t[:-1], t[1:]):
            assert a1 > a0 and b0 - a1 >= NFFT // 2                     # no seam: segments overlap across blocks
    assert block_len(2e6) % (NFFT // 2) == 0 and block_len(20e6) == 262_144
    w = np.hanning(NFFT + 1)[:-1]
    assert np.allclose(w[:NFFT // 2] + w[NFFT // 2:], 1)                # the constant-weight claim in the module doc


def test_fast_welch_equals_scipy():
    from tayf.dsp.dc import remove_dc
    from tayf.dsp.spectrum import rbw_hz, welch_power
    x = _noise(262_144) + 0.3 * np.exp(2j * np.pi * 0.123 * np.arange(262_144)).astype(np.complex64)
    b = IQBlock(x, FS, FC, utc_now(), 77)
    new, (f, p, avg) = DetectionEngine().frame(b), welch_power(remove_dc(x), FS, NFFT)      # SciPy: the baseline's
    keep = np.abs(new.freqs_hz - FC) > 3 * FS / NFFT                       # the DC bins are excluded from detection
    assert np.abs(new.power_dbfs - p)[keep].max() < 1e-3
    assert np.array_equal(new.freqs_hz, f + FC) and new.n_averages == avg and new.rbw_hz == rbw_hz(FS, NFFT)


def test_offline_detection_finds_a_burst_the_display_never_draws(hidden_burst):
    r = detect_recording(SigMFRecording.open(hidden_burst))
    assert r["state"] == "done" and r["coverage"]["examined"] == r["coverage"]["received"] == 15_000_000
    t = [t for t in r["tracks"] if abs(t["f_center_hz"] - (FC + 2e6)) < 10e3]
    assert len(t) == 1 and len(r["tracks"]) == 1
    a, b = t[0]["present_s"][0]
    assert a <= 0.532 and b >= 0.544 and b - a < 0.09                    # placed in time, not stretched by the hold


def test_playback_detects_on_all_samples_and_ignores_display_settings(hidden_burst, tmp_path):
    found = []
    for nfft in (512, 2048, 8192):
        st = Store(tmp_path / f"{nfft}.db")
        m = SessionManager(st, tmp_path / str(nfft))
        st.scan_folder(hidden_burst.parent)
        m.open_recording(st.recordings()[0]["id"])
        m.control({"playing": True, "nfft": nfft, "dc_remove": nfft != 512})
        while m.next_frame() is not None:
            pass
        assert m.engine.coverage.examined == m.engine.coverage.received == 15_000_000
        found.append([(round(t["f_center_hz"]), t["hits"], t["max_snr_db"]) for t in m.tracker.table()])
        m.close(); st.close()
    assert int(FS / 20) > MAX_SAMPLES_PER_FRAME and len(found[0]) == 1
    assert found[0] == found[1] == found[2]


def test_no_fft_spans_a_retune_and_short_pieces_are_counted(tmp_path):
    w = SigMFWriter(tmp_path / "retuned", ReceiverSettings(FC, 2e6))
    raw = np.random.default_rng(1).integers(-8, 8, 2 * 400_000).astype(np.int8)
    w.write_raw(raw)
    w.new_capture(200_000, ReceiverSettings(FC + 5e6, 2e6))
    w.new_capture(399_000, ReceiverSettings(FC, 2e6))
    rec = SigMFRecording.open(w.close())
    assert rec.segments() == [(0, 200_000), (200_000, 399_000), (399_000, 400_000)]
    c = detect_recording(rec)["coverage"]
    assert c["examined"] == 399_000 and c["too_short"] == 1000 and c["received"] == 400_000


def test_clipped_blocks_are_reported_not_dropped_silently(tmp_path):
    x = _noise(1_000_000)
    x[300_000:310_000] = 1.5
    write_recording(tmp_path / "clip", x, ReceiverSettings(FC, 2e6))
    r = detect_recording(SigMFRecording.open(tmp_path / "clip"))
    assert r["coverage"]["examined_pct"] == 100 and 5 < 100 - r["coverage"]["usable_pct"] < 25
    assert len(r["clipped_s"]) == 1 and r["clipped_s"][0][0] <= 0.15 <= r["clipped_s"][0][1]


# ------------------------------------------------------------------ acquisition quality
def test_quality_three_states_and_positions():
    x = _noise(200_000)
    q = measure_quality(IQBlock(x, 1e6, FC, utc_now(), raw_adc=True, gaps_known=True))
    assert q["state"] == "good" and q["clipping"]["samples"] == 0 and q["continuity"] == "continuous"
    q = measure_quality(IQBlock(x, 1e6, FC, utc_now(), raw_adc=True))
    assert q["state"] == "unknown" and q["continuity"] == "unknown"                    # an old recording
    x = x.copy(); x[50_000:50_400] = 1.0
    q = measure_quality(IQBlock(x, 1e6, FC, utc_now(), raw_adc=True, gaps_known=True,
                                gaps=[{"sample": 120_000, "kind": "overflow", "lost": None}]))
    assert q["state"] == "degraded" and q["clipping"]["samples"] == 400 and q["clipping"]["pct"] == 0.2
    assert q["clipping"]["intervals_ms"] == [[50.0, 51.0]] and q["discontinuities"][0]["t_ms"] == 120.0
    assert touched(48, 52, q) == {"clipped": True, "gap": False} and touched(119, 121, q)["gap"]
    q = measure_quality(IQBlock(x, 1e6, FC, utc_now()))                                # filtered channel
    assert q["clipping"]["measured"] is False and q["clipping"]["pct"] is None and q["state"] == "unknown"


class _LossyRadio:
    """Delivers numbered chunks as fast as asked and reports an overflow after the 40th."""
    name = "lossy test radio"

    def __init__(self): self.k = 0
    def set_sample_rate(self, hz): pass
    def set_frequency(self, hz): pass
    def set_gains(self, g): pass
    def start(self): pass
    def stop(self): pass
    def close(self): pass

    def read(self, out):
        self.k += 1
        time.sleep(0.005)
        if self.k == 40:
            return -1
        out[:20_000] = 5
        return 10_000


def test_lost_samples_are_marked_live_and_in_the_recording(tmp_path):
    src = LiveSource(_LossyRadio(), 100e6, 2e6, Gains(False, 16, 20))
    src.start_recording(tmp_path / "lossy")
    src.start()
    block = src.capture(0.3)
    while src.overflows == 0:
        time.sleep(0.01)
    time.sleep(0.05)
    path = src.stop_recording()
    src.close()
    assert block.gaps_known and block.raw_adc
    d = json.loads(path.read_text())["global"]["tayf:discontinuities"]
    assert [(m["sample"], m["kind"], m["lost"]) for m in d] == [(390_000, "overflow", None)]      # 39 chunks before it
    assert d[0]["estimated"] and d[0]["lost_s"] >= 0                                   # how much: only an estimate
    rec = SigMFRecording.open(path)
    b = rec.read(385_000, 10_000)
    assert b.gaps == [{**d[0], "sample": 5000}] and b.gaps_known
    assert rec.read(0, 100_000).gaps == [] and rec.segments()[1][0] == 390_000


def test_live_detection_runs_while_the_display_is_paused(tmp_path):
    m = SessionManager(Store(tmp_path / "t.db"), tmp_path)
    try:
        m.open_live("sim", center_hz=98.5e6, sample_rate_hz=2e6)
        m.control({"playing": False})                                                  # nobody asks for frames
        t_end = time.time() + 15
        while time.time() < t_end and not any(abs(t["f_center_hz"] - 98.5e6) < 60e3 for t in m.tracker.table()):
            time.sleep(0.05)
        assert any(abs(t["f_center_hz"] - 98.5e6) < 60e3 for t in m.tracker.table())
        c = m.detections()["coverage"]
        assert c["received"] > 0 and c["examined"] <= c["received"]
    finally:
        m.close()


def test_offline_search_through_the_session(hidden_burst, tmp_path):
    st = Store(tmp_path / "t.db")
    m = SessionManager(st, tmp_path)
    st.scan_folder(hidden_burst.parent)
    m.open_recording(st.recordings()[0]["id"])
    assert m.offline_status() == {"state": "idle"}
    m.start_offline_detection()
    t_end = time.time() + 30
    while m.offline_status()["state"] == "running" and time.time() < t_end:
        time.sleep(0.05)
    s = m.offline_status(tracks=True)
    assert s["state"] == "done" and s["coverage"]["examined_pct"] == 100 and s["signals"] == 1
    assert m.status()["position_s"] == 0                                                # playback untouched
    m.close(); st.close()
