"""Faults of live captures and recordings found on 27 Dec 2026: a stalled PC, settings that change during a capture,
retune marks, time after lost samples, observations made while recording, saved captures opened again.

The radio here is scripted: it hands over exactly the chunks a test gives it, so nothing depends on how busy the PC is."""
import json
import queue
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

import tayf.sources.live as live
from tayf.core.models import ReceiverSettings, utc_now
from tayf.core.quality import measure_quality
from tayf.core.sigmf_io import SigMFRecording, SigMFWriter, from_complex, write_recording
from tayf.session.manager import SessionManager
from tayf.sources.clock import StreamClock
from tayf.sources.live import SETTLE_S, LiveSource
from tayf.sources.radio import Gains
from tayf.store import source
from tayf.store.db import Store
from tayf.store.layout import Layout

FS = 2e6
RING, SETTLE = int(0.5 * FS), int(SETTLE_S * FS)
T0 = datetime(2026, 11, 14, 8, 0, 0, tzinfo=timezone.utc)


class ScriptRadio:
    name = "HackRF One (scripted)"

    def __init__(self): self.q = queue.Queue(); self.sent = []; self.rng = np.random.default_rng(0)
    def set_sample_rate(self, hz): pass
    def set_frequency(self, hz): pass
    def set_gains(self, g): pass
    def start(self): pass
    def stop(self): pass
    def close(self): pass

    def read(self, out):
        try:
            c = self.q.get(timeout=0.02)
        except queue.Empty:
            return 0
        if c is None:
            return -1
        out[:len(c)] = c
        return len(c) // 2

    def give(self, src, n):
        """n samples, and wait until they are in the ring buffer."""
        end = src._total + n
        while n:
            k = min(n, 100_000)
            c = self.rng.integers(-60, 60, 2 * k).astype(np.int8)
            self.sent.append(c); self.q.put(c); n -= k
        while src._total < end:
            time.sleep(0.001)

    def lose(self, src):
        n = src.overflows
        self.q.put(None)
        while src.overflows == n:
            time.sleep(0.001)

    def stream(self, a, b): return np.concatenate(self.sent)[2 * a:2 * b]


@pytest.fixture
def rig():
    r = ScriptRadio()
    s = LiveSource(r, 100e6, FS, Gains(False, 32, 24), "whip-5dbi")
    s.start()
    yield s, r
    s.close()


def scripted_sleep(monkeypatch, steps):
    """capture() waits with time.sleep: run the next step of the script there instead."""
    todo = iter(steps)

    class Clock:
        def __getattr__(self, k): return getattr(time, k)
        def sleep(self, s): next(todo)()
    monkeypatch.setattr(live, "time", Clock())


# ------------------------------------------------------------------ 1: the PC stalls
def test_a_stall_near_the_end_of_a_capture_is_refused_not_served_wrong(rig, monkeypatch):
    s, r = rig
    # 900,000 samples are still needed (less than the ring holds) when 1.2 million arrive at once
    scripted_sleep(monkeypatch, [lambda: None, lambda: r.give(s, 100_000), lambda: r.give(s, 1_200_000)])
    with pytest.raises(RuntimeError, match="fell behind"):
        s.capture(0.5)


def test_a_late_but_complete_capture_is_exact(rig, monkeypatch):
    s, r = rig
    scripted_sleep(monkeypatch, [lambda: None, lambda: r.give(s, 100_000), lambda: r.give(s, RING)])
    b = s.capture(0.5)
    assert np.array_equal(from_complex(b.samples, "ci8"), r.stream(b.start_index, b.start_index + len(b))) and b.gaps == []


# ------------------------------------------------------------------ 2: settings change during a capture
def test_a_capture_carries_the_settings_its_samples_were_taken_with(rig, monkeypatch):
    s, r = rig
    scripted_sleep(monkeypatch, [lambda: None, lambda: r.give(s, 200_000), lambda: (s.set_gains(Gains(False, 24, 20)), s.tune(101e6)),
                                 lambda: r.give(s, 300_000), lambda: r.give(s, 400_000)])
    t = utc_now()
    b = s.capture(0.2)
    monkeypatch.undo()
    s.set_gains(Gains(False, 8, 8))                                     # later changes do not reach back
    assert b.start_index >= 200_000 + SETTLE
    assert (b.settings.lna_gain_db, b.settings.vga_gain_db, b.settings.center_freq_hz) == (24, 20, 101e6 + s.offset_hz)
    assert b.center_freq_hz == b.settings.center_freq_hz and b.settings.antenna_id == "whip-5dbi"
    assert np.array_equal(from_complex(b.samples, "ci8"), r.stream(b.start_index, b.start_index + len(b)))
    assert abs((b.start_time - t).total_seconds()) < 5


def test_an_inspection_stores_the_settings_of_its_samples(tmp_path):
    m = SessionManager(Store(tmp_path / "t.db"), tmp_path)
    m.classify_on = False
    try:
        m.open_live("sim", center_hz=98.0e6, sample_rate_hz=FS, lna_db=32, vga_db=24)
        src, real = m.active.source, m.active.source.capture

        def capture(seconds):                                            # the change comes while the capture waits
            src.set_gains(Gains(False, 24, 24)); src.tune(98.05e6)
            return real(seconds)
        src.capture = capture
        r = m.inspect(f_hz=98.5e6, bw_hz=200e3, seconds=0.3, save=True)
        assert r["signal_found"] and r["settings"]["lna_gain_db"] == 24 and r["settings"]["center_freq_hz"] == 98.25e6
        rec, _ = source.open_source(m.store, m.layout, r["observation_id"])
        assert rec.settings.lna_gain_db == 24 and rec.settings.center_freq_hz == 98.25e6
        cap = json.loads(Path(r["iq_path"]).read_text())["global"]
        assert cap["tayf:lna_gain_db"] == 24 and cap["tayf:radio_lo_hz"] == 98.25e6
    finally:
        m.close()


# ------------------------------------------------------------------ 3 and the empty segment: marks in a recording
def test_the_old_segment_ends_at_the_change_and_settling_is_marked(rig, tmp_path):
    s, r = rig
    r.give(s, 50_000)
    s.start_recording(tmp_path / "a")
    r.give(s, 300_000)
    s.tune(101e6)
    r.give(s, 300_000)
    s.set_gains(Gains(False, 24, 20))
    r.give(s, 300_000)
    rec = SigMFRecording.open(s.stop_recording())
    c = rec.meta["captures"]
    late = [c[2]["core:sample_start"] - 300_000 - SETTLE, c[4]["core:sample_start"] - 600_000 - SETTLE]       # a slow moment adds to it
    assert [x["core:sample_start"] for x in c] == [0, 300_000, 300_000 + SETTLE + late[0], 600_000, 600_000 + SETTLE + late[1]]
    assert min(late) >= 0 and [bool(x.get("tayf:settling")) for x in c] == [False, True, False, True, False]
    assert [x["core:frequency"] for x in c] == [100.2e6, 101.2e6, 101.2e6, 101.2e6, 101.2e6] and [x["tayf:lna_gain_db"] for x in c] == [32, 32, 32, 24, 24]
    assert len({x["tayf:segment_id"] for x in c}) == 5
    # nobody measures while it settles: the next settled segment is taken, at the end of the file the last one
    assert rec.settled_segment_at(300_010)["index"] == 2 and rec.settled_segment_at(299_999)["index"] == 0
    assert rec.raw_bytes(0, rec.n_samples) == r.stream(50_000, 950_000).tobytes()


def test_a_second_change_before_the_first_settled(rig, tmp_path):
    s, r = rig
    s.start_recording(tmp_path / "a")
    r.give(s, 100_000)
    s.tune(101e6); r.give(s, 40_000); s.tune(102e6); r.give(s, 400_000)
    c = SigMFRecording.open(s.stop_recording()).meta["captures"]
    assert [(x["core:sample_start"] >= 140_000, x["core:frequency"], bool(x.get("tayf:settling"))) for x in c] == \
        [(False, 100.2e6, False), (False, 102.2e6, True), (True, 102.2e6, False)]          # 101 MHz never settled
    assert c[1]["core:sample_start"] == 100_000 and len({x["tayf:segment_id"] for x in c}) == 3


def test_stopping_right_after_a_retune_leaves_no_segment_past_the_end(rig, tmp_path):
    s, r = rig
    s.start_recording(tmp_path / "a")
    r.give(s, 200_000); s.tune(101e6); r.give(s, 20_000)
    rec = SigMFRecording.open(s.stop_recording())
    c = rec.meta["captures"]
    assert rec.n_samples == 220_000 and [x["core:sample_start"] for x in c] == [0, 200_000] and c[1]["tayf:settling"]
    assert rec.settled_segment_at(219_999)["index"] == 0
    r.give(s, 2 * SETTLE + RING)                                         # settled again
    s.start_recording(tmp_path / "b")                                    # and with nothing after the change
    r.give(s, 200_000); s.tune(100e6)
    assert len(SigMFRecording.open(s.stop_recording()).meta["captures"]) == 1


def test_a_recording_started_while_settling_says_so(rig, tmp_path):
    s, r = rig
    r.give(s, 10_000); s.set_gains(Gains(False, 16, 16))
    s.start_recording(tmp_path / "a")
    r.give(s, 300_000)
    rec = SigMFRecording.open(s.stop_recording())
    c = rec.meta["captures"]
    assert c[0]["tayf:settling"] and c[1]["core:sample_start"] >= SETTLE and rec.settings.lna_gain_db == 16 and len(c) == 2


def test_an_inspection_never_uses_settling_samples(tmp_path):
    lay = Layout(tmp_path)
    w = SigMFWriter(tmp_path / "unsorted" / "recordings" / "x", ReceiverSettings(100e6, FS, False, 32, 24, hardware="HackRF One"), "ci8", T0)
    t = np.arange(1_000_000) / FS
    x = (.2 * np.exp(2j * np.pi * 150e3 * t) + .01 * np.random.default_rng(0).standard_normal((2, len(t))).T @ [1, 1j]).astype(np.complex64)
    w.write_raw(from_complex(x, "ci8"))
    w.new_capture(620_000, ReceiverSettings(101e6, FS, False, 24, 24), changed_at=500_000)
    p = w.close()
    m = SessionManager(Store(tmp_path / "t.db"), tmp_path)
    m.classify_on = False
    try:
        assert m.layout.root == lay.root
        m.open_recording(m.store.add_recording(SigMFRecording.open(p)))
        for at, f, want in ((0.2, 100.15e6, (300_000, 500_000)), (0.27, 101.15e6, (620_000, 820_000)), (0.249, 100.15e6, (300_000, 500_000))):
            m.control({"seek_s": at, "playing": False})
            r = m.inspect(f_hz=f, bw_hz=20e3, seconds=0.1)
            assert r["signal_found"] and (r["source"]["sample_start"], r["source"]["sample_end"]) == want
            assert r["settings"]["center_freq_hz"] == f - 150e3
    finally:
        m.close()


# ------------------------------------------------------------------ 4: time after lost samples, start times
def test_the_clock_finds_the_time_and_the_length_of_a_loss():
    c, rng, n = StreamClock(FS), np.random.default_rng(3), 20_000
    t0, total = time.perf_counter() - 20, 0
    late = lambda: 0.002 + rng.exponential(0.01)                        # delivery: 2 ms at best, often far more
    for k in range(600):
        total += n; c.add(total, n, t0 + total / FS + late())
    gap = total
    c.add_break(gap); c.add_break(gap)                                   # reported twice: one loss
    for k in range(600):
        total += n; c.add(total, n, t0 + 0.2 + total / FS + late())
    assert c.lost_s(gap) == pytest.approx(0.2, abs=0.003) and c.lost_s(gap + 1) is None
    start = utc_now() - timedelta(seconds=time.perf_counter() - t0)
    for pos, missing in ((2_000_000, 0), (gap - 1, 0), (gap, 0.2), (total - 5, 0.2)):
        assert (c.time_of(pos) - start).total_seconds() == pytest.approx(pos / FS + missing, abs=0.006)
    assert StreamClock(FS).time_of(0) is None and StreamClock(FS).late() == 0


def test_times_in_a_file_include_what_was_lost(tmp_path):
    w = SigMFWriter(tmp_path / "a", ReceiverSettings(100e6, FS), "ci8", T0)
    w.extra_global["tayf:discontinuities"] += [{"sample": 400_000, "kind": "overflow", "lost": None, "lost_s": 0.2, "estimated": True},
                                               {"sample": 600_000, "kind": "disk too slow", "lost": 100_000, "lost_s": 0.05},
                                               {"sample": 700_000, "kind": "overflow", "lost": None}]          # length not known
    w.write_raw(np.zeros(2_000_000, np.int8))
    w.new_capture(800_000, ReceiverSettings(101e6, FS))
    rec = SigMFRecording.open(w.close())
    at = lambda k: (rec.read(k, 10).start_time - T0).total_seconds()
    assert [at(0), at(399_999), at(400_000), at(650_000), at(800_000)] == pytest.approx([0, .1999995, .4, .575, .65], abs=2e-6)
    assert rec.meta["captures"][1]["core:datetime"].endswith("08:00:00.650000Z")
    b = rec.read(300_000, 200_000)
    assert (b.time_at(150_000) - T0).total_seconds() == pytest.approx(.425, abs=2e-6)
    q = measure_quality(b)
    assert q["state"] == "degraded" and q["discontinuities"][0]["lost_s"] == 0.2 and q["discontinuities"][0]["lost"] is None


def test_an_overflow_in_a_recording_gets_an_estimate(rig, tmp_path):
    s, r = rig
    s.start_recording(tmp_path / "a")
    for k in range(10):
        r.give(s, 20_000); time.sleep(0.01)
    time.sleep(0.4); r.lose(s)
    for k in range(10):
        r.give(s, 20_000); time.sleep(0.01)
    rec = SigMFRecording.open(s.stop_recording())
    d = rec.meta["global"]["tayf:discontinuities"]
    assert len(d) == 1 and d[0]["sample"] == 200_000 and d[0]["lost"] is None and d[0]["estimated"] and 0.3 < d[0]["lost_s"] < 2
    assert (rec.read(200_000, 10).start_time - rec.read(199_999, 1).start_time).total_seconds() == pytest.approx(d[0]["lost_s"], abs=1e-4)


def test_older_files_read_as_before(tmp_path):
    p = write_recording(tmp_path / "old", np.zeros(1000, np.complex64), ReceiverSettings(100e6, 1e3), start_time=T0)
    m = json.loads(p.read_text())
    m["captures"].append({"core:sample_start": 500, "core:frequency": 101e6, "core:datetime": "2026-11-14T08:00:00.500000Z"})
    m["global"]["tayf:discontinuities"] = [{"sample": 200, "kind": "overflow", "lost": None}]
    p.write_text(json.dumps(m))
    rec = SigMFRecording.open(p)
    assert (rec.read(600, 10).start_time - T0).total_seconds() == 0.6 and rec.read(600, 10).center_freq_hz == 101e6
    assert rec.settled_segment_at(600) == rec.segment_at(600) and not rec.filtered and rec.segments() == [(0, 200), (200, 500), (500, 1000)]


# ------------------------------------------------------------------ 5: observations made while recording
def test_a_capture_knows_its_place_in_a_running_recording(rig, tmp_path, monkeypatch):
    s, r = rig
    r.give(s, 30_000)
    assert s.facts(0, 30_000)["in_recording"] is None
    s.start_recording(tmp_path / "a")
    r.give(s, 100_000)
    scripted_sleep(monkeypatch, [lambda: None, lambda: r.give(s, 300_000)])
    b = s.capture(0.1)
    monkeypatch.undo()
    s._rec_queued += 10 * FS; r.give(s, 100_000); s._rec_queued -= 10 * FS      # the disk is too slow for one chunk
    r.give(s, 200_000)
    where = lambda a, b: s.facts(a, b)["in_recording"]
    assert where(20_000, 60_000) is None and where(400_000, 440_000) is None and where(420_000, 560_000) is None     # partly missing
    after = where(530_000, 630_000)
    rec = SigMFRecording.open(s.stop_recording())
    raw = lambda q: np.frombuffer(rec.raw_bytes(q["sample_start"], q["sample_end"]), np.int8)
    assert b.in_recording["recording_id"] == rec.recording_id and b.in_recording["segment_id"] == rec.meta["captures"][0]["tayf:segment_id"]
    assert np.array_equal(raw(b.in_recording), from_complex(b.samples, "ci8")) and np.array_equal(raw(after), r.stream(530_000, 630_000))
    d = rec.meta["global"]["tayf:discontinuities"]
    assert d == [{"sample": 400_000, "kind": "disk too slow", "lost": 100_000, "lost_s": 0.05}]


def test_a_live_observation_opens_the_full_recording(tmp_path):
    m = SessionManager(Store(tmp_path / "t.db"), tmp_path)
    m.classify_on = False
    try:
        m.open_live("sim", center_hz=98.0e6, sample_rate_hz=FS, lna_db=32, vga_db=24)
        alone = m.inspect(f_hz=98.5e6, bw_hz=200e3, seconds=0.2, save=True)["observation_id"]
        m.start_recording()
        time.sleep(0.3)
        r = m.inspect(f_hz=98.5e6, bw_hz=200e3, seconds=0.2, save=True)
        oid = r["observation_id"]
        time.sleep(0.2)
        saved = m.stop_recording()
        rec, a, b = source.open_recording(m.store, m.layout, oid)
        clip = source.read(m.store, m.layout, oid)
        assert rec.recording_id == r["source"]["in_recording"]["recording_id"] and rec.n_samples > b - a == 400_000
        assert rec.raw_bytes(a, b) == from_complex(clip.samples, "ci8").tobytes()
        assert abs((rec.read(a, 10).start_time - clip.start_time).total_seconds()) < 0.05
        assert m.store.observations_using(rec.recording_id) == [oid]
        st = source.status(m.store, m.layout, oid)
        assert st["available"] and st["full_recording"]["sample_start"] == a and st["kind"] == "live capture"
        s0 = source.status(m.store, m.layout, alone)
        assert s0["available"] and not s0["full_recording"]["available"] and "no recording running" in s0["full_recording"]["reason"]
        for ext in (".sigmf-data", ".sigmf-meta"):                       # renamed outside Tayf: found by its ID
            Path(saved["path"]).with_suffix(ext).rename(Path(saved["path"]).with_name("renamed" + ext))
        assert source.open_recording(m.store, m.layout, oid)[0].name == "renamed"
        for ext in (".sigmf-data", ".sigmf-meta"):                       # deleted: the observation keeps its own samples
            Path(saved["path"]).with_name("renamed" + ext).unlink()
        st = source.status(m.store, m.layout, oid)
        assert st["available"] and "gone" in st["full_recording"]["reason"]
    finally:
        m.close()


# ------------------------------------------------------------------ 6: a saved capture opened again
def test_a_filtered_capture_is_never_called_raw(tmp_path):
    t = np.arange(2_000_000) / FS
    rng = np.random.default_rng(1)
    x = .2 * np.exp(2j * np.pi * (150e3 * t + 4 * np.sin(2 * np.pi * 1e3 * t))) + .01 * (rng.standard_normal(len(t)) + 1j * rng.standard_normal(len(t)))
    p = write_recording(tmp_path / "unsorted" / "recordings" / "x", x.astype(np.complex64),
                        ReceiverSettings(100e6, FS, False, 32, 24, hardware="HackRF One"), start_time=T0)
    m = SessionManager(Store(tmp_path / "t.db"), tmp_path)
    m.classify_on = False
    try:
        raw = SigMFRecording.open(p)
        m.open_recording(m.store.add_recording(raw))
        m.control({"seek_s": 0.25, "playing": False})
        first = m.inspect(f_hz=100.15e6, bw_hz=20e3, seconds=0.6, save=True)
        cap = SigMFRecording.open(first["iq_path"])
        assert cap.filtered and not raw.filtered
        m.open_recording(m.store.add_recording(cap))
        m.control({"seek_s": 0.2, "playing": False})
        r = m.inspect(f_hz=100.15e6, bw_hz=15e3, seconds=0.3, save=True)
        rec, o = source.open_source(m.store, m.layout, r["observation_id"])
        assert rec.recording_id == raw.recording_id and rec.datatype == "ci8" and "filtered channel of capture #1" in o["raw_note"]
        fs2 = cap.settings.sample_rate_hz
        assert o["raw_sample_start"] / FS == pytest.approx(0.45, abs=2 / fs2) and o["raw_sample_end"] / FS == pytest.approx(0.75, abs=2 / fs2)
        assert json.loads(Path(r["iq_path"]).read_text())["global"]["tayf:parent"]["filtered"] is True
        # a capture from before raw samples were kept: no link, and it says why
        old = Path(shutil.copy(cap.meta_path, tmp_path / "old.sigmf-meta")); shutil.copy(cap.data_path, tmp_path / "old.sigmf-data")
        h = json.loads(old.read_text()); h["global"]["tayf:source"] = {"kind": "none"}; h["global"]["tayf:recording_id"] = "rec-old"
        old.write_text(json.dumps(h))
        m.open_recording(m.store.add_recording(SigMFRecording.open(old)))
        r = m.inspect(f_hz=100.15e6, bw_hz=15e3, seconds=0.3, save=True)
        st = source.status(m.store, m.layout, r["observation_id"])
        assert st["kind"] == "none" and not st["available"] and "were not kept" in st["reason"]
    finally:
        m.close()
