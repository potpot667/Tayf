"""Inspector reliability (frames, no-signal, hints), time zoom and the burst trigger,
on synthetic key-fob-like bursts with known timing."""
import time

import numpy as np
import pytest

from tayf.dsp.inspect import inspect, time_views
from tayf.dsp.trigger import BurstTrigger, TriggerConfig

FS = 1e6


def noise(n, seed=0, power_db=-60.0):
    rng = np.random.default_rng(seed)
    return np.sqrt(10 ** (power_db / 10) / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))


def fob(duration_s, frames, offset=100e3, level_db=-30.0, seed=1):
    """Key-fob-like OOK: PWM bits (0.35 ms or 0.7 ms on, 1.4 ms per bit) in frames.
    frames: list of (start_s, length_s)."""
    n = int(duration_s * FS)
    t = np.arange(n) / FS
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, int(duration_s / 1.4e-3) + 2)
    slot = (t / 1.4e-3).astype(int)
    on = (t % 1.4e-3) < np.where(bits[slot] == 1, 0.7e-3, 0.35e-3)
    inside = np.zeros(n, bool)
    for a, L in frames:
        inside |= (t >= a) & (t < a + L)
    return 10 ** (level_db / 20) * (on & inside) * np.exp(2j * np.pi * offset * t)


def test_fob_frames_pulses_and_hints():
    # frames of 214 bits (299.6 ms) every 223 bits (312.2 ms), from bit 72 (0.1008 s): 3 whole,
    # the 4th cut by the capture end. Frames start on a bit boundary, like a real fob's.
    bit = 1.4e-3
    starts = [(72 + 223 * k) * bit for k in range(4)]
    x = noise(int(1.3 * FS)) + fob(1.3, [(s, 214 * bit) for s in starts])
    # a noise spike between frames (one short pulse) must not become a frame
    i = int(0.4060 * FS)
    x[i:i + 300] += 10 ** (-30 / 20) * np.exp(2j * np.pi * 100e3 * np.arange(i, i + 300) / FS)
    r = inspect(x, FS, 100e3, 20e3)
    b = r.bursts
    assert r.signal_found and not b.continuous
    assert b.frames_complete == 3 and b.frames_partial == 1 and b.stray_pulses == 1
    assert b.packet_ms["median"] == pytest.approx(299.6, abs=1.1)            # minus the last bit's off time
    assert b.packet_period_ms == pytest.approx(312.2, abs=0.1)
    assert b.period_ms == pytest.approx(1.4, abs=0.02)
    assert 0.3 < b.length_ms["min"] < 0.4 and 0.65 < b.length_ms["max"] < 0.75     # the two PWM widths
    # on/off keying: no symbol rate, no constellation; the hint says OOK
    assert r.symbol_rate_hz is None and r.constellation_order is None and r.views["constellation"] is None
    assert [h["value"] for h in r.hints] == ["on/off (OOK/ASK-like)"]
    assert not any("Other signals" in n for n in r.notes)


def test_one_frame_between_noise_blips_is_one_frame():
    x = noise(int(0.6 * FS)) + fob(0.6, [(0.2002, 0.1498)])
    for t in (0.05, 0.5):                                                  # a blip before and after
        i = int(t * FS)
        x[i:i + 300] += 10 ** (-30 / 20) * np.exp(2j * np.pi * 100e3 * np.arange(i, i + 300) / FS)
    b = inspect(x, FS, 100e3, 20e3).bursts
    assert b.frames_complete == 1 and b.stray_pulses == 2
    assert b.packet_ms["median"] == pytest.approx(149.8, abs=1.2)


def test_no_signal_gives_no_measurements():
    x = noise(int(0.5 * FS), seed=3)
    r = inspect(x, FS, 200e3, 25e3)
    assert not r.signal_found
    assert r.obw_hz is None and r.power_dbfs is None and r.hints == [] and r.fsk_levels_hz == []
    assert r.symbol_rate_hz is None and r.am_depth is None and r.bursts.count == 0
    assert "No reliable signal" in r.notes[0]


def test_weak_but_real_tone_is_found():
    n = int(0.5 * FS)
    x = noise(n) + 10 ** (-85 / 20) * np.exp(2j * np.pi * 200e3 * np.arange(n) / FS)   # ~15 dB in a narrow bin
    assert inspect(x, FS, 200e3, 5e3).signal_found


def test_time_views_zoom_and_full_view_keep_pulses():
    x = noise(int(1.3 * FS)) + fob(1.3, [(0.1, 1.1)])
    r = inspect(x, FS, 100e3, 20e3)
    full = r.views["time"]
    assert full["decimated"] and len(full["envelope"]["t_ms"]) <= 2000
    # min/max decimation keeps every pulse's top: the full view's max equals the true pulse level
    on_db = 10 * np.log10(np.max(r.series["env"]))
    assert max(full["envelope"]["db"]) == pytest.approx(on_db, abs=0.01)
    # zoom to 3 ms: single channel samples, not decimated
    z = time_views(r.series, 0.5000, 0.5030)
    assert not z["decimated"] and z["t0_ms"] == pytest.approx(500.0, abs=0.1)
    assert len(z["iq"]["i"]) == pytest.approx(3e-3 * r.fs_channel_hz, abs=3)


def feed_all(trig, x, chunk):
    for k in range(0, len(x), chunk):
        if trig.feed(x[k:k + chunk], k) == "done":
            break
    return trig


def test_trigger_captures_whole_frame_with_pre_and_post():
    x = noise(int(2.0 * FS)) + fob(2.0, [(1.0003, 0.2996)])                 # starts on a bit boundary
    trig = feed_all(BurstTrigger(FS, TriggerConfig(100e3, 20e3, 10.0, pre_s=0.05, post_s=0.2, max_s=3)), x, 50_000)
    assert trig.state == "done"
    # two windows in a row over the threshold: a short first pulse fills only one, so the
    # trigger may come one bit later; the pre-trigger time still holds the start
    assert 1.0003 <= trig.trigger_index / FS + trig.win_s and trig.trigger_index / FS <= 1.0003 + 1.5e-3
    assert (trig.trigger_index - trig.start_index) / FS == pytest.approx(0.05, abs=1e-3)
    assert trig.start_index / FS < 1.0003 - 0.045
    # gaps between pulses (< post) do not end it; it ends 0.2 s after the last pulse
    assert trig.end_index / FS == pytest.approx(1.2999 + 0.2, abs=1e-3 + 3 * trig.win_s)


def test_trigger_ignores_noise_and_single_spikes():
    x = noise(int(5 * FS), seed=7)
    for k in range(10):                                                   # 10 isolated 0.1 ms spikes
        i = int((0.5 + 0.4 * k) * FS)
        x[i:i + 100] += 10 ** (-30 / 20) * np.exp(2j * np.pi * 100e3 * np.arange(100) / FS)
    trig = feed_all(BurstTrigger(FS, TriggerConfig(100e3, 20e3, 10.0)), x, 100_000)
    assert trig.state == "armed" and trig.ignored >= 8
    with pytest.raises(ValueError):
        BurstTrigger(FS, TriggerConfig(100e3, 20e3, 1.0))                  # too low a threshold


def test_trigger_reference_ignores_a_burst_during_arming():
    x = noise(int(2 * FS)) + fob(2.0, [(0.0, 0.05), (1.2, 0.2)])
    trig = feed_all(BurstTrigger(FS, TriggerConfig(100e3, 20e3, 10.0, pre_s=0.01)), x, 20_000)
    assert trig.state in ("capturing", "done") and trig.trigger_index / FS == pytest.approx(1.2, abs=0.002)


def test_armed_mid_frame_waits_for_the_next_frame_start():
    # frames of 299.6 ms every 312.2 ms (12.6 ms gaps); armed while the first is on
    bit = 1.4e-3
    x = noise(int(1.2 * FS)) + fob(1.2, [(k * 223 * bit, 214 * bit) for k in range(4)])
    trig = BurstTrigger(FS, TriggerConfig(100e3, 20e3, 10.0, pre_s=0.005, post_s=0.005, max_s=1))
    for k in range(0, len(x), 10_000):
        if trig.feed(x[k:k + 10_000], k) != "armed" and trig.state != "learning":
            break
        seen_busy = trig.busy or locals().get("seen_busy", False)
    assert seen_busy                                                       # it said "already on"
    assert trig.trigger_index / FS == pytest.approx(223 * bit, abs=1.5e-3)  # the second frame's start


def test_arm_on_a_recording_finds_the_burst(tmp_path):
    from fastapi.testclient import TestClient
    from tayf.api.app import create_app
    with TestClient(create_app(tmp_path / "data")) as c:
        rid = c.post("/api/recordings/synthetic").json()["id"]               # OOK at 100.65 MHz: 0.2 s every 1 s
        c.post("/api/session", json={"recording_id": rid})
        st = c.post("/api/session/arm", json={"f_hz": 100.65e6, "bw_hz": 10e3, "post_ms": 100}).json()
        for _ in range(100):
            st = c.get("/api/session/arm").json()
            if st["state"] in ("done", "error", "timeout"):
                break
            time.sleep(0.1)
        assert st["state"] == "done", st
        r = st["result"]
        # the burst at 0 s comes while the trigger is still learning the noise: it waits for the next
        assert r["signal_found"] and r["trigger"]["at_s"] == pytest.approx(1.0, abs=0.01)
        assert r["trigger"]["length_ms"] == pytest.approx(50 + 200 + 100, abs=10)
        assert not r["bursts"]["continuous"] and r["observation_id"] is None          # kept in the session only
        assert c.post(f"/api/session/inspections/{r['series_key']}/save", json={}).json()["observation_id"]
        v = c.get("/api/session/inspect/view", params={"key": r["series_key"], "t0_ms": 60, "t1_ms": 62}).json()
        assert not v["decimated"] and v["t0_ms"] == pytest.approx(60, abs=0.1)
        # nothing at an empty frequency: reported, not measured, not saved
        e = c.post("/api/session/inspect", json={"f_hz": 100.85e6, "bw_hz": 10e3}).json()
        assert e["signal_found"] is False and e["observation_id"] is None and e["obw_hz"] is None
        c.delete("/api/session")


def test_arm_live_on_the_simulated_key_fob(tmp_path):
    from tayf.session.manager import SessionManager
    from tayf.store.db import Store
    m = SessionManager(Store(tmp_path / "t.db"), tmp_path / "rec")
    try:
        m.open_live("sim", center_hz=433.92e6, sample_rate_hz=2e6, lna_db=24, vga_db=30)
        m.arm(433.92e6, 20e3, threshold_db=10, pre_ms=20, post_ms=100, max_s=1, timeout_s=5)
        for _ in range(100):
            st = m.arm_status()
            if st["state"] in ("done", "error", "timeout"):
                break
            time.sleep(0.1)
        assert st["state"] == "done", st
        r = st["result"]
        assert r["trigger"]["length_ms"] == pytest.approx(20 + 150 + 100, abs=10)   # the whole 0.15 s burst
        assert r["signal_found"] and not r["bursts"]["continuous"]
        m.arm(434.6e6, 20e3, timeout_s=1)                                    # nothing there
        time.sleep(1.5)
        assert m.arm_status()["state"] == "timeout"
    finally:
        m.close()


def test_keep_waiting_captures_every_burst_live(tmp_path):
    """repeat=True re-arms after each capture: the simulated fob (0.15 s every 1 s) is caught
    again and again, each capture goes to the session list, nothing is saved."""
    from tayf.session.manager import SessionManager
    from tayf.store.db import Store
    m = SessionManager(Store(tmp_path / "t.db"), tmp_path / "rec")
    try:
        m.open_live("sim", center_hz=433.92e6, sample_rate_hz=2e6, lna_db=24, vga_db=30)
        m.arm(433.92e6, 20e3, threshold_db=10, pre_ms=20, post_ms=100, max_s=1, timeout_s=1, repeat=True)
        time.sleep(4.5)                                                      # longer than timeout_s: no timeout
        st = m.arm_status()
        assert st["repeat"] and st["state"] in ("learning", "armed", "capturing"), st
        m.disarm()
        for _ in range(100):                                                 # let pending measurements finish
            st = m.arm_status()
            if st["measuring_n"] == 0:
                break
            time.sleep(0.1)
        caps = [c for c in st["captures"] if c.get("signal_found")]
        assert len(caps) >= 3, st["captures"]
        assert all(c["length_ms"] == pytest.approx(20 + 150 + 100, abs=15) for c in caps)
        assert {c["key"] for c in caps} <= {i["key"] for i in m.inspections()}   # in the session list
        assert all(not i.get("saved") for i in m.inspections())
    finally:
        m.close()


def test_keep_waiting_on_a_recording_finds_each_burst_then_finishes(tmp_path):
    from fastapi.testclient import TestClient
    from tayf.api.app import create_app
    with TestClient(create_app(tmp_path / "data")) as c:
        rid = c.post("/api/recordings/synthetic").json()["id"]               # OOK at 100.65 MHz: 0.2 s every 1 s
        c.post("/api/session", json={"recording_id": rid})
        c.post("/api/session/arm", json={"f_hz": 100.65e6, "bw_hz": 10e3, "post_ms": 100, "repeat": True})
        for _ in range(300):
            st = c.get("/api/session/arm").json()
            if st["state"] in ("finished", "error", "timeout") and st["measuring_n"] == 0:
                break
            time.sleep(0.1)
        assert st["state"] == "finished", st
        found = [x for x in st["captures"] if x.get("signal_found")]
        at = sorted(c.get(f"/api/session/inspections/{x['key']}").json()["trigger"]["at_s"] for x in found)
        assert at == pytest.approx([1.0, 2.0, 3.0, 4.0], abs=0.01)          # every burst after the noise-learning one
        c.delete("/api/session")
