"""Station names and text (RDS), and moving the sound from signal to signal without stopping."""
import time

import numpy as np
import pytest

import tayf  # noqa: F401
from tayf.dsp.audio import AudioDemod
from tayf.dsp.rds import BITRATE, RDS, block
from tayf.store.stations import Stations

FS = 250e3
PI = 0xA299


def groups(name="TAYF FM ", text="Call 01 234567 now\r", repeat=1):
    """0A (name) and 2A (text) groups as 26-bit blocks."""
    out = []
    text = text.ljust(-(-len(text) // 4) * 4)
    for _ in range(repeat):
        for i in range(4):
            out += [(PI, "A"), (0x0000 | 10 << 5 | i, "B"), (0xE0E0, "C"), (ord(name[2 * i]) << 8 | ord(name[2 * i + 1]), "D")]
        for i in range(len(text) // 4):
            c = [ord(x) for x in text[4 * i:4 * i + 4]]
            out += [(PI, "A"), (0x2000 | 10 << 5 | i, "B"), (c[0] << 8 | c[1], "C"), (c[2] << 8 | c[3], "D")]
    return out


def mpx(blocks, snr=None, ppm=0.0, fs=FS, seed=0):
    bits = np.array([v >> (25 - i) & 1 for d, n in blocks for v in [block(d, n)] for i in range(26)])
    level = 1 - 2.0 * (np.cumsum(bits) % 2)                      # differential
    t = np.arange(int(len(bits) / BITRATE * fs)) / fs
    p = t * BITRATE * (1 + ppm * 1e-6)
    k = np.minimum(p.astype(int), len(bits) - 1)
    x = level[k] * np.sin(2 * np.pi * (p % 1)) * np.cos(2 * np.pi * 57e3 * (1 + ppm * 1e-6) * t + 0.7) * 3e3
    x += 6.75e3 * np.cos(2 * np.pi * 19e3 * t) + 30e3 * np.sin(2 * np.pi * 1e3 * t)
    return x if snr is None else x + np.random.default_rng(seed).normal(0, snr, len(x))


def read(x, fs=FS, sizes=(12_500, 9_999, 3_001)):
    r, i, k = RDS(fs), 0, 0
    while i < len(x):
        n = sizes[k % len(sizes)]
        r.process(x[i:i + n])
        i, k = i + n, k + 1
    return r


@pytest.mark.parametrize("ppm,fs", [(0, FS), (60, FS), (-60, 256e3)])
def test_name_text_and_phone(ppm, fs):
    s = read(mpx(groups(repeat=8), ppm=ppm, fs=fs), fs).status()
    assert (s["state"], s["pi"], s["name"], s["text"]) == ("receiving", "A299", "TAYF FM", "Call 01 234567 now")
    assert s["programme"] == "Pop music" and s["phones"] == ["01 234567"] and s["blocks_ok_pct"] > 95
    assert not s["name_scrolls"] and s["title"] == "TAYF FM"


def test_scrolling_names_are_never_mixed():
    b = []
    for w in ["CALL US ", "04443001", "  99.1  "] * 3:
        b += groups(w, repeat=2)
    r = read(mpx(b))
    assert {e["text"] for e in r.log if e["kind"] == "name"} == {"CALL US", "04443001", "99.1"}
    assert r.status()["name_scrolls"] and r.status()["title"] == "Call"       # the text up to the number


def test_a_phone_number_is_not_a_station_name():
    r = RDS(FS)
    r.log = [{"kind": "name", "text": "70959111", "n": 3}]
    assert r.title == "" and r.phones() == ["70959111"]
    r.log += [{"kind": "name", "text": t, "n": 1} for t in ("100.7MHz", "Beirut:", "Mobile")]
    assert r.title == ""                            # pieces of a scrolling name, seen live
    r.log.append({"kind": "name", "text": "Liban", "n": 1})
    assert r.title == "Liban"


def test_nothing_from_noise_or_a_station_without_rds():
    rng = np.random.default_rng(1)
    t = np.arange(int(20 * FS)) / FS
    for x in (rng.normal(0, 3e4, len(t)), 30e3 * np.sin(2 * np.pi * 1e3 * t) + 6.75e3 * np.cos(2 * np.pi * 19e3 * t) + rng.normal(0, 500, len(t))):
        s = read(x, sizes=(50_000,)).status()
        assert not s["name"] and not s["text"] and s["pi"] is None and not s["log"]


def test_a_gap_keeps_the_name_and_finds_the_bits_again():
    r = read(mpx(groups(repeat=5)))
    r.reset()
    assert r.status()["name"] == "TAYF FM" and r.status()["state"] == "searching"
    x = mpx(groups("NEXT ONE", repeat=5))[12_345:]
    for i in range(0, len(x), 12_500):
        r.process(x[i:i + 12_500])
    assert r.status()["state"] == "receiving" and "NEXT ONE" in r.names()


def test_silence_between_stations():
    fs = 2e6
    n = np.random.default_rng(0).normal(0, 0.05, (2, int(fs))).view()
    x = (n[0] + 1j * n[1]).astype(np.complex64)
    for squelch, loud in ((True, False), (False, True)):
        d = AudioDemod("WBFM", fs, 3e5, squelch)
        a = np.concatenate([d.process(x[i:i + 100_000]) for i in range(0, len(x), 100_000)])
        assert (np.abs(a).max() > 0.05) == loud


def test_stations_are_remembered(tmp_path):
    st = read(mpx(groups(repeat=8))).status()
    s = Stations(tmp_path / "stations.json")
    s.note(99.9e6, st, "2026-12-30T10:00:00+02:00")
    s.note(99.9e6, {**st, "state": "searching", "title": "wrong"}, "2026-12-30T10:00:01+02:00")
    s.flush()
    t = Stations(tmp_path / "stations.json").table()
    assert len(t) == 1 and t[0]["title"] == "TAYF FM" and t[0]["phones"] == ["01 234567"] and t[0]["f_hz"] == 99.9e6


@pytest.fixture
def client(tmp_path):
    from fastapi.testclient import TestClient
    from tayf.api.app import create_app
    with TestClient(create_app(tmp_path / "data")) as c:
        yield c
        c.delete("/api/session")


def loudest(ws, seconds):
    """Loudest tone of the sound after the last 'flush' in this time."""
    t, parts = time.monotonic(), []
    while time.monotonic() - t < seconds:
        m = ws.receive()
        if m.get("bytes"):
            parts.append(np.frombuffer(m["bytes"], "<i2") / 32767)
        elif "flush" in (m.get("text") or ""):
            parts = []
    a = np.concatenate(parts)
    P = np.abs(np.fft.rfft(a * np.hanning(len(a))))
    return np.fft.rfftfreq(len(a), 1 / 48000)[P.argmax()], np.sqrt(np.mean(a ** 2))


def test_moving_does_not_stop_the_sound(client):
    client.post("/api/session/live", json={"radio": "sim", "center_hz": 98.5e6, "sample_rate_hz": 2e6})
    first = client.post("/api/session/listen", json={"f_hz": 98.5e6}).json()
    with client.websocket_connect("/ws/audio") as ws:
        assert loudest(ws, 1.0)[1] > 0.05
        r = client.post("/api/session/listen", json={"f_hz": 98.93e6}).json()
        assert r["id"] == first["id"] and r["f_hz"] == 98.9e6 and r["active"]           # the same listener, moved
        assert loudest(ws, 1.0)[0] == pytest.approx(1000, abs=5)
        assert client.post("/api/session/listen", json={"f_hz": 105e6}).status_code == 409
        assert client.get("/api/session").json()["listen"]["active"]                    # the old one goes on
        # following the tuning: the sound may be asked for before the radio is there
        client.post("/api/session/listen", json={"f_hz": 101.3e6, "follow": True})
        client.post("/api/session/control", json={"center_hz": 101.3e6})
        f, level = loudest(ws, 1.5)
        l = client.get("/api/session").json()["listen"]
        assert l["active"] and l["id"] == first["id"] and f == pytest.approx(1000, abs=5) and level > 0.05
        assert client.get("/api/stations").json() == []                                  # the simulator is never remembered


def test_the_old_stations_name_never_appears_at_the_new_frequency():
    """In the middle of a move the old decoder is still there: its name must not be stored for the new station."""
    from tayf.session.listen import Listener
    l = object.__new__(Listener)
    l.demod = AudioDemod("WBFM", 2.5e5, 0.0)
    l.demod.f_hz = l.f_hz = 99.9e6
    l._move = None
    assert l.rds is l.demod.rds
    l.move(100.0e6)
    assert l.rds is None
    l._move = None                                  # the move has begun, the new decoder is not built yet
    assert l.rds is None
