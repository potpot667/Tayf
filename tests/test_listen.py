"""Live listening: the one-signal stream joins without seams, and known sound comes back."""
import numpy as np
import pytest

import tayf  # noqa: F401
from tayf.dsp.audio import FS_AUDIO, AudioDemod, guess_mode, station_frequency
from tayf.dsp.stream import ChannelStream

RNG = np.random.default_rng(1)


def noise(n, db):
    return 10 ** (db / 20) * np.sqrt(0.5) * (RNG.standard_normal(n) + 1j * RNG.standard_normal(n))


def fm(audio, dev, fs, off):
    return np.exp(1j * (2 * np.pi * dev * np.cumsum(audio) / fs + 2 * np.pi * off * np.arange(len(audio)) / fs))


def run(d, x, sizes=(100_000, 37_123, 64_001)):
    out, p, i = [], 0, 0
    while p < len(x):
        n = sizes[i % len(sizes)]
        out.append(d.process(x[p:p + n]))
        p, i = p + n, i + 1
    return np.concatenate(out)


def tone(a, f):
    """Amplitude of the tone at f, and everything else relative to it (dB)."""
    a = a[len(a) // 4:]
    t = np.arange(len(a)) / FS_AUDIO
    B = np.stack([np.cos(2 * np.pi * f * t), np.sin(2 * np.pi * f * t)], 1)
    c = np.linalg.lstsq(B, a, rcond=None)[0]
    return np.hypot(*c), 10 * np.log10(((a - B @ c) ** 2).mean() / ((B @ c) ** 2).mean())


@pytest.mark.parametrize("fs", [2e6, 10e6, 12.5e6, 2.4e6])
def test_stream_has_no_seams(fs):
    """A pure tone stays a pure tone at the right frequency, whatever the block sizes."""
    x = np.exp(2j * np.pi * (-321_234.5) * np.arange(int(0.2 * fs)) / fs).astype(np.complex64)
    s = ChannelStream(fs, -320_000.0, 16e3, 50e3)
    y = run(s, x)[300:]
    assert abs(np.abs(y) - 1).max() < 0.01
    step = np.angle(y[1:] * np.conj(y[:-1])) * s.fs / (2 * np.pi)
    assert abs(step + 1234.5).max() < 2


def test_raw_bytes_equal_complex():
    iq = RNG.integers(-100, 100, 400_000).astype(np.int8)
    a = ChannelStream(2e6, 3e5, 200e3, 250e3).process(iq)
    b = ChannelStream(2e6, 3e5, 200e3, 250e3).process((iq[::2] + 1j * iq[1::2]) / 128)
    assert np.abs(a - b).max() < 1e-5


@pytest.mark.parametrize("f", [130e3, 400e3, -430e3, 520e3, 930e3])
def test_neighbour_is_removed(f):
    fs = 2e6
    x = np.exp(2j * np.pi * f * np.arange(400_000) / fs)
    assert np.abs(run(ChannelStream(fs, 0, 200e3, 250e3), x)[300:]).max() < 1e-3


@pytest.mark.parametrize("fs", [2e6, 2.4e6])
def test_wbfm(fs):
    n = int(0.6 * fs)
    t = np.arange(n) / fs
    x = fm(0.5 * np.sin(2 * np.pi * 1000 * t) + 0.1 * np.sin(2 * np.pi * 19000 * t), 75e3, fs, 250e3)
    a = run(AudioDemod("WBFM", fs, 250e3), x)
    assert abs(len(a) / FS_AUDIO - 0.6) < 0.02
    amp, rest = tone(a, 1000)
    assert amp == pytest.approx(0.3 * 1 / np.hypot(1, 2 * np.pi * 1000 * 50e-6), rel=0.03) and rest < -45      # the pilot is gone


@pytest.mark.parametrize("mode", ["NBFM", "AM"])
def test_radio_voice_and_squelch(mode):
    """Silent on noise, opens for the transmission, silent again after it."""
    fs = 2e6
    n = int(0.6 * fs)
    s = np.sin(2 * np.pi * 1000 * np.arange(n) / fs)
    sig = fm(s, 2.5e3, fs, -300e3) if mode == "NBFM" else \
        (1 + 0.6 * s) * np.exp(-2j * np.pi * 300e3 * np.arange(n) / fs)
    x = np.concatenate([noise(n, 0), sig + noise(n, 0), noise(n, 0)])        # +21 dB (23 dB) in the channel
    d = AudioDemod(mode, fs, -300e3)
    a = run(d, x)
    k = FS_AUDIO // 10
    assert np.abs(a[:5 * k]).max() < 1e-6 and np.abs(a[-2 * k:]).max() < 1e-6
    amp, rest = tone(a[7 * k:12 * k], 1000)
    assert 0.1 < amp < 0.7 and rest < -15
    rough = np.diff(a, 2)                                    # noise at the edges would be loud and full of treble
    edge = max(np.abs(rough[p:p + 2 * k]).max() for p in (5 * k, 12 * k - k // 2))
    assert edge < 3 * np.abs(rough[8 * k:11 * k]).max()


@pytest.mark.parametrize("mode", ["NBFM", "AM"])
def test_squelch_stays_shut_on_noise(mode):
    d = AudioDemod(mode, 250e3, 0)
    assert np.abs(run(d, noise(int(250e3 * 20), 0), sizes=(12_500,))).max() == 0


def test_mode_guess_and_grid():
    assert [guess_mode(f) for f in (98e6, 121.5e6, 145.5e6)] == ["WBFM", "AM", "NBFM"]
    assert station_frequency(99.887e6, "WBFM") == 99.9e6 and station_frequency(145.52e6, "NBFM") == 145.52e6


# --- through the session and the browser connection ----------------------------
@pytest.fixture
def client(tmp_path):
    from fastapi.testclient import TestClient
    from tayf.api.app import create_app
    with TestClient(create_app(tmp_path / "data")) as c:
        yield c
        c.delete("/api/session")


def hear(ws, seconds):
    """Sound received until `seconds` of it are there, and the wall time it took."""
    import time
    t, parts, n = time.monotonic(), [], 0
    while n < seconds * FS_AUDIO and time.monotonic() - t < 3 * seconds + 5:
        m = ws.receive()
        if m.get("bytes"):
            parts.append(np.frombuffer(m["bytes"], "<i2") / 32767)
            n += len(parts[-1])
    return np.concatenate(parts), time.monotonic() - t


def test_listen_to_a_recording(client):
    rid = client.post("/api/recordings/synthetic?scene=am").json()["id"]
    st = client.post("/api/session", json={"recording_id": rid}).json()
    assert client.post("/api/session/listen", json={"f_hz": 130e6}).status_code == 409           # not in this recording
    r = client.post("/api/session/listen", json={"f_hz": 120.7e6}).json()
    assert r["mode"] == "AM" and r["active"]
    with client.websocket_connect("/ws/audio") as ws:
        a, _ = hear(ws, min(1.5, st["duration_s"] / 2))
        amp, rest = tone(a, 1000)
        assert amp == pytest.approx(0.42, rel=0.15) and rest < -8            # 60 % modulation x 0.7
        st = client.get("/api/session").json()
        assert st["playing"] and st["listen"]["quality"] == "fair"        # 13 dB
        client.post("/api/session/control", json={"playing": False})
        import time
        time.sleep(0.2)
        assert client.get("/api/session").json()["listen"]["paused"]
        client.post("/api/session/control", json={"playing": True, "speed": 2})
        assert "normal speed" in client.get("/api/session").json()["listen"]["ended"]


def test_display_follows_the_sound(client):
    rid = client.post("/api/recordings/synthetic?scene=am").json()["id"]
    client.post("/api/session", json={"recording_id": rid})
    client.post("/api/session/listen", json={"f_hz": 120.7e6})
    import time
    with client.websocket_connect("/ws/audio"), client.websocket_connect("/ws/spectrum") as sp:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1.0:
            sp.receive()
        assert client.get("/api/session").json()["position_s"] == pytest.approx(time.monotonic() - t0, abs=0.35)
        client.post("/api/session/control", json={"seek_s": 0.1})
        assert client.get("/api/session").json()["position_s"] < 0.5


def test_listen_live(client):
    client.post("/api/session/live", json={"radio": "sim", "center_hz": 98.5e6, "sample_rate_hz": 2e6})
    r = client.post("/api/session/listen", json={"f_hz": 98.512e6}).json()
    assert r["mode"] == "WBFM" and r["f_hz"] == 98.5e6                      # on the 100 kHz grid
    with client.websocket_connect("/ws/audio") as ws:
        a, took = hear(ws, 2.0)
        P = np.abs(np.fft.rfft(a[24000:] * np.hanning(len(a) - 24000)))
        assert np.fft.rfftfreq(len(a) - 24000, 1 / FS_AUDIO)[P.argmax()] == pytest.approx(1000, abs=3)
        assert took < 3.5
        client.post("/api/session/control", json={"center_hz": 98.7e6})     # still inside: the sound goes on
        hear(ws, 1.0)
        assert client.get("/api/session").json()["listen"]["active"]
        client.post("/api/session/control", json={"center_hz": 105e6})
        hear(ws, 1.0)
        import time
        time.sleep(1.0)
        assert "outside the received range" in client.get("/api/session").json()["listen"]["ended"]
