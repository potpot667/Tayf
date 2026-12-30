"""Notebook 15: the fingerprint checks (tayf.dsp.fingerprints) and the fast building blocks (tayf.dsp.fast)."""
import tayf  # noqa: F401  (first: DLL path)
import numpy as np
import pytest
from scipy import ndimage
from scipy import signal as sps

from tayf.dsp import fast
from tayf.dsp import fingerprints as fp
from tayf.dsp.inspect import _band, _band_filter
from tayf.ml import classify as cl

FS = 1e6
R = np.random.default_rng(3)


def noise(n, db):
    return 10 ** (db / 20) * (R.standard_normal(n) + 1j * R.standard_normal(n)) / np.sqrt(2)


def speech(n, fs):
    v = sps.sosfilt(sps.butter(4, [300, 3000], "bandpass", fs=fs, output="sos"), R.standard_normal(n))
    return v / np.abs(v).max()


def at(z, f, fs=FS):
    return z * np.exp(2j * np.pi * f * np.arange(len(z)) / fs)


@pytest.mark.parametrize("kind, want", [("fm", "NBFM"), ("quiet fm", "NBFM"), ("am", "AM"), ("silent", "carrier"), ("over am", "AM")])
def test_voice_on_a_carrier(kind, want):
    n = 1_000_000
    v = speech(n, FS)
    fm = lambda dev: np.exp(2j * np.pi * np.cumsum(v) * dev / FS)
    z = {"fm": lambda: fm(2500), "quiet fm": lambda: fm(400), "am": lambda: 1 + 0.6 * v, "over am": lambda: 1 + 1.0 * v, "silent": lambda: np.ones(n)}[kind]()
    q = fp.voice_on_carrier(at(z, 2e5) + noise(n, -25), FS, 2e5, 10e3)
    assert q["result"] == "pass" and q["value"]["modulation"] == want, q


def test_keying_and_noise_are_not_voice():
    n = 1_000_000
    t = np.arange(n) / FS
    key = (t % 1.4e-3 < 0.77e-3).astype(float)                                   # a key fob's pulses, 714 a second: inside the speech band
    assert fp.voice_on_carrier(at(key, 2e5) + noise(n, -25), FS, 2e5, 20e3)["result"] == "fail"
    assert fp.voice_on_carrier(noise(n, 0), FS, 2e5, 20e3)["result"] == "fail"
    assert fp.voice_on_carrier(noise(n, 0), FS, 2e5, 100e3)["result"] == "not_applicable"


def gmsk(n, fs, rate):
    b = R.choice([-1.0, 1.0], int(n * rate / fs) + 8)
    up = np.interp(np.arange(n) * rate / fs, np.arange(len(b)), b)               # smooth between bits, about as GSM's Gaussian filter
    k = np.floor(np.arange(n) * rate / fs).astype(int)
    return np.exp(1j * np.pi / 2 * np.cumsum(0.5 * up + 0.5 * b[k]) * rate / fs)


def test_gsm_symbol_rate():
    n = 2_000_000
    g = lambda rate: at(gmsk(n, FS, rate), 1.5e5 + 800) + noise(n, -10)
    q = fp.gsm_rate(g(fp.GSM_RATE), FS, 935.05e6, 935.2e6 + 3e3, 250e3)
    assert q["result"] == "pass" and abs(q["value"]["offset_hz"] - 800) < 5
    assert fp.gsm_rate(g(250e3), FS, 935.05e6, 935.2e6, 250e3)["result"] == "fail"             # another rate
    assert fp.gsm_rate(g(fp.GSM_RATE), FS, 433.8e6, 433.95e6, 250e3)["result"] == "not_applicable"


def test_fm_pilot():
    n = 1_000_000
    t = np.arange(n) / FS
    m = 0.5 * speech(n, FS) + 0.1 * np.sin(2 * np.pi * 19e3 * t)
    z = lambda m: at(np.exp(2j * np.pi * 75e3 * np.cumsum(m) / FS), 2e5) + noise(n, -20)
    assert fp.fm_pilot(z(m), FS, 2e5, 150e3)["result"] == "pass"
    assert fp.fm_pilot(z(0.5 * speech(n, FS)), FS, 2e5, 150e3)["result"] == "fail"


def test_a_pass_names_the_signal_and_the_switch_turns_it_off(monkeypatch):
    n = 1_000_000
    x = (at(np.exp(2j * np.pi * np.cumsum(speech(n, FS)) * 2500 / FS), 2e5) + noise(n, -25)).astype(np.complex64)
    r = cl.classify_capture(x, FS, 145e6, 145.2e6, 9e3)
    assert (r["decision"], r["status"], r["verified"]) == ("NBFM", "verified", ["NBFM"]) and r["families"]
    assert next(c for c in r["checks"] if c["result"] == "pass")["association"]["state"].startswith("same band")
    monkeypatch.setattr(cl, "USE_FINGERPRINTS", False)
    old = cl.classify_capture(x, FS, 145e6, 145.2e6, 9e3)
    assert old["status"] != "verified" and len(old["checks"]) <= 4
    assert old["estimate"] == r["estimate"]                                      # the model's own answer does not depend on the checks


# ---------------------------------------------------------------- the same maths, faster
def test_fast_pieces_equal_the_plain_ones(monkeypatch):
    monkeypatch.setattr(fast, "CHUNK", 1000)
    z = (R.standard_normal(10_007) + 1j * R.standard_normal(10_007)).astype(np.complex64)
    assert np.allclose(fast.power(z), np.abs(z) ** 2, rtol=1e-6)
    assert np.allclose(fast.phase_steps(z), np.angle(z[1:] * np.conj(z[:-1])), atol=1e-5)
    assert np.allclose(fast.shift(z, 0.12345), z * np.exp(-2j * np.pi * 0.12345 * np.arange(len(z))), atol=1e-5)
    for w in (1, 4, 7, 64, 3001):
        assert np.allclose(fast.mavg(np.abs(z), w), ndimage.uniform_filter1d(np.abs(z).astype(float), w, mode="nearest"), rtol=1e-5)
    f, p = fast.welch(z, 5.0, 256)
    assert np.allclose(p, sps.welch(z, 5.0, nperseg=256, return_onesided=False, detrend=False)[1], rtol=1e-5)
    s = sps.spectrogram(z, 5.0, nperseg=64, noverlap=0, return_onesided=False, detrend=False, mode="psd")[2]
    assert np.allclose(fast.columns(z, 5.0, 64, 3, 20)[1], s[:, ::3][:, :20], rtol=1e-4)
    assert np.allclose(fast.autocorrelation(z, 50), [np.vdot(z[:len(z) - k], z[k:]) for k in range(50)], atol=0.02)


def test_runs_and_their_inverse(monkeypatch):
    monkeypatch.setattr(fast, "CHUNK", 100)
    for q in range(200):
        m = R.random(int(R.integers(1, 1500))) < R.random()
        s, e = fast.runs(m)
        assert np.array_equal(fast.paint(len(m), s, e), m)
        if len(s):
            v = R.random(len(m))
            assert np.allclose(fast.over_runs(np.maximum, v, s, e), [v[a:b].max() for a, b in zip(s, e)])


def test_band_filter_bins():
    for c, w, lo, hi in ((0, 1e4, -np.inf, np.inf), (3e5, 4e5, -np.inf, np.inf), (-1e5, 5e4, -1.2e5, 3e5), (0, 6e5, -4.5e5, 2e5)):
        f = np.fft.fftfreq(8001, 1 / FS)
        g = _band_filter(np.abs((f - c + FS / 2) % FS - FS / 2), w) * ((f > lo) & (f < hi))
        H, bw = _band(8001, FS, w, c, lo, hi)
        assert np.abs(H - g).max() < 1e-5 and bw == pytest.approx(np.mean(g ** 2) * FS, rel=2e-3)


def test_a_settled_voice_check_takes_the_am_hint_away(tmp_path):
    from datetime import datetime, timezone

    from tayf.core.models import ReceiverSettings
    from tayf.core.sigmf_io import write_recording
    from tayf.session.manager import SessionManager
    from tayf.store.db import Store
    n = 2_000_000
    hum = 1 + 0.2 * np.sin(2 * np.pi * 100 * np.arange(n) / FS)                  # strength wobbles at 100 Hz, below speech
    x = 0.3 * (at(hum * np.exp(2j * np.pi * np.cumsum(speech(n, FS)) * 400 / FS), 2e5) + noise(n, -30)).astype(np.complex64)
    p = write_recording(tmp_path / "r", x, ReceiverSettings(center_freq_hz=145e6, sample_rate_hz=FS), "cf32_le", datetime.now(timezone.utc), "")
    store = Store(tmp_path / "t.db")
    store.scan_folder(tmp_path)
    m = SessionManager(store, tmp_path)
    try:
        m.open_recording(store.recordings()[0]["id"])
        r = m.inspect(f_hz=145.2e6, bw_hz=25e3, seconds=1.0)
        assert r["modulation"]["verified"] == ["NBFM"] and p.exists()
        assert not [h for h in r["hints"] if h["value"] == "AM-like"] and not [q for q in r["notes"] if q.startswith("AM-like")]
    finally:
        m.close()
        store.close()


def mono(n, fs, db, kind="fm"):
    """A mono talk station: speech with pauses, 50 kHz peak swing, no pilot."""
    a = speech(n, fs) * (np.sin(2 * np.pi * 1.5 * np.arange(n) / fs) > -0.3)
    if kind == "fm":
        return np.exp(2j * np.pi * np.cumsum(50e3 * np.clip(a / 3, -1, 1)) / fs) + noise(n, db)
    if kind == "carrier":
        return np.ones(n) + noise(n, db)
    if kind == "am":
        return 1 + 0.3 * np.clip(a / 3, -1, 1) + noise(n, db)
    rng = np.random.default_rng(3)                                             # 100 kBd 2-FSK, +-50 kHz
    return np.exp(2j * np.pi * np.cumsum(50e3 * np.repeat(rng.choice([-1, 1], n // 10 + 1), 10)[:n]) / fs) + noise(n, db)


@pytest.mark.parametrize("kind,want", [("fm", "pass"), ("carrier", "fail"), ("am", "fail"), ("fsk", "fail")])
def test_undoing_the_fm(kind, want):
    c = fp.fm_undo(at(mono(int(FS), FS, -15, kind), 2e5), FS, 2e5, 98.5e6, 1e5)
    assert c["result"] == want, c
    assert fp.fm_undo(noise(int(FS), 0), FS, 0.0, 98.5e6, 1e5)["result"] == "fail"
    assert fp.fm_undo(noise(int(FS), 0), FS, 0.0, 433e6, 1e5)["result"] == "not_applicable"


def test_a_mono_station_is_named():
    x = at(mono(int(FS), FS, -15), 2e5).astype(np.complex64)
    r = cl.classify_capture(x, FS, 98.3e6, 98.5e6, 1e5)
    assert r["decision"] == "WBFM" and r["status"] == "verified" and "mono" in r["families"][0]
