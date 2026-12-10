"""Modulation estimate behind the Inspector (tayf.ml.classify): refusals, the wideband rule, the
fast channel, and the estimate on an inspection through the session."""
import time

import numpy as np
import pytest

import tayf  # noqa: F401
from tayf.ml import classify as cl
from tayf.ml import signal_level as sl

HAVE_MODEL = cl.MODEL_PATH.exists()


class _Unsure:
    """Stand-in model: equal probabilities for every class (so the vote says Unknown)."""
    classes_ = np.array(["A", "B"])

    def predict_proba(self, X):
        return np.full((len(X), 2), 0.5)


def _noise(n, seed=0):
    r = np.random.default_rng(seed)
    return ((r.normal(size=n) + 1j * r.normal(size=n)) / np.sqrt(2)).astype(np.complex64)


def test_refusals_and_rule_need_no_model():
    x = _noise(2_000_000)
    r = cl.classify_capture(x, 2e6, 100e6, 100e6, 50e3, signal_found=False, model=_Unsure())
    assert r["decision"] == "Unknown" and "no reliable signal" in r["basis"] and r["status"] == "no_signal"
    r = cl.classify_capture(x, 2e6, 100e6, 100.05e6, 50e3, model=_Unsure())          # 50 kHz from the LO
    assert r["decision"] == "Unknown" and "LO" in r["basis"] and r["status"] == "refused"
    r = cl.classify_capture(x, 2e6, 100e6, 100.05e6, 50e3, model=_Unsure(), raw_lo=False)  # channelized file: no spike
    assert "LO" not in r["basis"] and r["status"] == "no_signal"          # pure noise: no valid window
    r = cl.classify_capture(x, 20e6, 2442e6, 2442e6, 16.5e6, noise_like=True, model=_Unsure())
    assert r["decision"] == cl.NOISE_LIKE_WIDEBAND and r["evidence"] == "rule" and r["families"] == ["Wi-Fi (OFDM or DSSS)"]
    assert r["status"] == "rule"
    r = cl.classify_capture(x, 20e6, 2442e6, 2442e6, 16.5e6, noise_like=False, model=_Unsure())
    assert r["decision"] == "Unknown" and "out of spec" in r["basis"] and r["status"] == "refused"
    assert set(r) >= {"confidence", "agreement", "votes", "mean_proba", "n_valid", "n_windows", "families", "ms"}


def test_width_cap_uses_the_selected_width():
    x = _noise(2_000_000)
    # a 2.5 MHz "OBW" (inflated by a spur at the band edge) would put the LO in the channel; the
    # 1.5 MHz selection does not
    r = cl.classify_capture(x, 20e6, 2398.1e6, 2402e6, 2.5e6, model=_Unsure())
    assert "LO" in r["basis"]
    r = cl.classify_capture(x, 20e6, 2398.1e6, 2402e6, 2.5e6, model=_Unsure(), width_hz=1.5e6)
    assert "LO" not in r["basis"]


def test_fast_channel_matches_a_tone_and_notches_lines():
    fs, n = 10e6, 1_000_003                                              # an awkward length on purpose
    t = np.arange(n) / fs
    x = _noise(n) * 0.01 + np.exp(2j * np.pi * 1.234e6 * t) + 0.5 * np.exp(2j * np.pi * 1.300e6 * t)
    y, fsc = cl.channel(x.astype(np.complex64), fs, 1.2e6, 400e3, notch_offsets=[100e3])
    assert len(y) >= sl.SNIPPET_LEN and fsc == pytest.approx(400e3, rel=0.05)
    Y = np.abs(np.fft.fftshift(np.fft.fft(y))) ** 2
    f = np.fft.fftshift(np.fft.fftfreq(len(y), 1 / fsc))
    assert abs(f[np.argmax(Y)] - 34e3) < 2 * fsc / len(y)              # the tone, at its offset
    assert Y[np.argmin(np.abs(f - 100e3))] < 1e-3 * Y.max()            # the line at +100 kHz is gone


@pytest.mark.skipif(not HAVE_MODEL, reason="frozen model not in data/ml/models")
def test_estimate_on_an_inspection_through_the_session(tmp_path):
    from fastapi.testclient import TestClient
    from tayf.api.app import create_app
    with TestClient(create_app(tmp_path / "data")) as c:
        rid = c.post("/api/recordings/synthetic").json()["id"]
        c.post("/api/session", json={"recording_id": rid})
        m = c.app.state.manager
        m.next_frame()
        fm = c.post("/api/session/inspect", json={"f_hz": 99.6e6, "bw_hz": 250e3, "seconds": 1.0}).json()
        # a 2.7 kHz-wide key fob: 0.2 s bursts once per second -> 4 s give 4 burst windows
        ook = c.post("/api/session/inspect", json={"f_hz": 100.65e6, "bw_hz": 20e3, "seconds": 4.0}).json()
        for r, want in ((fm, "WBFM"), (ook, "OOK")):
            mod = r["modulation"]
            assert mod is not None and mod["decision"] in (want, "Unknown"), mod      # never a wrong class
            assert mod["n_windows"] >= 1 and mod["model"] == cl.MODEL_NAME
        assert ook["modulation"]["decision"] == "OOK" and ook["modulation"]["status"] == "identified"
        assert ook["modulation"]["ms"]["all_ms"] > 0 and abs(sum(ook["modulation"]["votes"].values()) - 1) < 1e-6
        assert ook["modulation"]["families"] == []          # 100.65 MHz is no key-fob band: no family hypothesis
        listed = c.get("/api/session/inspections").json()
        assert any(i.get("modulation") == "OOK" and i.get("modulation_status") == "identified" for i in listed)
        # reopening an inspection shows the stored estimate: the classifier does not run again
        calls = []
        orig = cl.classify_capture
        cl.classify_capture = lambda *a, **k: calls.append(1) or orig(*a, **k)
        try:
            again = c.get(f"/api/session/inspections/{ook['series_key']}").json()
            assert again["modulation"] == ook["modulation"] and calls == []
            # a classifier failure never loses the measurements
            cl.classify_capture = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
            bad = c.post("/api/session/inspect", json={"f_hz": 100.65e6, "bw_hz": 20e3, "seconds": 1.0}).json()
            assert bad["signal_found"] and bad["obw_hz"] > 0
            assert bad["modulation"]["status"] == "error" and "boom" in bad["modulation"]["basis"]
        finally:
            cl.classify_capture = orig
        # switched off / nothing there
        m.classify_on = False
        off = c.post("/api/session/inspect", json={"f_hz": 100.65e6, "bw_hz": 20e3, "seconds": 1.0}).json()
        assert off["modulation"]["status"] == "off" and off["signal_found"]
        m.classify_on = True
        empty = c.post("/api/session/inspect", json={"f_hz": 100.30e6, "bw_hz": 20e3, "seconds": 0.5}).json()
        if not empty["signal_found"]:
            assert empty["modulation"]["status"] == "no_signal"
        c.delete("/api/session")
