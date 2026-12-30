"""Experiment 12: the new datasets go through the app's own steps, keep V0's groups, and stay out of production."""
import re
from pathlib import Path

import numpy as np
import pytest

import tayf  # noqa: F401
from tayf.ml import bandwidth_eval as bw, chirp_eval, dataset_v2 as d, waveforms_v2 as wf
from tayf.ml import classify, signal_level as sl
from tayf.ml.dataset import _seed

NEW = {"exp12_report.py", "bandwidth_eval.py", "bandwidth_robust.py", "candidate.py", "neural_data.py", "chirp_eval.py", "compare_v2.py", "dataset_v2.py", "generator_eval.py", "waveforms_v2.py"}


def test_production_never_imports_the_experiment():
    words = re.compile("|".join(n[:-3] for n in NEW if n != "candidate.py") + r"|exp1[2345]|ml\.candidate|import [^\n]*\bcandidate\b"); root = Path(tayf.__file__).parent
    assert not [p.name for p in root.rglob("*.py") if p.name not in NEW and words.search(p.read_text(encoding="utf8"))]


@pytest.mark.parametrize("label", ["AM", "OOK", "2FSK", "GFSK", "GMSK", "QPSK", "OFDM"])
def test_transmitters_repeat_and_have_the_width_they_state(label):
    from tayf.ml import synth
    a, b = (wf.make(label, wf.seed_of(label, 7)) for _ in range(2))
    assert np.array_equal(a["x"], b["x"]) and a["obw"] <= wf.MAX_OBW and len(a["on"]) == len(a["x"])
    assert synth.obw99(a["x"], a["fs"]) == pytest.approx(a["obw"], rel=.25)


def test_gmsk_and_gfsk_are_never_the_same_waveform():
    for i in range(40):
        assert wf.make("GMSK", i)["params"]["bt"] <= .4
        assert wf.make("GFSK", i)["params"]["bt"] >= .5


def test_v2a_keeps_v0s_strength_group_and_receiver():
    m, imp = d.v0_draws("QPSK", 45); _, n = d.window_a("QPSK", 45)
    assert n["snr_db"] == m["snr_db"] and n["level_dbfs"] == m["level_dbfs"] and all(n["impairments"][k] == v for k, v in m["impairments"].items() if k != "cfo_hz")
    assert n["impairments"]["cfo_hz"] / n["obw_hz"] == pytest.approx(m["impairments"]["cfo_hz"] / m["obw_hz"], rel=.05)      # the same share of the width
    assert d.v0_draws("QPSK", 41)[1] == imp and d.group_of("QPSK", 41) == d.group_of("QPSK", 45)


@pytest.mark.parametrize("version", ["V2b", "V2c"])
def test_windows_are_the_ones_the_app_would_classify(version, monkeypatch):
    """The dataset's windows = those classify._estimate hands to the model for the same capture and the same Inspector answer."""
    c = d.capture(version, "GFSK", 2, 9.); r = d.app(c); assert r["found"]; got = {}
    real = sl.window_features; monkeypatch.setattr(sl, "window_features", lambda w, fs: got.setdefault("x", (np.array(w), fs)) and real(w, fs))
    x = (c["raw"][:, 0].astype(np.float32) + 1j * c["raw"][:, 1].astype(np.float32)) / 128
    classify._estimate(x - x.mean(), c["fs"], 0., r["centre"], r["obw"], profile={}, model=classify.load_model(), width_hz=c["width"])
    assert got["x"][1] == pytest.approx(r["fs"]) and np.allclose(got["x"][0], r["windows"], atol=1e-6)


def test_captures_repeat_are_8_bit_and_hold_the_asked_strength():
    a, b = d.capture("V2c", "BPSK", 3), d.capture("V2c", "BPSK", 3); assert np.array_equal(a["raw"], b["raw"]) and a["raw"].dtype == np.int8
    c = d.capture("V2b", "QPSK", 5, 20.); x = c["raw"][:, 0] + 1j * c["raw"][:, 1].astype(float); n = len(x); P = np.abs(np.fft.fft(x * np.hanning(n))) ** 2; f = np.fft.fftfreq(n, 1 / c["fs"])
    band, quiet = np.abs(f - c["f0"]) < c["obw"] / 2, (np.abs(f - c["f0"]) > 1.5 * c["obw"]) & (np.abs(f) > .02 * c["fs"])
    assert 10 * np.log10(P[band].mean() / P[quiet].mean() - 1) == pytest.approx(c["receiver"]["snr_db"] + 10 * np.log10(c["on"].mean()), abs=1.5)


def test_every_capture_fits_the_receiver():
    r = np.random.default_rng(0)
    for obw in np.geomspace(2e3, wf.MAX_OBW, 60):
        fs, f0 = d.tuning(r, obw); assert abs(f0) + 2 * obw <= .45 * fs and abs(f0) - 2 * obw > classify.LO_GUARD_FRAC * fs


def test_width_comes_from_the_samples():
    from tayf.ml.features import extract
    fs = 1e6; r = np.random.default_rng(1); x = np.cumsum(r.standard_normal(4096)); y = np.exp(2j * np.pi * np.cumsum(5e4 * np.sin(2 * np.pi * 1e3 * np.arange(4096) / fs)) / fs) + .01 * (r.standard_normal(4096) + 1j * r.standard_normal(4096))
    assert 8e4 < bw.window_obw(y, fs) < 1.3e5 and bw.window_obw(y, 2 * fs) == pytest.approx(2 * bw.window_obw(y, fs))
    assert "obw" not in " ".join(k for k in extract(y, fs) if k == "log_obw")


def test_width_rule_only_speaks_inside_the_fm_family():
    class G:
        def check(self, F, k, exclude=()): return {"ok": True}
    k = np.array(["AM", "NBFM", "WBFM"]); F = np.zeros((4, 2)); fm = np.tile([.1, .5, .4], (4, 1)); am = np.tile([.8, .1, .1], (4, 1))
    assert bw.by_width(fm, k, F, G(), 1.2e5) == "WBFM" and bw.by_width(fm, k, F, G(), 1.1e4) == "NBFM" and bw.by_width(am, k, F, G(), 1.2e5) is None


def test_chirp_check_sees_chirps_and_nothing_else():
    assert chirp_eval._job(("sweep", (1, 12, 9, False)))["found"]
    for l in ("2FSK", "GFSK", "QPSK", "OFDM"): q = wf.make(l, wf.seed_of(l, 1)); assert not chirp_eval.check(q["x"], q["fs"], q["obw"])["found"]
    assert not chirp_eval._job(("sweep", (1, 12, 9, True)))["found"]


def test_the_23_number_distance_check_accepts_its_own_training_class():
    """features.csv names airtime twice; filling only one of them once made the check refuse everything."""
    import pandas as pd
    r = np.random.default_rng(0); T = []
    for k, (label, width) in enumerate((("AM", 4.), ("OOK", 4.6), ("QPSK", 6.))):
        t = pd.DataFrame(r.normal(k, 1, (400, len(bw.FEATURE_NAMES))), columns=["airtime.1" if n == "airtime" else n for n in bw.FEATURE_NAMES])
        T.append(t.assign(snr_est_db=20., airtime=.5, label=label, split="train", group=[f"{label}{i // 20}" for i in range(400)], log_obw=r.normal(width, .1, 400)))
    d = pd.concat(T, ignore_index=True); g = bw.guard_for(d, ["AM", "OOK", "QPSK"], bw.CF23); assert g.features[-1] == "airtime"
    ok = [g.check(bw.matrix(w, bw.CF23), w.label.iloc[0])["ok"] for _, w in d.groupby("group")]
    assert np.mean(ok) >= .9
