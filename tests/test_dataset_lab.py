"""The prototype generator of notebook 08: reproducible, looks like a HackRF recording, and stays outside production."""
from pathlib import Path

import numpy as np
import pytest

import tayf
from tayf.ml import dataset_lab as dl


@pytest.mark.parametrize("label", ["WBFM", "NBFM", "GFSK", "QPSK"])
def test_capture_is_reproducible_and_8_bit(label):
    a, b = (dl.simulate(label, np.random.default_rng(5), snr_db=30) for _ in range(2))
    assert np.array_equal(a["x"], b["x"])
    v = np.r_[a["x"].real, a["x"].imag] * 128
    assert np.array_equal(v, np.round(v)) and v.min() >= -128 and v.max() <= 127


@pytest.mark.parametrize("label", ["WBFM", "GFSK", "QPSK"])
def test_tayf_measures_the_true_bandwidth(label):
    c = dl.simulate(label, np.random.default_rng(5), snr_db=30, neighbours=False)
    p = dl.process(c, k=2)
    assert p["found"] and p["windows"].shape[1] == 4096
    assert p["obw"] == pytest.approx(c["obw"], rel=.15)
    assert p["fs"] == pytest.approx(4 * p["obw"], rel=.02)


def test_fm_swing_stays_within_the_limit():
    x, _, fs, _, _ = dl.wbfm(np.random.default_rng(3))
    f = np.angle(x[1:] * np.conj(x[:-1])) * fs / 2 / np.pi
    assert np.abs(f).max() <= 75.1e3


def test_production_never_imports_the_prototype():
    root = Path(tayf.__file__).parent
    test_code = {"dataset_lab.py", "compare_v1.py", "compare_v1b.py", "dataset_v1b.py", "exp12_report.py", "bandwidth_eval.py", "bandwidth_robust.py", "candidate.py", "neural_data.py", "chirp_eval.py", "compare_v2.py", "dataset_v2.py", "generator_eval.py", "waveforms_v2.py"}                       # compare_v1: the evaluation of notebook 10
    text = {p.name: p.read_text(encoding="utf8") for p in root.rglob("*.py") if p.name not in test_code}
    assert not [n for n, t in text.items() if "dataset_lab" in t or "compare_v1" in t]
