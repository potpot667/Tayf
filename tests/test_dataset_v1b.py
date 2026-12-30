"""Dataset V1b and the width rule: only narrow FM differs from V1, the radio obeys its limits, production stays out of it."""
from pathlib import Path

import numpy as np
import pytest

import tayf
from tayf.ml import compare_v1b as b
from tayf.ml import dataset_v1b as d
from tayf.ml import synth


def test_example_is_reproducible_and_keeps_v0s_strength():
    before = synth.GENERATORS["NBFM"]; x, y = d.example(23), d.example(23)
    assert np.array_equal(x[0], y[0]) and x[2] == y[2] and synth.GENERATORS["NBFM"] is before
    _, old = synth.make_example("NBFM", np.random.default_rng(d._seed(0, "NBFM", 23)), imp=synth.group_impairments(np.random.default_rng(d._seed(0, "syn-NBFM-001", 0))))
    assert x[2]["snr_db"] == old["snr_db"] and x[2]["level_dbfs"] == old["level_dbfs"]


def test_radio_stays_inside_its_channel():
    for k in range(8):
        x, fs, p = d.handheld(np.random.default_rng([1, k])); f = np.angle(x[1:] * np.conj(x[:-1])) * fs / 2 / np.pi
        assert np.abs(f).max() <= p["peak_limit_hz"] + 30 and d.MIN_OBW <= p["station_obw_hz"] <= d.CARSON[p["channel_khz"]]


@pytest.mark.skipif(not (d.OUT / "info.json").exists(), reason="V1b not generated here")
def test_other_classes_are_those_of_v1():
    for n in ("index.jsonl", "features.csv"):
        p, q = ((f / n).read_text(encoding="utf-8").splitlines() for f in (d.v.V1, d.OUT))
        assert len(p) == len(q) and all(i == j for i, j in zip(p, q) if "NBFM" not in i) and sum(i != j for i, j in zip(p, q)) == 2000


def test_width_names_fm_only_when_the_family_is_sure():
    class G:
        def check(self, F, k, exclude=()): return {"ok": True}
    cl, F = ["AM", "NBFM", "WBFM"], np.zeros((3, 1)); sure, unsure = np.tile([.1, .45, .45], (3, 1)), np.tile([.6, .2, .2], (3, 1))
    assert b.by_width(sure, cl, F, G(), 12e3) == "NBFM" and b.by_width(sure, cl, F, G(), 130e3) == "WBFM" and b.by_width(unsure, cl, F, G(), 12e3) is None


def test_production_never_imports_it():
    root = Path(tayf.__file__).parent
    assert not [p.name for p in root.rglob("*.py") if p.name not in ("dataset_v1b.py", "compare_v1b.py", "compare_v1.py", "exp12_report.py", "bandwidth_eval.py", "bandwidth_robust.py", "candidate.py", "neural_data.py", "chirp_eval.py", "compare_v2.py", "dataset_v2.py", "generator_eval.py", "waveforms_v2.py") and "v1b" in p.read_text(encoding="utf8")]
