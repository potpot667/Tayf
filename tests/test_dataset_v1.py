"""Dataset V1: only the FM broadcast signal differs from V0, everything can be made again, production is untouched."""
import json
from pathlib import Path

import numpy as np
import pytest

import tayf
from tayf.ml import dataset_v1 as v
from tayf.ml import synth


def test_example_is_reproducible_and_leaves_the_v0_generator_in_place():
    before = synth.GENERATORS["WBFM"]
    a, b = v.example(7), v.example(7)
    assert np.array_equal(a[0], b[0]) and a[2] == b[2]
    assert synth.GENERATORS["WBFM"] is before


def test_strength_receiver_and_offset_are_those_of_v0():
    i, label = 23, "WBFM"
    imp = synth.group_impairments(np.random.default_rng(v._seed(0, f"syn-{label}-{i // 20:03d}", 0)))
    _, old = synth.make_example(label, np.random.default_rng(v._seed(0, label, i)), imp=imp)
    new = v.example(i)[2]
    assert new["snr_db"] == old["snr_db"] and new["level_dbfs"] == old["level_dbfs"]
    assert new["impairments"]["cfo_hz"] / new["obw_hz"] == pytest.approx(old["impairments"]["cfo_hz"] / old["obw_hz"], abs=1e-5)
    assert all(new["impairments"][k] == old["impairments"][k] for k in ("tilt_db", "linewidth_hz", "spur", "compression"))


def test_station_obeys_the_broadcast_limits():
    for k in range(6):
        x, fs, p = v.station(np.random.default_rng([1, k]))
        f = np.angle(x[1:] * np.conj(x[:-1])) * fs / 2 / np.pi
        assert np.abs(f).max() <= 75.1e3 and p["over_limit"] < 1e-3
        assert abs(v.measure(x, fs)["pilot"] - p["pilot_hz"]) < 700


@pytest.mark.skipif(not (v.V1 / "info.json").exists(), reason="V1 not generated here")
def test_other_classes_are_byte_identical():
    info = json.loads((v.V1 / "info.json").read_text())
    names = [n for n in info["v0_sha256"] if n.startswith("iq_") and n != "iq_WBFM.npy"]
    assert len(names) == 11 and all(v.sha256(v.V1 / n) == v.sha256(v.V0 / n) == info["v0_sha256"][n] for n in names)
    for n in ("index.jsonl", "features.csv"):
        a, b = ((d / n).read_text(encoding="utf-8").splitlines() for d in (v.V0, v.V1))
        assert len(a) == len(b) and all(p == q for p, q in zip(a, b) if "WBFM" not in p) and sum(p != q for p, q in zip(a, b)) == 2000


def test_production_never_imports_it():
    root = Path(tayf.__file__).parent
    assert not [p.name for p in root.rglob("*.py") if not p.name.startswith("dataset_v1") and p.name not in {"exp12_report.py", "bandwidth_eval.py", "bandwidth_robust.py", "candidate.py", "neural_data.py", "chirp_eval.py", "compare_v2.py", "dataset_v2.py", "generator_eval.py", "waveforms_v2.py"} and "dataset_v1" in p.read_text(encoding="utf8")]
