"""Phase 4 step 1-2: dataset specification and synthetic generation."""
import numpy as np
import pytest

from tayf.dsp.inspect import inspect
from tayf.ml.dataset import generate_synthetic, load
from tayf.ml.labels import MOD_CLASSES, UNKNOWN, families_for
from tayf.ml.spec import SNIPPET_LEN, split_of
from tayf.ml.synth import GENERATORS, make_example

CLEAN = {"tilt_db": 0.0, "linewidth_hz": 10.0, "spur": False, "spur_rel_db": 0.0, "compression": False, "compression_db": 1.0}


def test_every_class_has_a_generator_and_unknown_is_not_a_class():
    assert set(MOD_CLASSES) == set(GENERATORS)
    assert UNKNOWN not in MOD_CLASSES


@pytest.mark.parametrize("label", sorted(GENERATORS))
def test_examples_are_well_formed_and_reproducible(label):
    a, ma = make_example(label, np.random.default_rng(7))
    b, mb = make_example(label, np.random.default_rng(7))
    assert a.shape == (SNIPPET_LEN,) and a.dtype == np.complex64 and np.isfinite(a).all()
    assert np.array_equal(a, b) and ma == mb                       # same seed, same example
    if label != "Noise":
        assert -5 <= ma["snr_db"] <= 30 and ma["obw_hz"] > 0 and 0 < ma["airtime"] <= 1


@pytest.mark.parametrize("label", ["AM", "WBFM", "NBFM", "GMSK", "OFDM", "QPSK", "GFSK"])
def test_inspector_measures_the_generated_snr(label):
    """The generator's SNR convention and the Signal Inspector agree: SNR while transmitting, and the average
    over the capture is lower by 10 log10(airtime)."""
    errs, avg = [], []
    for s in range(6):
        y, m = make_example(label, np.random.default_rng(100 + s), snr_db=15.0, imp=CLEAN)
        r = inspect(y, m["fs_hz"], 0.0, m["obw_hz"])
        errs.append(r.snr_db - 15.0)
        avg.append(r.snr_avg_db - (15.0 + 10 * np.log10(m["airtime"])))
    assert abs(np.median(errs)) < 1.5 and abs(np.median(avg)) < 1.5, (errs, avg)


def test_splits_are_per_group_and_roughly_70_15_15(tmp_path):
    info = generate_synthetic(tmp_path, per_class=150, seed=3, classes=["QPSK", "OOK"], progress=lambda *_: None)
    x, metas = load(tmp_path)
    assert x.shape == (300, SNIPPET_LEN) and info["counts"] == {"QPSK": 150, "OOK": 150}
    groups = {}
    for m in metas:
        groups.setdefault(m["group"], set()).add(m["split"])
    assert all(len(s) == 1 for s in groups.values())                # a group never spans splits
    assert all(m["split"] == split_of(m["group"]) for m in metas)
    xt, mt = load(tmp_path, split="train", labels=["OOK"])
    assert all(m["label"] == "OOK" and m["split"] == "train" for m in mt) and len(xt) == len(mt)
    assert np.allclose(np.mean(np.abs(x) ** 2, axis=1), 1.0, atol=0.01)   # stored at unit RMS
    fr = [split_of(f"g{i}") for i in range(2000)]
    assert abs(fr.count("train") / 2000 - 0.70) < 0.04


def test_signal_families_are_hypotheses_from_modulation_band_and_width():
    assert [f.name for f in families_for("WBFM", 98.5e6, 180e3)] == ["FM broadcast"]
    assert [f.name for f in families_for("GFSK", 2426e6, 1.1e6)] == ["Bluetooth LE"]
    assert families_for("WBFM", 2426e6, 180e3) == []                 # FM outside the FM band: no family


def test_fsk_hint_needs_dwell_so_analog_fm_is_not_called_fsk():
    """FM with tone-like audio piles up at its two extremes like 2-FSK, but does not dwell there."""
    fm = fsk = 0
    for s in range(12):
        y, m = make_example("WBFM", np.random.default_rng(900 + s), snr_db=20.0, imp=CLEAN)
        fm += len(inspect(y, m["fs_hz"], 0.0, m["obw_hz"]).fsk_levels_hz or []) >= 2
        y, m = make_example("2FSK", np.random.default_rng(900 + s), snr_db=20.0, imp=CLEAN)
        fsk += len(inspect(y, m["fs_hz"], 0.0, m["obw_hz"]).fsk_levels_hz or []) >= 2
    assert fm == 0 and fsk >= 8, (fm, fsk)
