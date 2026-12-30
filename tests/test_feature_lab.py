"""The feature laboratory must show exactly what the production extractor computes."""
import numpy as np
import pytest
import tayf  # noqa: F401
from tayf.ml import feature_lab as lab
from tayf.ml.features import FEATURE_NAMES, extract
from tayf.ml.synth import GENERATORS, make_example


@pytest.mark.parametrize("label", list(GENERATORS))
def test_opened_extractor_is_identical(label):
    for s in range(4):
        x, m = make_example(label, np.random.default_rng(s))
        a, b = extract(x, m["fs_hz"]), lab.base_features(lab.stages(x, m["fs_hz"]))
        assert [a[k] for k in FEATURE_NAMES] == [b[k] for k in FEATURE_NAMES]
        assert np.isfinite(lab.features_all(x, m["fs_hz"])).all()


def test_dataset_generator_is_left_as_it_was():
    a, _ = make_example("GFSK", np.random.default_rng(3))
    lab.waveform("GFSK", 1, 65536)
    b, _ = make_example("GFSK", np.random.default_rng(3))
    assert len(a) == 4096 and np.array_equal(a, b)


def test_known_values():
    """Symbols' fourth moment, squared-signal line and phase slope on noise-free-ish signals."""
    def med(label, k, snr=30):
        return np.median([lab.candidates(lab.stages(lab.receive(w := lab.waveform(label, s, bursty=False), snr, s), w["fs"]))[k] for s in range(9)])
    assert med("QPSK", "sync_m4") == pytest.approx(1.0, abs=0.06) and med("16QAM", "sync_m4") == pytest.approx(1.32, abs=0.06)
    assert med("OFDM", "m4c") == pytest.approx(2.0, abs=0.15) and med("GFSK", "m4c") == pytest.approx(1.0, abs=0.03)
    assert med("GMSK", "x2_pair") > 0.8 and med("BPSK", "x2_pair") < 0.4
    assert med("2FSK", "phase_slope") == pytest.approx(0.5, abs=0.15)
    t = np.arange(8192) / 600e3                                              # FM by a slow 300 Hz tone: the frequency only drifts
    x = np.exp(1j * 60e3 / 300 * np.sin(2 * np.pi * 300 * t)) + 1e-3 * np.random.default_rng(0).standard_normal((8192, 2)) @ [1, 1j]
    assert lab.candidates(lab.stages(x, 600e3))["phase_slope"] > 0.9


def test_candidates_do_not_depend_on_the_gain():
    """A quiet recording (-80 dB) must give the same numbers (sync_m4 once fell into its guard constant)."""
    for c in ("QPSK", "Noise", "WBFM"):
        w = lab.waveform(c, 3, 4096, 4.0)
        x = lab.receive(w, 20.0)
        a, b = (lab.candidates(lab.stages(x * g, w["fs"])) for g in (1.0, 1e-4))
        for k in a:
            assert a[k] == pytest.approx(b[k], rel=1e-4, abs=1e-4), (c, k)
