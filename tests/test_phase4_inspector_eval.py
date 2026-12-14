"""Evaluation harness (tayf.ml.inspector_eval): outcome rules, the shared decision path and the
synthetic pseudo-signal run on a small made-up feature table."""
import numpy as np
import pandas as pd

import tayf  # noqa: F401
from tayf.ml import inspector_eval as ie
from tayf.ml import signal_level as sl
from tayf.ml.features import FEATURE_NAMES


class _Fixed:
    """Stand-in model: always the same probabilities."""
    def __init__(self, classes, p):
        self.classes_, self.p = np.array(classes), np.array(p, float)

    def predict_proba(self, X):
        return np.tile(self.p, (len(X), 1))


def test_outcome_rules():
    assert ie.outcome("OOK", "identified", "OOK") == "correct"
    assert ie.outcome("OOK", "identified", "2FSK") == "wrong"
    assert ie.outcome("WBFM", "identified", "Noise") == "wrong"             # the model's Noise class for a real signal
    assert ie.outcome("WBFM", "unknown", "Unknown") == "abstain"
    assert ie.outcome("GFSK", "refused", "Unknown") == "abstain"
    assert ie.outcome("DSSS", "rule", "Noise-like wideband") == "family"
    assert ie.outcome("DSSS", "identified", "OFDM") == "wrong"               # unsupported: any class name is wrong
    assert ie.outcome("OOK", "rule", "Noise-like wideband") == "wrong"
    assert ie.outcome("Noise", "no_signal", None) == "correct"
    assert ie.outcome("Noise", "identified", "Noise") == "correct"
    assert ie.outcome("Noise", "identified", "OOK") == "wrong"


def _rows(n, snr_est):
    F = np.zeros((n, len(FEATURE_NAMES)), np.float32)
    F[:, FEATURE_NAMES.index("snr_est_db")] = snr_est
    return F


def test_status_and_decide_share_one_path():
    m = _Fixed(["A", "B"], [0.9, 0.1])
    r = sl.decide(m, _rows(5, 20.0))
    assert r.decision == "A" and sl.status_of(r) == "identified"
    r = sl.decide(m, _rows(5, -10.0))                                       # no valid window: the Noise rule
    assert r.decision == sl.NOISE and sl.status_of(r) == "no_signal"
    r = sl.decide(_Fixed(["Noise", "B"], [0.9, 0.1]), _rows(5, 20.0))        # the model's Noise class: a named class
    assert r.decision == "Noise" and sl.status_of(r) == "identified"
    r = sl.decide(_Fixed(["A", "B"], [0.5, 0.5]), _rows(5, 20.0))
    assert sl.status_of(r) == "unknown"


def test_synthetic_pseudo_signals(tmp_path):
    rows = []
    for g, label in enumerate(["A", "A", "GMSK"]):
        for k in range(4):
            d = {c: 0.0 for c in FEATURE_NAMES}
            d.update(snr_est_db=20.0, label=label, group=f"g{g}", split="val", snr_db=5.0 if k == 0 else 15.0)
            rows.append(d)
    syn = tmp_path / "syn"
    syn.mkdir()
    pd.DataFrame(rows).to_csv(syn / "features.csv", index=False)
    frozen, opened = _Fixed(["A", "GMSK"], [0.2, 0.8]), _Fixed(["A"], [1.0])
    df = ie.run_synthetic(frozen, opened, syn)
    fz, op = df[df["model"] == "frozen"], df[df["model"] == "open"]
    assert len(fz) == 3 and set(fz["outcome"]) == {"wrong", "correct"}       # always "GMSK": A groups wrong
    s = ie.summarize_synthetic(df)
    assert s["open_unseen"]["n"] == 1 and s["open_unseen"]["named_a_class"] == 1   # held-out GMSK named "A"
    assert ie.run_synthetic(frozen, opened, syn, min_snr=10.0)["n"].max() == 3     # the 5 dB window left out
