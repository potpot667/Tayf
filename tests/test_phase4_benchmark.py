"""Phase 4 model benchmark helpers (notebook 07)."""
import numpy as np
import pandas as pd
import pytest

from tayf.ml.benchmark import CANDIDATES, ece, evaluate, open_set, split
from tayf.ml.train import CLASSIFIER_FEATURES


def _toy(n=200, seed=0):
    """Three separable 'classes' in feature space, a train/val split."""
    rng = np.random.default_rng(seed)
    rows = []
    for k, lab in enumerate(["AM", "QPSK", "GMSK"]):
        for i in range(n):
            f = rng.normal(k * 3.0, 1.0, len(CLASSIFIER_FEATURES))
            rows.append({"label": lab, "split": "val" if i % 4 == 0 else "train", "snr_db": 20.0, **dict(zip(CLASSIFIER_FEATURES, f))})
    return pd.DataFrame(rows)


def test_test_split_is_refused_during_model_selection():
    with pytest.raises(ValueError):
        split(_toy(), "test")


@pytest.mark.parametrize("name", list(CANDIDATES))
def test_every_candidate_takes_and_returns_class_names(name):
    df = _toy()
    X, y, _ = split(df, "train")
    m = CANDIDATES[name][0](CANDIDATES[name][1][0]).fit(X, y)
    Xv, yv, _ = split(df, "val")
    r = evaluate(m, Xv, yv)
    assert set(m.classes_) == {"AM", "QPSK", "GMSK"} and r["acc"] > 0.9
    assert np.allclose(m.predict_proba(Xv).sum(1), 1, atol=1e-6)


def test_ece_is_zero_when_confidence_matches_accuracy():
    conf = np.r_[np.full(100, 0.8), np.full(100, 0.5)]
    correct = np.r_[np.arange(100) < 80, np.arange(100) < 50]
    assert ece(conf, correct) < 1e-9
    assert ece(np.full(100, 0.99), np.arange(100) < 50) > 0.4      # overconfident


def test_open_set_holds_classes_out_of_training():
    o = open_set(_toy(), "Random Forest", {"max_features": "sqrt", "min_samples_leaf": 1}, held=["GMSK"])
    assert set(o["heldout_called"]["GMSK"]) <= {"AM", "QPSK"}      # it can only name known classes
    assert 0.0 <= o["auroc"] <= 1.0 and len(o["conf_heldout"]) == 50
