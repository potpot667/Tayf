"""The decision audit of notebook 07 must show exactly what production does."""
import numpy as np
import pandas as pd
import pytest
import tayf  # noqa: F401
from tayf.ml import decision_eval as de
from tayf.ml import signal_level as sl
from tayf.ml.features import FEATURE_NAMES
from tayf.ml.ood import MODELS_DIR
from tayf.ml.synth import make_example
from tayf.ml.train import CLASSIFIER_FEATURES

needs_model = pytest.mark.skipif(not (MODELS_DIR / f"{de.MODEL}.joblib").exists(), reason="frozen model not on this PC")


def _windows(label, n=6):
    out = []
    for s in range(n):
        x, m = make_example(label, np.random.default_rng(s))
        out.append(sl.window_features([x], m["fs_hz"])[0])
    return np.asarray(out, np.float32)


@needs_model
def test_trees_by_hand_give_the_models_scores():
    m, F = de.model(), _windows("WBFM", 2)
    X = F[:, [FEATURE_NAMES.index(c) for c in CLASSIFIER_FEATURES]]
    z = de.margins(X, m=m)
    assert np.allclose(de.softmax(z), m.predict_proba(X), atol=1e-6)
    start = [z[i] - de.leaf_values(X[i], m).sum(0) for i in range(2)]
    assert np.allclose(start[0], start[1], atol=1e-4)                  # what is left is the fixed start value
    assert np.allclose(de.contributions(X, m).sum(2), z, atol=1e-3)


@needs_model
@pytest.mark.parametrize("label", ["WBFM", "AM", "QPSK", "Noise"])
def test_trace_explains_the_production_answer(label):
    m, g, F = de.model(), de.guard(), _windows(label)
    t, r = de.trace(F, m, g, label), sl.decide(m, F, ood=g)
    assert t["final"] == r.decision and t["status"] == sl.status_of(r)
    named = t["status"] == "identified" and t["n_valid"] > 0
    assert named == (t["stopped_by"] == "nothing")                     # a class is named exactly when no check fails


def test_both_votes_and_counting():
    P = np.array([[.9, .1, 0], [.2, .45, .35], [.2, .45, .35]])
    v = de.pooled(P, ["A", "B", "C"])
    assert (v["mean_top"], v["major_top"]) == ("A", "B") and v["major_share"] == pytest.approx(2 / 3) and v["mean_agreement"] == pytest.approx(1 / 3)
    assert de.pooled(np.array([[.9, .1], [.4, .6]]), ["A", "B"])["major_top"] == "A"         # a tie goes to the higher average
    a, b = de.CHECKS[1], de.CHECKS[3]
    k = de.check_table(pd.DataFrame({"n_valid": 5, "fails": [f"{a}|{b}", b, np.nan], "top_right": [True, False, True]}))
    assert k.loc[a, ("right blocked", "first")] == 1 and k.loc[b, ("right blocked", "first")] == 0 and k.loc[b, ("right blocked", "alone")] == 1
    assert k.loc[b, ("wrong prevented", "only")] == 1 and k["right blocked"]["first"].sum() + k["wrong prevented"]["first"].sum() == 2
