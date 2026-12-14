"""Step 3 of the refined roadmap: distance check (tayf.ml.ood) and modulation-family level
(signal_level.guard), on made-up features with known answers."""
import numpy as np
import pandas as pd

import tayf  # noqa: F401
from tayf.ml import inspector_eval as ie
from tayf.ml import ood
from tayf.ml import signal_level as sl
from tayf.ml.features import FEATURE_NAMES
from tayf.ml.labels import MOD_CLASSES, MOD_FAMILIES, mod_family
from tayf.ml.train import CLASSIFIER_FEATURES


class _Fixed:
    def __init__(self, classes, p):
        self.classes_, self.p = np.array(classes), np.array(p, float)

    def predict_proba(self, X):
        return np.tile(self.p, (len(X), 1))


def _rows(n, centre=0.0, spread=1.0, seed=0):
    rng = np.random.default_rng(seed)
    F = np.zeros((n, len(FEATURE_NAMES)), np.float32)
    for f in CLASSIFIER_FEATURES:
        F[:, FEATURE_NAMES.index(f)] = centre + spread * rng.standard_normal(n)
    F[:, FEATURE_NAMES.index("snr_est_db")] = 20.0          # valid windows
    return F


def _table(classes_centres, groups=30, per=20):
    rows = []
    for c, mu in classes_centres.items():
        F = _rows(groups * per, mu, seed=hash(c) % 1000)
        for i, r in enumerate(F):
            d = dict(zip(FEATURE_NAMES, map(float, r)))
            d.update(label=c, group=f"{c}-{i // per}", split="train")
            rows.append(d)
    return pd.DataFrame(rows)


def test_every_class_has_one_family():
    for c in MOD_CLASSES:
        assert mod_family(c) is not None
    flat = [m for ms in MOD_FAMILIES.values() for m in ms]
    assert len(flat) == len(set(flat))
    assert mod_family("GMSK") == "FSK" and mod_family("16QAM") == "PSK/QAM" and mod_family("Unknown") is None


def test_distance_check_vetoes_unlike_signals():
    g = ood.fit(_table({"QPSK": 0.0, "OOK": 8.0}))
    assert 0 < g.thr[g.classes.index("QPSK")] < 1                   # own train groups lie nearer QPSK than OOK
    like, unlike = _rows(20, 0.0, seed=7), _rows(20, 6.0, seed=8)   # unlike: nearer OOK, though "QPSK" is voted
    assert g.check(like[:, :], "QPSK")["ok"]
    assert not g.check(unlike, "QPSK")["ok"]
    m = _Fixed(["OOK", "QPSK"], [0.05, 0.95])
    assert sl.decide(m, like, ood=g).decision == "QPSK"
    r = sl.decide(m, unlike, ood=g)
    assert r.decision == sl.UNKNOWN and sl.status_of(r) == "unknown" and "unlike the trained QPSK" in r.basis
    assert r.ood["ok"] is False


def test_family_answer_when_siblings_split_the_vote():
    m = _Fixed(["QPSK", "16QAM", "OOK"], [0.45, 0.45, 0.10])     # no class reaches 0.6, the family does
    r = sl.decide(m, _rows(10))
    assert r.decision == "PSK/QAM family" and sl.status_of(r) == "family" and r.level == "family"
    assert abs(r.family_conf - 0.9) < 1e-6
    m = _Fixed(["QPSK", "16QAM", "OOK"], [0.35, 0.25, 0.40])     # family below 0.6: still Unknown
    assert sl.status_of(sl.decide(m, _rows(10))) == "unknown"
    m = _Fixed(["OOK", "QPSK"], [0.5, 0.5])                      # a one-class family never answers
    assert sl.status_of(sl.decide(m, _rows(10))) == "unknown"


def test_family_needs_a_member_like_the_signal():
    g = ood.fit(_table({"QPSK": 0.0, "16QAM": 0.5, "OOK": 8.0}))
    m = _Fixed(["16QAM", "OOK", "QPSK"], [0.45, 0.10, 0.45])
    assert sl.decide(m, _rows(20, 0.2), ood=g).decision == "PSK/QAM family"
    r = sl.decide(m, _rows(20, 6.0), ood=g)                       # nearer OOK than either member: Unknown
    assert r.decision == sl.UNKNOWN and "too: unlike" in r.basis


def test_family_outcomes():
    assert ie.outcome("GMSK", "family", "FSK family") == "family"
    assert ie.outcome("NBFM", "family", "FSK family") == "wrong"
    assert ie.outcome("Noise", "family", "FM family") == "wrong"
