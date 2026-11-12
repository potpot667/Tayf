"""Phase 4 step 4-5: shared feature extractor and the baseline classifier helpers."""
import numpy as np
import pandas as pd

from tayf.ml.features import FEATURE_NAMES, extract, extract_many
from tayf.ml.synth import make_example
from tayf.ml.train import evaluate, train_rf

CLEAN = {"tilt_db": 0.0, "linewidth_hz": 10.0, "spur": False, "spur_rel_db": 0.0, "compression": False, "compression_db": 1.0}


def test_features_are_finite_and_independent_of_level_and_oversampling():
    y, m = make_example("QPSK", np.random.default_rng(1), snr_db=20.0, imp=CLEAN)
    a = extract(y, m["fs_hz"])
    b = extract(1e-3 * y, m["fs_hz"])                         # level
    c = extract(y, 10 * m["fs_hz"])                           # sample rate unit/scale
    assert set(a) == set(FEATURE_NAMES) and all(np.isfinite(list(a.values())))
    for k in FEATURE_NAMES:
        assert np.isclose(a[k], b[k], rtol=1e-3, atol=1e-3), k
        assert np.isclose(a[k], c[k], rtol=1e-3, atol=1e-3), k


def test_features_tell_physical_differences():
    f = {lab: extract(*(lambda y, m: (y, m["fs_hz"]))(*make_example(lab, np.random.default_rng(3), snr_db=25.0, imp=CLEAN)))
         for lab in ["AM", "WBFM", "OOK", "2FSK", "QPSK", "OFDM", "Noise"]}
    assert f["AM"]["carrier_frac"] > 0.5 and f["QPSK"]["carrier_frac"] < 0.3
    assert f["WBFM"]["env_cv"] < 0.15 < f["OFDM"]["env_cv"]               # constant envelope vs not
    assert f["2FSK"]["if_bimodality"] > 0.6 > f["WBFM"]["if_bimodality"]   # two levels vs a sweep
    assert f["OOK"]["airtime"] < 0.9 and f["OOK"]["on_off_db"] > 10
    assert f["OFDM"]["spec_flatness"] > 0.8 and f["OFDM"]["papr_db"] > f["QPSK"]["papr_db"]
    assert f["Noise"]["snr_est_db"] <= -10                                  # no signal found


def test_parallel_and_serial_extraction_agree_and_rf_runs_on_group_split():
    rows, X = [], []
    for i, lab in enumerate(["AM", "QPSK", "2FSK"] * 30):
        y, m = make_example(lab, np.random.default_rng(i), snr_db=20.0, imp=CLEAN)
        X.append(y)
        rows.append({"label": lab, "split": "val" if i % 5 == 0 else "train", "snr_db": 20.0, "fs_hz": m["fs_hz"]})
    X = np.array(X)
    fs = [r["fs_hz"] for r in rows]
    F1 = extract_many(X[:10], fs[:10], workers=1)
    F2 = extract_many(X[:10], fs[:10], workers=2, chunk=4)
    assert np.allclose(F1, F2)
    df = pd.concat([pd.DataFrame(rows), pd.DataFrame(extract_many(X, fs, workers=1), columns=FEATURE_NAMES)], axis=1)
    r = evaluate(train_rf(df, n_estimators=50), df, "val")
    assert r["acc"] > 0.9 and r["cm"].sum() == (df["split"] == "val").sum()
