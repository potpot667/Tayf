"""Experiment 13 (the candidate): the carrier floor, TorchSig's place on our air, and the vote stays production's."""
import numpy as np
import pandas as pd
import pytest

import tayf  # noqa: F401
from tayf.ml import candidate as k, signal_level as sl


def test_floor_needs_a_carrier_and_a_narrow_width():
    assert k.floor(300., .9, 1e6) == k.FLOOR_HZ and k.floor(300., .1, 1e6) == 300. and k.floor(2e4, .9, 1e6) == 2e4 and k.floor(300., .9, 16e3) == 4e3


@pytest.mark.parametrize("obw_scale,slower", [(1., False), (400., True)])
def test_torchsig_is_slowed_only_when_too_wide(tmp_path, monkeypatch, obw_scale, slower):
    """A signal that is mostly carrier reads a few Hz wide and must keep its rate."""
    fs, n = 3e4 * obw_scale, 65536; t = np.arange(n) / fs; m = np.sin(2 * np.pi * fs / 30 * t)
    x = (np.exp(2j * np.pi * 3 * np.cumsum(m) / 30) if slower else 1 + .1 * m).astype(np.complex64); np.save(tmp_path / "QPSK.npy", x[None]); pd.DataFrame([dict(i=0, key="QPSK", fs=fs, native="x")]).to_csv(tmp_path / "QPSK.csv", index=False)
    monkeypatch.setattr(k, "TS", tmp_path); q = k.torchsig_transmission("QPSK", 1)
    assert np.isfinite(q["x"]).all() and (q["fs"] < fs if slower else q["fs"] == fs) and q["obw"] <= 1.1 * k.wf.MAX_OBW


def test_answers_without_repairs_equal_the_production_vote():
    p = k.OUT / "steps" / "V2d_22_0.pkl"
    if not p.exists(): pytest.skip("experiment data not on this machine")
    import joblib
    J, t = joblib.load(p)["judge"], pd.read_csv(k.TAB / "real.csv"); t = t[t.id.isin(sorted(t.id.unique())[::7])]; a = J.answers(J.ready(t), limits="none").set_index("id").final
    for i, w in t.groupby("id"):
        assert a[i] == sl.decide(J.m, w[sl.FEATURE_NAMES].to_numpy(np.float32), list(k.F22), None, True).decision
