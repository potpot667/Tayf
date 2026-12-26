"""The Inspector's validation code (notebook 05): its truth must be right, or its verdicts mean nothing."""
import numpy as np
import pytest

import tayf  # noqa: F401
from tayf.dsp import inspect_eval as ie


def test_scene_levels_and_bandwidth():
    x, (t,) = ie.scene(2e6, .2, [dict(kind="qpsk", f=3e5, snr=20, rs=5e4)], seed=1)
    noise, _ = ie.scene(2e6, .2, [], seed=1)
    assert 10 * np.log10(np.mean(np.abs(noise) ** 2) / 2e6) == pytest.approx(ie.N0_DB, abs=.1)
    assert t["snr_on"] == pytest.approx(20, abs=1e-6)
    assert t["obw"] == pytest.approx(5e4 * 1.17, rel=.03)          # root-raised cosine, roll-off 0.35
    assert t["centroid"] == pytest.approx(3e5, abs=500)
    assert 10 * np.log10(np.mean(np.abs(x - noise) ** 2)) == pytest.approx(t["p_avg_db"], abs=.05)


def test_keyed_edges_are_half_power():
    a = ie.keyed([[.01, .03]], 100_000, 1e6) ** 2
    on = np.flatnonzero(a >= .5)
    assert on[0] / 1e6 == pytest.approx(.01, abs=2e-6) and on[-1] / 1e6 == pytest.approx(.03, abs=2e-6)
    assert a.sum() / 1e6 == pytest.approx(.02, rel=1e-3)


@pytest.mark.parametrize("kind", ["tone", "am", "fm", "nbfm", "ook", "2fsk", "4fsk", "gfsk", "gmsk", "bpsk", "qpsk", "8psk", "16qam", "ofdm", "flat"])
def test_every_kind_has_unit_power_shape(kind):
    w, fl = ie.wave(kind, 2e6, 200_000, np.random.default_rng(0))
    assert len(w) / fl == pytest.approx(.1, rel=1e-3) and np.isfinite(w).all()
    if ie.FAMILY.get(kind) in ("constant envelope", "carrier"):
        assert np.abs(w).std() < 1e-3


def test_channel_cut_is_transparent():
    e = ie.channel_error(2e6, 400_000, 3e5, 1e5, rs=5e4)
    assert e["lag"] == 0 and abs(e["gain_db"]) < .01 and e["evm_db"] < -50


def test_trial_two_pass_times_a_single_burst():
    x, (t,) = ie.scene(2e6, .3, [dict(kind="gfsk", f=3e5, snr=20, rs=1e5, on=[[.1, .11]])])
    q = ie.two_pass(x, 2e6, 3e5, 1.5 * t["obw"])
    assert q["found"] and q["count"] == 1 and q["len"] == pytest.approx(10, rel=.02) and q["snr"] == pytest.approx(20, abs=.5)
