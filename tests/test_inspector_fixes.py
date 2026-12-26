"""The Inspector fixes of 2026-12-25 (notebook 05, section 22): each flaw is gone, and what was right stays the same."""
import json

import numpy as np
import pytest

import tayf  # noqa: F401
from tayf.dsp import inspect_eval as ie
from tayf.dsp.inspect import LEGACY, Fixes, inspect

FS, F = 2e6, 3e5


def look(signals, width, dur=.3, fixes=Fixes(), seed=0, f=F, fs=FS):
    return inspect(ie.scene(fs, dur, signals, seed)[0], fs, f, width, fixes=fixes)


# ------------------------------------------------------------------ 1. activity first
@pytest.mark.parametrize("n,ms,snr", [(1, 2, 12), (1, 10, 40), (8, 10, 20), (8, .5, 30)])
def test_bursts_are_found_timed_and_measured_while_on(n, ms, snr):
    on = ie.pulses(ms / 1e3, .48 / n - ms / 1e3, .5)[:n]
    r = look([dict(kind="gfsk", f=F, snr=snr, rs=1e5, on=on)], 1.5e5, .5)
    assert r.signal_found and r.bursts.count == n
    assert r.bursts.length_ms["median"] == pytest.approx(ms, rel=.08)
    assert r.snr_db == pytest.approx(snr, abs=1.5)
    assert r.on_share == pytest.approx(n * ms / 500, rel=.1)
    assert r.snr_avg_db < r.snr_db - 5                    # the average over the silences is still reported


def test_old_inspector_misses_that_burst():
    on = [[.1, .102]]
    assert not look([dict(kind="gfsk", f=F, snr=12, rs=1e5, on=on)], 1.5e5, .5, LEGACY).signal_found


@pytest.mark.parametrize("kind,p", [("fm", {}), ("qpsk", dict(rs=5e4)), ("gfsk", dict(rs=1e5)), ("ofdm", dict(bw=2e5))])
def test_steady_signals_measure_as_before(kind, p):
    for snr in (8, 20):
        a, b = (look([dict(kind=kind, f=F, snr=snr, **p)], 2e5, fixes=x) for x in (LEGACY, Fixes()))
        assert b.bursts.continuous and b.on_share == 1
        for k in ("f_center_hz", "obw_hz", "bw26_hz", "power_dbfs", "noise_dbfs_hz", "snr_db"):
            assert getattr(a, k) == getattr(b, k), k


def test_a_steady_signal_under_6_db_is_not_promoted_by_its_loud_moments():
    for kind, p in (("gfsk", dict(rs=1e5)), ("qpsk", dict(rs=5e4)), ("ofdm", dict(bw=2e5))):
        assert not look([dict(kind=kind, f=F, snr=4, **p)], 1.5e5).signal_found


@pytest.mark.parametrize("width", [1e4, 1e5, 5e5])
def test_noise_alone_stays_nothing(width):
    for seed in range(6):
        r = look([], width, seed=seed)
        assert not r.signal_found and r.width_warning is None


def test_fast_on_off_keying_is_not_continuous():
    r = look([dict(kind="ook", f=F, snr=20, rs=1e4)], 1.5e5)
    assert not r.bursts.continuous and any(h["value"].startswith("on/off") for h in r.hints)


def test_fsk_packets_are_not_on_off_keying():
    r = look([dict(kind="2fsk", f=F, snr=25, rs=2e4, h=2., on=ie.pulses(.02, .03, .5))], 1e5, .5)
    assert r.bursts.count == 10 and not any(h["value"].startswith("on/off") for h in r.hints)


# ------------------------------------------------------------------ 2. touching neighbours
@pytest.mark.parametrize("level", [0, 10, 30])
def test_touching_neighbour_is_cut_away(level):
    pair = [dict(kind="qpsk", f=F, snr=20, rs=5e4), dict(kind="qpsk", f=F + 70e3, snr=20 + level, rs=5e4)]
    r = look(pair, 8e4)
    assert r.f_center_hz == pytest.approx(F, abs=1e3) and r.obw_hz == pytest.approx(5.84e4, rel=.03)
    assert (r.neighbour_hz is not None) == (level > 0)
    if level:
        assert r.neighbour_hz == pytest.approx(F + 70e3, abs=25e3)
        assert abs(look(pair, 8e4, fixes=LEGACY).f_center_hz - F) > 2e4


def test_buried_under_a_stronger_neighbour_is_said():
    r = look([dict(kind="qpsk", f=F, snr=20, rs=5e4), dict(kind="qpsk", f=F + 54e3, snr=40, rs=5e4)], 8e4)
    assert r.neighbour_hz is not None and "stronger neighbour" in r.width_warning and not r.hints


def test_the_two_tones_of_fsk_are_not_split():
    for width in (3.4e4, 6.8e4, 1.4e5):
        a, b = (look([dict(kind="2fsk", f=F, snr=25, rs=2e4, h=2.)], width, fixes=x) for x in (LEGACY, Fixes()))
        assert a.obw_hz == b.obw_hz and b.neighbour_hz is None


# ------------------------------------------------------------------ 3. too narrow
@pytest.mark.parametrize("kind,p,obw", [("fm", {}, 1.5e5), ("qpsk", dict(rs=1e5), 1.17e5), ("ofdm", dict(bw=4e5), 4e5)])
def test_a_slice_of_a_wide_signal_is_not_nothing(kind, p, obw):
    r = look([dict(kind=kind, f=F, snr=25, **p)], obw / 8)
    assert r.signal_found or "wider signal" in r.width_warning
    if not r.signal_found:
        assert r.notes == [r.width_warning] and float(r.width_warning.split("about ")[1].split(" kHz")[0]) == pytest.approx(obw / 1e3, rel=.4)


# ------------------------------------------------------------------ 4. the -26 dB bandwidth
@pytest.mark.parametrize("snr,ok", [(10, False), (20, False), (30, True), (40, True)])
def test_bw26_is_flagged_when_it_lies_in_the_noise(snr, ok):
    r = look([dict(kind="qpsk", f=F, snr=snr, rs=5e4)], 9e4)
    assert r.bw26_reliable is ok and any("-26 dB" in n for n in r.notes) is not ok
    json.dumps(r.to_dict())


# ------------------------------------------------------------------ 5. symbol rates
def test_psk_rates_stay_and_fm_with_a_pilot_line_gets_none():
    r = look([dict(kind="qpsk", f=F, snr=20, rs=5e4)], 9e4)
    assert r.symbol_rate_hz == pytest.approx(5e4, rel=.01)
    # FM whose level swings at 38 kHz (what an uneven channel does to stereo FM)
    x, _ = ie.scene(FS, .3, [dict(kind="fm", f=F, snr=30)])
    x = x * (1 + .35 * np.cos(2 * np.pi * 38e3 * np.arange(len(x)) / FS)).astype(np.float32)
    a, b = (inspect(x, FS, F, 2e5, fixes=q) for q in (LEGACY, Fixes()))
    assert a.symbol_rate_hz is not None and b.symbol_rate_hz is None      # the old one reports the line or its double


def test_constant_envelope_is_seen_at_15_db():
    hint = lambda k, **p: [h["value"][:8] for h in look([dict(kind=k, f=F, snr=15, **p)], 2e5).hints if h["name"] == "Keying"]
    assert hint("fm") == ["constant"] and hint("gfsk", rs=1e5) == ["constant"] and hint("qpsk", rs=5e4) == []


# ------------------------------------------------------------------ found while testing the fixes
def test_shallow_am_is_still_am():
    r = look([dict(kind="am", f=F, snr=20, depth=.2, audio=1e3)], 6e3, .4)
    assert r.am_depth == pytest.approx(.2, abs=.03) and r.hints[0]["value"] == "AM-like"


@pytest.mark.parametrize("snr", [12, 25])
def test_short_pulses_are_not_stretched_or_merged(snr):
    on = ie.pulses(1e-4, 1e-4, .4)
    r = look([dict(kind="gfsk", f=F, snr=snr, rs=1e5, on=on)], 2e5, .4)
    assert r.bursts.count == pytest.approx(len(on), rel=.01) and r.bursts.length_ms["median"] == pytest.approx(.1, rel=.12)


def test_only_evenly_spaced_humps_are_the_lines_of_one_signal():
    from tayf.dsp.inspect import _is_comb
    f = np.arange(-5e4, 5e4, 100.0)
    humps = lambda centres: np.any([np.abs(f - c) < 500 for c in centres], axis=0)
    assert _is_comb(f, humps([-9e3, -6e3, -3e3, 0, 3e3, 6e3]))          # FM with a 3 kHz tone
    assert not _is_comb(f, humps([-2e4, -1.2e4, -1e4, 5e3, 3e4]))       # speech or music
    assert not _is_comb(f, humps([0, 2e4]))                             # two neighbours
