"""Wideband signals (Wi-Fi-like OFDM): detection as one signal, whole-span inspection,
packet-level activity, honest warnings when only part of the signal is seen."""
import numpy as np
import pytest

from tayf.core.models import IQBlock, utc_now
from tayf.dsp.detect import DetectorConfig, detect
from tayf.dsp.dc import remove_dc
from tayf.dsp.inspect import inspect
from tayf.dsp.spectrum import spectrum_frame
from tayf.synth import wifi_scene

FS, FC = 20e6, 2447e6


@pytest.fixture(scope="module")
def wifi():
    x, mask, packets = wifi_scene(0.0, -25, -45, FS, 0.25, seed=5)
    return x, mask, packets


def frame_of(x, start=int(0.02 * FS), n=262144):
    return spectrum_frame(IQBlock(x[start:start + n], FS, FC, utc_now(), 0), 2048)


def test_ofdm_is_one_detection_not_many_peaks(wifi):
    x, _, _ = wifi
    dets, info = detect(frame_of(x), DetectorConfig())
    assert len(dets) == 1
    d = dets[0]
    assert d.wide and not d.at_edge
    assert d.bandwidth_hz == pytest.approx(16.6e6, rel=0.05) and abs(d.f_center_hz - FC) < 200e3
    assert info["floor_dbfs"] < -70                          # the floor is the noise, not the signal's top


def test_ofdm_with_the_lo_dc_gap_inside_is_still_one(wifi):
    x, _, _ = wifi
    dets, _ = detect(frame_of(remove_dc(x + 0.02)), DetectorConfig(), lo_hz=FC)
    assert len(dets) == 1 and dets[0].bandwidth_hz > 15e6


def test_ofdm_running_past_the_span_edge_is_flagged():
    x, _, _ = wifi_scene(-3e6, -25, -45, FS, 0.05, seed=6)
    dets, _ = detect(frame_of(x, start=0), DetectorConfig())
    main = max(dets, key=lambda d: d.bandwidth_hz)
    assert main.wide and main.at_edge and main.bandwidth_hz > 14e6


def test_full_span_inspection_of_ofdm(wifi):
    x, mask, packets = wifi
    r = inspect(x, FS, 0.0, 20e6, FC)
    assert r.signal_found and r.bw_confidence == "good" and not r.span_warning and not r.width_warning
    assert r.obw_hz == pytest.approx(16.4e6, rel=0.04)
    assert r.noise_like and [h["value"] for h in r.hints] == ["noise-like wideband (OFDM-like)"]
    assert r.symbol_rate_hz is None and r.constellation_order is None and r.views["constellation"] is None
    b = r.bursts                                             # packets, not thousands of pulses
    lengths = np.array([e - s for s, e in packets]) * 1e3
    full = [p for p in packets if p[0] > 0 and p[1] < len(x) / FS]
    assert b.unit == "packet" and abs(b.count - len(full)) <= 2 and b.packets == 0
    assert b.length_ms["median"] == pytest.approx(np.median(lengths), rel=0.05)
    assert b.duty == pytest.approx(mask.mean(), abs=0.02)


def test_too_narrow_a_width_warns_and_gives_no_hints(wifi):
    x, _, _ = wifi
    r = inspect(x, FS, 0.0, 2e6, FC)
    assert r.width_warning and r.bw_confidence == "lower bound" and r.hints == []


def test_signal_past_the_span_edge_warns():
    x, _, _ = wifi_scene(-3e6, -25, -45, FS, 0.15, seed=7)
    r = inspect(x, FS, -3e6, 20e6, FC)
    assert r.span_warning and r.bw_confidence == "lower bound" and r.hints == []
    assert r.obw_hz < 15e6                                   # only the visible part


def test_narrowband_signals_are_not_called_noise_like():
    n = int(0.2 * 2e6)
    t = np.arange(n) / 2e6
    rng = np.random.default_rng(0)
    noise = np.sqrt(1e-6 / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    fm = 10 ** (-25 / 20) * np.exp(1j * 75e3 / 3e3 * np.sin(2 * np.pi * 3e3 * t))
    assert not inspect(noise + fm, 2e6, 0.0, 200e3).noise_like       # constant envelope
    tone = 10 ** (-30 / 20) * np.exp(2j * np.pi * 1e3 * t)
    assert not inspect(noise + tone, 2e6, 1e3, 2e3).noise_like       # a carrier


def test_weak_wideband_signal_does_not_count_noise_spikes():
    """A weak OFDM channel (about 5 dB SNR): its envelope only crosses the threshold in
    noise-length spikes. That must not be reported as thousands of pulses."""
    x, _, _ = wifi_scene(0.0, -44, -45, FS, 0.2, seed=8)
    r = inspect(x, FS, 0.0, 20e6, FC)
    b = r.bursts
    assert b.count < 200
    if r.signal_found and b.count == 0 and not b.continuous:
        assert any("not measurable" in n for n in r.notes)
