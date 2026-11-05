"""Synthetic AM (airband-like) through the Signal Inspector, against the known truth."""
import numpy as np
import pytest

from tayf.core.sigmf_io import SigMFRecording
from tayf.dsp.dc import remove_dc
from tayf.dsp.inspect import inspect
from tayf.synth import am_scene, am_truth, write_am

FS = 2e6
N = int(0.5 * FS)
T = np.arange(N) / FS


def noise(seed=0, power_db=-60.0):
    rng = np.random.default_rng(seed)
    return np.sqrt(10 ** (power_db / 10) / 2) * (rng.standard_normal(N) + 1j * rng.standard_normal(N))


def am(offset, carrier_db, depth, audio_hz):
    return 10 ** (carrier_db / 20) * (1 + depth * np.sin(2 * np.pi * audio_hz * T)) * np.exp(2j * np.pi * offset * T)


def test_am_recording_matches_the_truth(tmp_path):
    """The generated 5 s recording: 120.700 MHz carrier, 1 kHz tone, 60 % depth."""
    rec = SigMFRecording.open(write_am(tmp_path / "am"))
    scene, (sig,) = am_scene()
    truth = am_truth(sig)
    assert rec.duration_s == pytest.approx(5.0) and rec.settings.hardware == "synthetic"
    assert scene.center_freq_hz + sig["offset_hz"] == 120.7e6
    b = rec.read(int(2 * FS), int(1 * FS))                                 # 1 s from the middle
    r = inspect(remove_dc(b.samples), FS, sig["offset_hz"], 2e3, f_tuned_hz=b.center_freq_hz)
    assert r.f_center_hz == pytest.approx(120.7e6, abs=5)
    assert r.obw_hz == pytest.approx(truth["occupied_bw_hz"], rel=0.05)    # carrier + sidebands at +-1 kHz
    assert r.power_dbfs == pytest.approx(truth["total_dbfs"], abs=0.3)     # -39.3: carrier plus sidebands
    assert r.carrier_fraction == pytest.approx(10 ** ((truth["carrier_dbfs"] - truth["total_dbfs"]) / 10), abs=0.03)
    assert r.am_depth == pytest.approx(0.6, abs=0.03) and r.am_audio_hz == pytest.approx(1000, abs=2)
    assert r.bursts.continuous
    assert r.symbol_rate_hz is None and r.views["constellation"] is None   # the 1 kHz is audio, not symbols
    assert np.std(r.views["time"]["inst_freq"]["hz"]) < 0.5 * truth["audio_hz"]    # no frequency modulation
    assert not any("Other signals" in n for n in r.notes)                  # sidebands are not neighbours


@pytest.mark.parametrize("depth,carrier_db", [(0.3, -30), (0.9, -30), (0.6, -45)])
def test_am_depth_at_other_depths_and_snr(depth, carrier_db):
    x = noise() + am(-250e3, carrier_db, depth, 2.5e3)
    r = inspect(x, FS, -250e3, 5e3)
    assert r.am_depth == pytest.approx(depth, abs=0.05)
    assert r.am_audio_hz == pytest.approx(2.5e3, abs=5)
    assert r.symbol_rate_hz is None


def test_fm_tone_and_qpsk_are_not_am():
    fm = noise() + 10 ** (-25 / 20) * np.exp(1j * 5 * np.sin(2 * np.pi * 3e3 * T)) * np.exp(2j * np.pi * 1e5 * T)
    assert inspect(fm, FS, 1e5, 40e3).am_depth is None                    # constant envelope
    tone = noise() + 10 ** (-30 / 20) * np.exp(2j * np.pi * 3e5 * T)
    assert inspect(tone, FS, 3e5, 2e3).am_depth is None                   # carrier, but no envelope swing
    rng = np.random.default_rng(1)
    sym = np.exp(1j * (np.pi / 4 + np.pi / 2 * rng.integers(0, 4, N // 40 + 1)))
    q = np.repeat(sym, 40)[:N]
    q = np.convolve(q, np.hanning(41) / np.hanning(41).sum(), mode="same")
    r = inspect(noise() + 10 ** (-25 / 20) * q, FS, 0, 80e3)
    assert r.am_depth is None and r.carrier_fraction < 0.1                # no carrier line
