"""Synthetic test scene with known signals, written as a SigMF recording.

Because every signal's frequency, bandwidth and power is known exactly, the scene
is the ground truth for checking the spectrum now and the detector later.
The truth is stored as SigMF annotations in the meta file.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .core.models import ReceiverSettings, utc_now
from .core.sigmf_io import write_recording


def db_to_amp(power_dbfs: float) -> float:
    return 10 ** (power_dbfs / 20)


@dataclass
class Scene:
    sample_rate_hz: float = 2e6
    center_freq_hz: float = 100e6
    duration_s: float = 5.0
    noise_dbfs: float = -30.0           # total noise power across the whole span
    seed: int = 1


def default_signals(scene: Scene) -> list[dict]:
    """The signals in the default scene: offset from center, power, bandwidth."""
    return [
        # Tone 20 dB BELOW the total noise power: invisible in the time domain,
        # clearly visible in the spectrum thanks to FFT processing gain.
        {"label": "Tone", "offset_hz": 300e3, "power_dbfs": -50.0, "bw_hz": 0.0},
        # Broadcast-FM-like: 75 kHz deviation, about 200 kHz occupied (Carson's rule).
        {"label": "WBFM", "offset_hz": -400e3, "power_dbfs": -35.0, "bw_hz": 200e3,
         "deviation_hz": 75e3},
        # On-off keyed bursts (key-fob-like): 0.2 s long, once per second.
        {"label": "OOK", "offset_hz": 650e3, "power_dbfs": -40.0, "bw_hz": 10e3,
         "bit_rate": 2e3, "burst_s": 0.2, "period_s": 1.0},
    ]


def am_scene() -> tuple[Scene, list[dict]]:
    """Airband-like AM test: a carrier at 120.700 MHz, one 1 kHz audio tone, 60 %
    modulation depth, 5 s. The span is tuned 200 kHz below the carrier, as Tayf's
    offset tuning would do live, so the carrier is away from the DC spike."""
    scene = Scene(sample_rate_hz=2e6, center_freq_hz=120.5e6, duration_s=5.0, noise_dbfs=-30.0, seed=2)
    return scene, [{"label": "AM", "offset_hz": 200e3, "power_dbfs": -40.0, "bw_hz": 2e3,
                    "audio_hz": 1e3, "depth": 0.6}]


def am_truth(sig: dict) -> dict:
    """What an ideal measurement of an AM signal (one audio tone) gives.
    Power: carrier P plus two sidebands of P (m/2)^2 each -> P (1 + m^2 / 2)."""
    m, p = sig["depth"], sig["power_dbfs"]
    return {"carrier_dbfs": p, "total_dbfs": p + 10 * np.log10(1 + m ** 2 / 2),
            "sideband_dbc": 20 * np.log10(m / 2), "occupied_bw_hz": 2 * sig["audio_hz"],
            "depth": m, "audio_hz": sig["audio_hz"]}


def generate(scene: Scene, signals: list[dict], chunk_s: float = 0.25):
    """Yield complex64 chunks of the scene, keeping every signal phase-continuous."""
    rng = np.random.default_rng(scene.seed)
    fs = scene.sample_rate_hz
    n_total = int(scene.duration_s * fs)
    n_chunk = int(chunk_s * fs)
    noise_std = np.sqrt(db_to_amp(scene.noise_dbfs) ** 2 / 2)
    fm_phase = 0.0
    # Slowly varying "audio": a few tones, normalised to +-1.
    audio_tones = [(1.0e3, 0.5), (2.7e3, 0.3), (400.0, 0.2)]
    ook_bits = rng.integers(0, 2, size=10_000)

    for start in range(0, n_total, n_chunk):
        n = min(n_chunk, n_total - start)
        t = (start + np.arange(n)) / fs
        x = noise_std * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        for sig in signals:
            a = db_to_amp(sig["power_dbfs"])
            carrier = np.exp(2j * np.pi * sig["offset_hz"] * t)
            if sig["label"] == "Tone":
                x += a * carrier
            elif sig["label"] == "WBFM":
                audio = sum(w * np.sin(2 * np.pi * f * t) for f, w in audio_tones)
                inst = 2 * np.pi * sig["deviation_hz"] * audio / fs
                phase = fm_phase + np.cumsum(inst)
                fm_phase = phase[-1]
                x += a * carrier * np.exp(1j * phase)
            elif sig["label"] == "AM":
                # power_dbfs is the carrier's power; the envelope swings by +-depth
                x += a * carrier * (1 + sig["depth"] * np.sin(2 * np.pi * sig["audio_hz"] * t))
            elif sig["label"] == "OOK":
                in_burst = (t % sig["period_s"]) < sig["burst_s"]
                bit = ook_bits[(t * sig["bit_rate"]).astype(int) % len(ook_bits)]
                x += a * carrier * (in_burst & (bit == 1))
        yield x.astype(np.complex64)


def annotations(scene: Scene, signals: list[dict]) -> list[dict]:
    fc, fs = scene.center_freq_hz, scene.sample_rate_hz
    out = []
    for sig in signals:
        half = max(sig["bw_hz"], 1.0) / 2
        out.append({
            "core:sample_start": 0,
            "core:sample_count": int(scene.duration_s * fs),
            "core:freq_lower_edge": fc + sig["offset_hz"] - half,
            "core:freq_upper_edge": fc + sig["offset_hz"] + half,
            "core:label": sig["label"],
            "core:comment": f"truth: {sig['power_dbfs']} dBFS" + (
                f" carrier, {sig['depth']:.0%} depth, {sig['audio_hz']:.0f} Hz tone" if sig["label"] == "AM" else ""),
            "core:generator": "tayf.synth",
        })
    return out


def write_scene(path: str | Path, scene: Scene | None = None, datatype: str = "ci8") -> Path:
    scene = scene or Scene()
    signals = default_signals(scene)
    settings = ReceiverSettings(scene.center_freq_hz, scene.sample_rate_hz,
                                hardware="synthetic")
    return write_recording(path, generate(scene, signals), settings, datatype, utc_now(),
                           description="Synthetic scene: tone, WBFM, OOK bursts in noise",
                           annotations=annotations(scene, signals))


def write_am(path: str | Path, datatype: str = "ci8") -> Path:
    scene, signals = am_scene()
    settings = ReceiverSettings(scene.center_freq_hz, scene.sample_rate_hz, hardware="synthetic")
    return write_recording(path, generate(scene, signals), settings, datatype, utc_now(),
                           description="Synthetic AM: 120.700 MHz carrier, 1 kHz tone, 60 % depth, in noise",
                           annotations=annotations(scene, signals))


# ---------------------------------------------------------------- Wi-Fi-like OFDM
def ofdm_packets(fs: float, duration_s: float, seed: int = 3, n_fft: int = 64, used: int = 26,
                 cp: int = 16, sym_rate_fs: float = 20e6, packet_ms=(0.1, 2.0), gap_ms=(0.2, 3.0)):
    """Wi-Fi-like OFDM bursts at baseband (802.11a/g numerology): 64-point FFT at 20 MS/s,
    subcarriers -26..26 without DC (52 used, 312.5 kHz apart, ~16.6 MHz occupied), 16-sample
    cyclic prefix (4 us symbols), random QPSK data, packets of random length with random gaps.
    Returns (complex baseband at fs with unit power while on, on-mask, list of (start_s, end_s))."""
    rng = np.random.default_rng(seed)
    n_total = int(duration_s * fs)
    out = np.zeros(n_total, np.complex64)
    mask = np.zeros(n_total, bool)
    bins = np.r_[np.arange(1, used + 1), np.arange(n_fft - used, n_fft)]
    packets = []
    t = rng.uniform(*gap_ms) / 1e3
    while t < duration_s:
        n_sym = max(2, int(rng.uniform(*packet_ms) / 1e3 / ((n_fft + cp) / sym_rate_fs)))
        X = np.zeros((n_sym, n_fft), complex)
        X[:, bins] = (rng.choice([-1, 1], (n_sym, len(bins))) + 1j * rng.choice([-1, 1], (n_sym, len(bins)))) / np.sqrt(2)
        x = np.fft.ifft(X, axis=1) * np.sqrt(n_fft / len(bins)) * np.sqrt(n_fft)
        x = np.hstack([x[:, -cp:], x]).ravel()                      # cyclic prefix
        if fs != sym_rate_fs:                                       # to the recording's rate
            from fractions import Fraction
            from scipy import signal as sps
            fr = Fraction(fs / sym_rate_fs).limit_denominator(100)
            x = sps.resample_poly(x, fr.numerator, fr.denominator)
        a = int(t * fs)
        b = min(n_total, a + len(x))
        if a >= n_total:
            break
        out[a:b] = x[:b - a]
        mask[a:b] = True
        packets.append((a / fs, b / fs))
        t = b / fs + rng.uniform(*gap_ms) / 1e3
    return out, mask, packets


def wifi_scene(offset_hz: float = 0.0, power_dbfs: float = -25.0, noise_dbfs: float = -45.0,
               fs: float = 20e6, duration_s: float = 0.5, seed: int = 3):
    """A Wi-Fi-like channel (channel 8, 2447 MHz) in noise, as one array; for tests."""
    x, mask, packets = ofdm_packets(fs, duration_s, seed)
    n = len(x)
    t = np.arange(n) / fs
    rng = np.random.default_rng(seed + 1)
    noise = np.sqrt(10 ** (noise_dbfs / 10) / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    sig = db_to_amp(power_dbfs) * x * np.exp(2j * np.pi * offset_hz * t)
    return (noise + sig).astype(np.complex64), mask, packets


def write_wifi(path: str | Path, datatype: str = "ci8") -> Path:
    """1 s of Wi-Fi-like OFDM packets at 2447 MHz (channel 8), 20 MS/s, centred on the channel."""
    fs = 20e6
    x, mask, packets = wifi_scene(0.0, -22.0, -42.0, fs, 1.0)
    settings = ReceiverSettings(2447e6, fs, hardware="synthetic")
    ann = [{"core:sample_start": 0, "core:sample_count": len(x),
            "core:freq_lower_edge": 2447e6 - 8.3e6, "core:freq_upper_edge": 2447e6 + 8.3e6,
            "core:label": "OFDM", "core:generator": "tayf.synth",
            "core:comment": f"truth: Wi-Fi-like channel, 52 subcarriers, {len(packets)} packets, "
                            f"{100 * mask.mean():.0f} % airtime"}]
    return write_recording(path, x, settings, datatype, utc_now(),
                           description="Synthetic Wi-Fi-like OFDM packets at 2447 MHz (channel 8), 20 MS/s",
                           annotations=ann)
