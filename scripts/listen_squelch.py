"""Loudness over time of the walkie-talkie recordings (. = silent, 0-9 = 6 dB steps from -54 dBFS), one sign per 50 ms."""
import glob, numpy as np, tayf
from tayf.core.sigmf_io import SigMFRecording
from tayf.dsp.audio import AudioDemod
for k in ("off", "tone", "short", "speech1", "speech2"):
    r = SigMFRecording.open(glob.glob(f"data/sessions/28-12-2026-home/recordings/*walkie-{k}.sigmf-meta")[0]); fs = r.settings.sample_rate_hz
    d = AudioDemod("NBFM", fs, 145.525e6 - r.frequency_at(0)); n = int(fs * .05)
    a = np.concatenate([d.process(r.read(p, n).samples) for p in range(0, r.n_samples, n)]); a = a[:len(a) // 2400 * 2400].reshape(-1, 2400)
    v = 20 * np.log10(np.sqrt((a ** 2).mean(1)) + 1e-9); print(k, f"clipped {np.mean(abs(a) >= 1):.1e}\n" + "".join("." if q < -80 else str(int(min(9, max(0, (q + 54) / 6)))) for q in v))
