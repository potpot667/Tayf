"""Turn a signal of a recording into a sound file: listen_file.py <rec.sigmf-meta> <MHz> <WBFM|NBFM|AM> <out.wav> [start s] [seconds]"""
import sys, numpy as np, tayf
from scipy.io import wavfile
from tayf.core.sigmf_io import SigMFRecording
from tayf.dsp.audio import AudioDemod, FS_AUDIO
r = SigMFRecording.open(sys.argv[1]); f = float(sys.argv[2]) * 1e6; t0, T = (float(v) for v in (sys.argv[5:] + ["0", "8"][len(sys.argv) - 5:]))
fs = r.settings.sample_rate_hz; d = AudioDemod(sys.argv[3], fs, f - r.frequency_at(0)); out = []; snr = []; op = []
n = int(fs * .05)
for p in range(int(t0 * fs), min(r.n_samples, int((t0 + T) * fs)), n):
    out.append(d.process(r.read(p, n).samples)); snr.append(d.snr_db); op.append(d.open)
a = np.concatenate(out); wavfile.write(sys.argv[4], FS_AUDIO, (a * 32767).astype(np.int16))
P = np.abs(np.fft.rfft(a * np.hanning(len(a)))) ** 2; fr = np.fft.rfftfreq(len(a), 1 / FS_AUDIO)
print(f"{f/1e6:.3f} {sys.argv[3]} {len(a)/FS_AUDIO:.1f}s snr {np.median(snr):.1f} dB open {np.mean(op):.0%} rms {np.sqrt((a**2).mean()):.3f} peak {abs(a).max():.2f} clip {np.mean(abs(a)>=1):.1e} strongest tone {fr[P.argmax()]:.0f} Hz")
