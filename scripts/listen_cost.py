"""How much of one CPU core listening needs, per sample rate and mode."""
import time, numpy as np, tayf
from tayf.dsp.audio import AudioDemod
for fs in (2e6, 10e6, 20e6):
    n = int(fs * .05); x = np.random.randint(-60, 60, 2 * n).astype(np.int8)
    for m in ("WBFM", "NBFM", "AM"):
        d = AudioDemod(m, fs, .1 * fs); d.process(x); t = time.perf_counter()
        for _ in range(40): d.process(x)
        print(f"{fs/1e6:4.0f} MS/s {m}: {(time.perf_counter()-t)/2*100:5.1f} %")
