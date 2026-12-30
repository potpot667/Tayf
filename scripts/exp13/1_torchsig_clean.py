"""Clean TorchSig transmissions for the mixed training set (no noise, no receiver: tayf.ml.candidate puts them on Tayf's own air). Run with the tayf-torchsig Python.

    python scripts/exp13/1_torchsig_clean.py 1000 12        # per class, processes; one file per class, finished classes are skipped"""
import csv, multiprocessing as mp, os, sys, time
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(k, "1")
sys.path[:0] = [os.path.abspath("research"), os.path.abspath("research/generators")]
import numpy as np
CLASSES, N, SEED, OUT = {"AM-DSB": "AM", "NBFM": "NBFM", "OOK": "OOK", "2FSK": "2FSK", "GFSK": "GFSK", "GMSK": "GMSK", "BPSK": "BPSK", "QPSK": "QPSK", "16QAM": "16QAM", "OFDM": "OFDM"}, 65536, 20270113, "data/ml/exp13/torchsig"
if len(sys.argv) > 3: CLASSES = {k: k for k in sys.argv[3].split(",")}        # notebook 14: 8PSK
G = {}


def setup():
    from rfgen import config, runner
    import torchsig_gen
    G["cfg"] = config.load_config("research/configs/torchsig_pilot.yaml", ["sampling.oversampling=5.0", f"dataset.num_samples={N}", f"dataset.seed={SEED}"]); G["gen"] = torchsig_gen.TorchSigGenerator({}); G["id"] = runner.key_id


def one(a):
    from rfgen import params
    key, i = a
    if key == "GFSK" and i % 10 < 3: key = "GFSK@BLE"                        # TorchSig's own Bluetooth and GSM
    if key == "GMSK" and i % 10 < 3: key = "GMSK@GSM"
    for t in range(5):
        r1, r2 = (np.random.default_rng(s) for s in np.random.SeedSequence([SEED, G["id"](key), i, t]).spawn(2))
        try: sc = params.draw_scenario(key, G["cfg"], r1); x, info = G["gen"].render(key, sc, N, r2); x = np.asarray(x, np.complex64)
        except Exception as e: err = str(e); continue
        if np.isfinite(x).all() and np.mean(np.abs(x) ** 2) > 0: return x / np.sqrt(np.mean(np.abs(x) ** 2)), [key, sc["sample_rate_hz"], info["native_name"]]
    return None, [key, 0, err]


if __name__ == "__main__":
    per, workers = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time()
    with mp.get_context("spawn").Pool(workers, setup) as p:
        for k, l in CLASSES.items():
            f = f"{OUT}/{l}.npy"
            if os.path.exists(f"{OUT}/{l}.csv"): continue
            a = np.lib.format.open_memmap(f, "w+", np.complex64, (per, N)); M = []
            for i, (x, m) in enumerate(p.imap(one, [(k, i) for i in range(per)], 4)):
                if x is not None: a[i] = x
                M.append([i, *m])
            a.flush(); w = csv.writer(open(f"{OUT}/{l}.csv", "w", newline="")); w.writerow(["i", "key", "fs", "native"]); w.writerows(M); print(l, sum(m[2] == 0 for m in M), "failed", f"{time.time() - t0:.0f} s", flush=True)
