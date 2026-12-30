"""Research for the live demodulation plan: what is really in our recordings, and what does it cost? Usage: rds | lte | gsm | cost"""
import glob, json, sys, time, numpy as np, tayf
from scipy import signal as ss, fft as F
def load(tag, t0, dur):
    p = [f for f in glob.glob("data/sessions/*/recordings/*.sigmf-data") if tag in f][0]; m = json.load(open(p.replace("-data", "-meta"), encoding="utf8")); fs = m["global"]["core:sample_rate"]
    x = np.fromfile(p, np.int8, 2 * int(dur * fs), offset=2 * int(t0 * fs)).astype(np.float32).view(np.complex64) / 128; return x - x.mean(), fs, m["captures"][0]["core:frequency"]
def cut(X, N, fs, off, half, rate): m = F.next_fast_len(int(round(rate * N / fs))); k0, h = int(round(off * N / fs)), int(half * N / fs); Y = np.zeros(m, np.complex64); i = np.arange(-h, h + 1); Y[i % m] = X[(k0 + i) % N]; return F.ifft(Y) * (m / N), m / N * fs
what = sys.argv[1]
if what == "rds":
    POLY, OFF = 0x5B9, {0x0FC: "A", 0x198: "B", 0x168: "C", 0x350: "C'", 0x1B4: "D"}
    def syn(b):
        r = 0
        for v in b: r = (r << 1) | int(v); r ^= POLY if r & 0x400 else 0
        return r
    H = np.array([[int(c) for c in f"{syn([1 if j == i else 0 for j in range(26)]):010b}"] for i in range(26)]); S = {syn([int(c) for c in f"{o:026b}"]): n for o, n in OFF.items()}
    for tag in sys.argv[2:]:
        x, fs, fc = load(tag, .5, 4.0); N = F.prev_fast_len(len(x)); X = F.fft(x[:N], workers=8); del x
        for f in np.arange(np.ceil((fc - .44 * fs) / 1e5), (fc + .44 * fs) / 1e5) * 1e5:
            y, r = cut(X, N, fs, f - fc, 100e3, 228e3)
            if np.mean(np.abs(y) ** 2) < 1e-6: continue
            d = np.angle(y[1:] * np.conj(y[:-1])); n = len(d); t = np.arange(n) / r; D = np.abs(F.rfft(d * np.hanning(n))) ** 2; q = F.rfftfreq(n, 1 / r); pil = np.abs(q - 19e3) < 3; pdb = 10 * np.log10(D[pil].max() / D[(np.abs(q - 19e3) > 100) & (np.abs(q - 19e3) < 1500)].mean())
            if pdb < 20: continue
            fp = q[pil][D[pil].argmax()]; b = d * np.exp(-2j * np.pi * 3 * fp * t); lp = ss.firwin(301, 2400, fs=r); b = ss.fftconvolve(b, lp, "same"); sps = 192 * (r / 228e3) ; half = sps / 2
            c = np.cumsum(np.r_[0, b]); best = None
            for ph in np.arange(0, sps, sps / 16):
                e = ph + sps * np.arange(int((n - ph) / sps) - 1); i0, i1, i2 = e.astype(int), (e + half).astype(int), (e + sps).astype(int); s = (c[i1] - c[i0]) - (c[i2] - c[i1]); a = np.angle(np.mean(s ** 2)) / 2; k = max(1, len(s) // 40); g = np.concatenate([(u := s[j:j + k]) * np.exp(-1j * np.angle(np.sum(u ** 2)) / 2) for j in range(0, len(s), k)]); E = np.mean(np.abs(g.real)) - np.mean(np.abs(g.imag))
                if best is None or E > best[0]: best = (E, s)
            s = best[1]; bits = (np.real(s[1:] * np.conj(s[:-1])) < 0).astype(int); W = np.lib.stride_tricks.sliding_window_view(bits, 26); sy = (W @ H) % 2 @ (1 << np.arange(9, -1, -1)); ok = {}
            for i, v in enumerate(sy):
                if int(v) in S: ok.setdefault(i % 26, []).append((i, S[int(v)]))
            z = max(ok.values(), key=len) if ok else []; at = dict(z); PS = [" "] * 8; PI = {}
            for i, l in z:
                if l == "B":
                    w = W[i][:16]; g = int("".join(map(str, w)), 2)
                    if g >> 12 == 0 and at.get(i + 52) == "D": v = int("".join(map(str, W[i + 52][:16])), 2); a = g & 3; PS[2 * a:2 * a + 2] = [chr(c) if 32 <= c < 127 else "?" for c in (v >> 8, v & 255)]
                if l == "A": w = int("".join(map(str, W[i][:16])), 2); PI[w] = PI.get(w, 0) + 1
            print(f"{f/1e6:.1f} MHz pilot {pdb:.0f} dB  blocks OK {len(z)} of {len(bits)//26} ({100*len(z)/(len(bits)//26):.0f} %)  PI {hex(max(PI, key=PI.get)) if PI else '-'}  PS '{''.join(PS)}'", flush=True)
if what == "lte":
    x, fs, fc = load("28_22-11-22", 1, .1); N = F.prev_fast_len(len(x)); X = F.fft(x[:N]); out = []
    P = {}
    for u, nid in ((25, 0), (29, 1), (34, 2)):
        k = np.arange(63); z = np.exp(-1j * np.pi * u * k * (k + 1) / 63); G = np.zeros(128, complex); G[np.arange(-31, 0)] = z[:31]; G[1:32] = z[32:]; p = F.ifft(G); P[nid] = p / np.linalg.norm(p)
    for c in np.arange(np.ceil((fc - fs * .42) / 1e5), (fc + fs * .42) / 1e5) * 1e5:
        y, r = cut(X, N, fs, c - fc, .7e6, 1.92e6); e = np.sqrt(ss.fftconvolve(np.abs(y) ** 2, np.ones(128), "valid").clip(1e-12))
        for nid, p in P.items():
            for o in (-5e3, 0, 5e3):
                m = np.abs(ss.fftconvolve(y, np.conj(p[::-1]) * np.exp(-2j * np.pi * o * np.arange(128)[::-1] / r) , "valid")) / e; h = m[:len(m) // 9600 * 9600].reshape(-1, 9600); a = (h ** 2).mean(0); out.append((a.max(), c / 1e6, nid, o, int(a.argmax()), np.median(a)))
    out.sort(reverse=True); print("LTE primary sync, averaged over", h.shape[0], "half frames; median correlation", round(float(np.median([o[5] for o in out])), 3)); [print(f"{o[1]:.1f} MHz  NID2 {o[2]}  offset {o[3]:+.0f} Hz  correlation^2 {o[0]:.3f} at sample {o[4]}") for o in out[:14]]
if what == "gsm":
    x, fs, fc = load("28_22-01-55", 1, 1.0); N = F.prev_fast_len(len(x)); X = F.fft(x[:N], workers=8); R = 1625e3 / 6
    for c in np.arange(930.2e6, 937.7e6, 2e5):
        y, r = cut(X, N, fs, c - fc, 1e5, R); L = 142; H = 8; B = np.lib.stride_tricks.sliding_window_view(y, L)[::H]; Z = np.abs(F.fft(B * np.hanning(L), 512, axis=1)) ** 2; q = Z.max(1) / Z.sum(1) * 512 / 512; k = Z.argmax(1); f = np.where(k > 256, k - 512, k) * r / 512
        g = (q > .6 * (1.5 * 512 / L / 512 * L * 0 + q.max())) & (np.abs(f - R / 4) < 8e3); i = np.flatnonzero(g); j = i[np.r_[True, np.diff(i) > 30]] * H / 1250 if len(i) else np.array([])
        d = np.diff(j); print(f"{c/1e6:.1f} MHz  tone bursts {len(j)}  spacing in frames {np.round(d[:8], 2).tolist()}  tone at {np.median(f[g])/1e3 if len(i) else 0:.2f} kHz")
if what == "cost":
    for fs, tag in ((2e6, 0), (10e6, 0), (20e6, 0)):
        for wide, name in ((228e3, "FM channel"), (4e6, "4 MHz channel")):
            if wide > fs: continue
            n = int(.05 * fs); R = np.random.default_rng(0).integers(-60, 60, 2 * n, np.int8); T = []
            for _ in range(40): t = time.perf_counter(); v = R.astype(np.float32).view(np.complex64); X = F.fft(v); m = int(round(wide * .05)); Y = np.zeros(m, np.complex64); h = m // 2 - 1; Y[-h:] = X[1000 - h:1000] if 1000 > h else X[np.arange(-h, 0) + 1000]; Y[:h] = X[1000:1000 + h]; y = F.ifft(Y); d = np.angle(y[1:] * np.conj(y[:-1])); T.append(time.perf_counter() - t)
            print(f"{fs/1e6:.0f} MS/s {name}: {1e3*np.median(T):.1f} ms per 50 ms of signal = {100*np.median(T)/.05:.0f} % of one core (worst {1e3*max(T):.0f} ms)")
