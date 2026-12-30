"""Independent checks (refined roadmap, step 4): physical fingerprints that prove a modulation
without the ML model. Each check looks for something only that kind of signal has:

  - OFDM cyclic prefix: the last part of every OFDM symbol is copied in front of it, so the signal
    correlates with itself at a lag of exactly one useful-symbol length (3.2 us for Wi-Fi 802.11a/g/n/ac,
    66.7 us for LTE, ...). Noise, FM, DSSS, FSK do not. The correlation must stand out from the
    neighbouring lags (z-score) and must not repeat at twice the lag (a periodic signal would).
  - DSSS Barker code: 802.11b at 1/2 Mb/s spreads every 1 us symbol with the 11-chip Barker code at
    11 Mchip/s. A filter matched to the code gives one sharp peak per symbol, at the same place in
    every symbol (the energy folded over the 1 us period piles up in one spot). Matched on chip-to-chip
    phase changes, so a frequency offset of MHz does not matter. Needs >= 16 MS/s.
  - FSK index (a MEASUREMENT, not evidence): symbol rate from the level crossings of the
    instantaneous frequency, deviation, h = 2 x deviation / symbol rate (BLE: 1 MBd, h ~0.5). Tried as
    a check and rejected: real BLE GFSK (BT 0.5, ~4 samples/symbol) dwells on its two levels no more
    than broadcast FM does (34 % vs 30 % of the on-time), and FM's stereo pilot gives an equally clear
    "clock" line, so no threshold separates them. Shown for FSK answers only; never used to decide.
  - BLE identity: in a BLE advertising channel, packets that decode with the advertising access
    address and a valid CRC-24 prove a BLE (GFSK) transmitter, and name it (tayf.dsp.ble).

Every check returns {"check", "result": pass | fail | present | not_applicable | inconclusive | measured,
"value", "evidence"} ("present": the fingerprint is there, but from a minority of the activity, e.g. access
points' DSSS beacons beside an OFDM transmission - reported, never decides).
A pass is strong evidence; a fail is weak (a weak or short capture can miss a fingerprint), so the
decision engine (tayf.ml.classify) lets a pass outrank the ML answer but never uses a fail as a veto.
Thresholds were set from physics and noise statistics, then checked on the real recordings and on
negatives (FM, key fob, noise, source-off twins).
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from . import evidence as ev
from . import fast

MAX_S = 0.5                       # of the capture used per check
# useful-symbol lengths (seconds) of common OFDM systems
OFDM_NUMEROLOGIES = {"Wi-Fi 802.11a/g/n/ac": 3.2e-6, "Wi-Fi 6 (802.11ax) data": 12.8e-6,
                     "LTE / 5G NR 15 kHz": 1 / 15e3, "DVB-T 2k": 224e-6, "DVB-T 8k": 896e-6}
CP_MIN_Z = 8.0                    # correlation at the symbol lag vs the spread of the neighbouring lags
CP_BLOCK_S = 1e-3                 # time resolution when the prefix is located
CP_MIN_RHO = 0.01                 # and at least 1 % of the signal power (a fingerprint, not a rounding error)
BARKER = np.array([1, -1, 1, 1, -1, 1, 1, 1, -1, -1, -1], float)
CHIP_RATE = 11e6
BARKER_MIN_PEAK = 3.0             # folded matched-filter energy: peak bin / mean bin (noise / OFDM: ~1.2)
BARKER_MIN_BLOCKS = 3             # blocks of 0.5 ms with the Barker peak (noise / OFDM blocks: <= ~1.3x)
BARKER_MIN_SHARE = 0.5            # share of the active blocks for DSSS to be THE signal; fewer = "present" (e.g. AP beacons)
FSK_ON_DB = 10.0                  # FSK test uses samples >= 10 dB over the noise
FSK_MIN_LINE = 20.0               # a symbol-clock line this clear is reported (level-crossing spectrum / median)
BLE_ADV_MHZ = {37: 2402.0, 38: 2426.0, 39: 2480.0}


def _out(check, result, value=None, evidence="", where=None):
    """where: the frequency band and the times the evidence was found at (tayf.dsp.evidence)."""
    return {"check": check, "result": result, "value": value, "evidence": evidence, "where": where}


def _cp_where(y: np.ndarray, P: np.ndarray, fs: float, offset_hz: float, bw_hz: float, lag: int) -> dict:
    """Locate a cyclic prefix found at `lag`.
    Time: rho_b = |sum y[n+lag] y*[n]| / sum |y[n]|^2 over 1 ms blocks. Without a prefix rho_b is about
    1 / sqrt(bw T) (bw T independent samples), so a block counts from max(CP_MIN_RHO, 5 / sqrt(bw T)).
    Frequency: the same test as for the whole band in 8 Hann-shaped sub-bands. R_b = IFFT(P x sub-band);
    only lags up to 2 x lag are needed, so P is first averaged to 16 x lag bins."""
    L = max(4 * lag, int(CP_BLOCK_S * fs))
    nb = max(1, (len(y) - lag) // L)
    rho = np.empty(nb)
    for i in range(nb):
        a = y[i * L:(i + 1) * L + lag]
        rho[i] = abs(np.vdot(a[:-lag], a[lag:])) / (float(np.sum(np.abs(a[:-lag]) ** 2)) + 1e-30)
    lim = max(CP_MIN_RHO, 5 / np.sqrt(bw_hz * L / fs))
    t_iv = [[i * L / fs, (i + 1) * L / fs] for i in np.flatnonzero(rho >= lim)]
    r = max(1, len(P) // (16 * lag))
    nc = len(P) // r
    Pc = np.fft.fftshift(P)[:nc * r].reshape(nc, r).mean(1)
    f = (np.arange(nc) + 0.5) * fs / nc - fs / 2
    w = bw_hz / 4.5                                         # 8 half-overlapping Hann bands fill bw_hz
    hits = []
    for k in range(8):
        c = -bw_hz / 2 + w / 2 * (k + 1)
        win = np.where(np.abs(f - c) < w / 2, 0.5 + 0.5 * np.cos(2 * np.pi * (f - c) / w), 0.0)
        R = np.abs(np.fft.ifft(np.fft.ifftshift(Pc * win)))
        ref = np.r_[R[max(1, lag // 2):lag - 3], R[lag + 4:2 * lag - 3]]
        med = np.median(ref)
        mad = np.median(np.abs(ref - med)) * 1.4826 + 1e-30
        pk = R[lag - 1:lag + 2].max()
        if (pk - med) / mad >= CP_MIN_Z and pk / (R[0] + 1e-30) >= CP_MIN_RHO:
            hits.append([c - w / 4, c + w / 4])
    lo, hi = (min(h[0] for h in hits), max(h[1] for h in hits)) if hits else (-bw_hz / 2, bw_hz / 2)
    return ev.where(offset_hz + lo, offset_hz + hi, t_iv, len(y) / fs,
                    f"prefix found in {len(hits)} of 8 sub-bands" if hits else "whole analysed band (too weak per sub-band)",
                    f"{len(t_iv)} of {nb} blocks of {1e3 * L / fs:g} ms with the prefix")


def _baseband(x: np.ndarray, fs: float, offset_hz: float, bw_hz: float | None = None, max_s: float = MAX_S, fs_out: float | None = None) -> np.ndarray:
    """The signal moved to 0 Hz, DC (the LO spike = the mean of the raw capture) removed first,
    band-limited to bw_hz by an FFT mask when given (and brought to fs_out in the same step: only the kept bins go back)."""
    x = x[:int(max_s * fs)].astype(np.complex64)
    x = x - x.mean()
    if fs_out:
        fr = Fraction(fs_out / fs).limit_denominator(200)
        x = x[:len(x) // (200 * fr.denominator) * (200 * fr.denominator)]       # a length whose decimated length is whole
    n = len(x)
    y = fast.shift(x, offset_hz / fs)
    if bw_hz and (bw_hz < fs or fs_out):                    # wider than the capture: nothing to cut
        Y = fast.fft(y)
        k = min(int(np.floor(bw_hz / 2 * n / fs)), (n - 1) // 2)
        m = n * fr.numerator // fr.denominator if fs_out else n
        if fs_out:
            Z = np.zeros(m, np.complex64)
            Z[:k + 1], Z[m - k:] = Y[:k + 1], Y[n - k:]
            Y = Z * np.float32(m / n)
        else:
            Y[k + 1:n - k] = 0
        y = fast.fft(Y, inverse=True)
    return y


def ofdm_cyclic_prefix(x: np.ndarray, fs: float, offset_hz: float, bw_hz: float) -> dict:
    """Cyclic-prefix test at each known OFDM symbol length that fits the capture."""
    if bw_hz < 1e6:
        return _out("OFDM cyclic prefix", "not_applicable", evidence="narrower than any OFDM system checked (< 1 MHz)")
    y = _baseband(x, fs, offset_hz, bw_hz)
    n = len(y)
    from scipy import fft as sfft
    most = max([round(tu * fs) for tu in OFDM_NUMEROLOGIES.values() if 3 * round(tu * fs) < n // 4], default=16)
    R = np.zeros(n // 4)                                   # |autocorrelation|, for the lags that are read
    m = min(len(R), 2 * int(most) + 8)
    R[:m] = np.abs(fast.autocorrelation(y, m))
    r0 = R[0] + 1e-30
    best = None
    for name, tu in OFDM_NUMEROLOGIES.items():
        lag = int(round(tu * fs))
        if lag < 16 or 3 * lag >= len(R):
            continue
        peak_i = lag - 1 + int(np.argmax(R[lag - 1:lag + 2]))
        ref = np.r_[R[max(1, lag // 2):lag - 3], R[lag + 4:min(len(R), 2 * lag - 3)]]
        med, mad = np.median(ref), np.median(np.abs(ref - np.median(ref))) * 1.4826 + 1e-30
        z = (R[peak_i] - med) / mad
        z2 = (np.max(R[2 * lag - 1:2 * lag + 2]) - med) / mad          # a periodic signal repeats at 2x
        rho = R[peak_i] / r0
        cand = {"system": name, "lag_us": round(peak_i / fs * 1e6, 3), "z": round(float(z), 1),
                "rho": round(float(rho), 4), "z_at_2x": round(float(z2), 1)}
        if best is None or z > best["z"]:
            best = cand
    if best is None:
        return _out("OFDM cyclic prefix", "not_applicable", evidence="capture too short for the symbol lengths checked")
    ok = best["z"] >= CP_MIN_Z and best["rho"] >= CP_MIN_RHO and best["z_at_2x"] < best["z"] / 2
    text = (f"self-correlation at {best['lag_us']} us ({best['system']} symbol): {best['z']:.0f} sigma over the "
          f"neighbouring lags, {100 * best['rho']:.1f} % of the power"
          + ("" if best["z_at_2x"] < best["z"] / 2 else f"; repeats at twice the lag ({best['z_at_2x']:.0f} sigma): periodic, not a prefix"))
    P = fast.power(fast.fft(np.r_[y, np.zeros(sfft.next_fast_len(2 * n) - n, np.complex64)])) if ok else None
    where = _cp_where(y, P, fs, offset_hz, bw_hz, int(round(best["lag_us"] * 1e-6 * fs))) if ok else None
    return _out("OFDM cyclic prefix", "pass" if ok else "fail", best, text, where)


def _resample(y: np.ndarray, fs: float, fs_out: float) -> np.ndarray:
    from scipy.signal import resample_poly
    fr = Fraction(fs_out / fs).limit_denominator(200)
    return resample_poly(y, fr.numerator, fr.denominator).astype(np.complex64)


def dsss_barker(x: np.ndarray, fs: float, offset_hz: float, bw_hz: float) -> dict:
    """802.11b Barker-11 test: matched filter at 2 samples per chip, energy folded over 1 us."""
    if fs < 16e6:
        return _out("DSSS Barker code", "not_applicable", evidence=f"needs >= 16 MS/s to see 11 Mchip/s chips (capture {fs / 1e6:g} MS/s)")
    if bw_hz < 5e6:
        return _out("DSSS Barker code", "not_applicable", evidence="narrower than 802.11b DSSS (~11-22 MHz)")
    y = _resample(_baseband(x, fs, offset_hz, max(bw_hz, 22e6)), fs, 2 * CHIP_RATE)
    # differential form: d[n] = y[n] y*[n-2] (one chip apart at 2 samples/chip) turns any frequency
    # offset into a constant phase (the Inspector's centre can be MHz off for a wide, bursty channel;
    # a coherent Barker filter dies once the offset turns the phase within the 1 us symbol); the code
    # becomes the 10 chip products b[i] b[i-1], matched at every other sample
    d = y[2:] * np.conj(y[:-2])
    c = BARKER[1:] * BARKER[:-1]
    h = np.zeros(2 * len(c) - 1, np.complex64)
    h[::2] = c[::-1]
    from scipy.signal import oaconvolve
    mf = oaconvolve(d, h, mode="valid")
    e = np.abs(mf) ** 2
    per, blk = 22, 22 * 500                                  # 1 us = 22 samples; blocks of 500 symbols
    nb = len(e) // blk
    if nb < BARKER_MIN_BLOCKS:
        return _out("DSSS Barker code", "inconclusive", evidence="capture too short")
    E = e[:nb * blk].reshape(nb, blk)
    power = E.mean(1)
    floor = np.percentile(power, 10)
    active = power >= 3 * floor if floor > 0 else power > 0         # blocks with a signal (quietest 10 % = noise)
    if active.sum() < BARKER_MIN_BLOCKS:                             # continuous: every block carries the signal
        active = np.ones(nb, bool)
    folds = E[active].reshape(active.sum(), -1, per).sum(1)
    ratio = folds.max(1) / folds.mean(1)
    hits = int((ratio >= BARKER_MIN_PEAK).sum())
    where = None
    if hits:
        # Within a symbol the data bit multiplies every chip alike and cancels in y[n] y*[n-2]; what is
        # left at the peak is exp(j 2 pi df / 11 MHz): the carrier's offset df (unambiguous within +-5.5 MHz)
        blocks = np.flatnonzero(active)[ratio >= BARKER_MIN_PEAK]
        acc = sum(mf[b * blk:(b + 1) * blk].reshape(-1, per)[:, k].sum()
                  for b, k in zip(blocks, folds[ratio >= BARKER_MIN_PEAK].argmax(1)))
        df = float(np.angle(acc) / (2 * np.pi) * CHIP_RATE)
        tb = blk / (2 * CHIP_RATE)
        where = ev.where(offset_hz + df - CHIP_RATE, offset_hz + df + CHIP_RATE, [[b * tb, (b + 1) * tb] for b in blocks],
                         len(d) / (2 * CHIP_RATE), "carrier from the chip-to-chip phase; +-11 MHz is the nominal 802.11b width",
                         f"{hits} blocks of {1e3 * tb:g} ms with the code")
    share = hits / max(1, int(active.sum()))
    val = {"barker_blocks": hits, "active_blocks": int(active.sum()), "share": round(share, 3),
           "peak_over_mean": round(float(np.median(ratio[ratio >= BARKER_MIN_PEAK])) if hits else float(np.median(ratio)), 2)}
    if hits >= BARKER_MIN_BLOCKS and share >= BARKER_MIN_SHARE:
        return _out("DSSS Barker code", "pass", val,
                    f"Barker matched filter: {hits} of {int(active.sum())} active 0.5 ms blocks ({100 * share:.0f} %) peak at "
                    f"one spot per 1 us symbol ({val['peak_over_mean']:.1f}x the mean; noise or OFDM ~1.1x)", where)
    if hits >= BARKER_MIN_BLOCKS:
        return _out("DSSS Barker code", "present", val,
                    f"802.11b DSSS packets also on the channel ({hits} of {int(active.sum())} active blocks, {100 * share:.0f} %): "
                    f"other transmitters (e.g. access-point beacons), not the main signal", where)
    return _out("DSSS Barker code", "fail", val, f"no Barker-coded symbols ({hits} of {int(active.sum())} active blocks)")


def fsk_index(y: np.ndarray, fs: float) -> dict:
    """FSK symbol rate, deviation and modulation index of the signal's channel y (centred, ~4x its
    width), from the samples >= 10 dB over the noise away from burst edges. A measurement: result
    "measured" or "inconclusive", never pass/fail (see the module doc)."""
    from ..ml.signal_level import _runs, activity
    name = "FSK index"
    if len(y) < 8192:
        return _out(name, "inconclusive", evidence="too few samples")
    _, env, noise, _ = activity(y, fs)
    on = env >= noise * 10 ** (FSK_ON_DB / 10)
    edge = max(8, int(fs / 2e4))                               # drop the first/last part of every burst
    keep = np.zeros(len(y), bool)
    for s0, s1 in _runs(on):
        if s1 - s0 > 4 * edge:
            keep[s0 + edge:s1 - edge] = True
    if keep.sum() < 4096:
        return _out(name, "inconclusive", evidence="too little of the signal stands >= 10 dB over the noise")
    f = np.zeros(len(y))
    f[1:] = np.angle(y[1:] * np.conj(y[:-1])) * fs / (2 * np.pi)
    fk = f[keep] - np.median(f[keep])
    dev = float(np.median(np.abs(fk)))
    sgn = np.sign(f - np.median(f[keep]))
    cross = np.zeros(len(y))
    cross[1:] = (sgn[1:] != sgn[:-1]) & keep[1:] & keep[:-1]
    nf = 1 << int(np.ceil(np.log2(len(cross))))
    S = np.abs(np.fft.rfft(cross - cross[keep].mean() * keep, nf)) ** 2
    fr = np.fft.rfftfreq(nf, 1 / fs)
    band = (fr > fs / 400) & (fr < fs / 3)
    i = np.flatnonzero(band)[np.argmax(S[band])]
    line = float(S[i] / (np.median(S[band]) + 1e-30))
    rs = float(fr[i])
    if dev <= 0 or line < FSK_MIN_LINE:
        return _out(name, "inconclusive", {"line": round(line, 1)}, "no clear symbol clock in the frequency")
    hval = 2 * dev / rs
    return _out(name, "measured", {"symbol_rate_hz": round(rs, 1), "deviation_hz": round(dev, 1), "h": round(hval, 3)},
                f"symbol clock {rs / 1e3:.1f} kBd, deviation +-{dev / 1e3:.1f} kHz -> h ~ {hval:.2f} (measurement, not proof)")


def ble_identity(x: np.ndarray, fs: float, fc: float, f_center_hz: float) -> dict:
    """Decode BLE advertising packets when the signal sits in an advertising channel."""
    from .ble import SPS, find_packets
    ch = next((c for c, mhz in BLE_ADV_MHZ.items() if abs(f_center_hz - mhz * 1e6) <= 300e3), None)
    if ch is None:
        return _out("BLE decode", "not_applicable", evidence="not in a BLE advertising channel (2402 / 2426 / 2480 MHz)")
    if fs < 2.5e6:
        return _out("BLE decode", "not_applicable", evidence="capture narrower than a BLE channel")
    # up to 1 s: advertising events repeat every 20 ms - 10 s
    y = _baseband(x, fs, BLE_ADV_MHZ[ch] * 1e6 - fc, 1.6e6, max_s=1.0, fs_out=SPS * 1e6)
    pk = find_packets(y, SPS * 1e6, ch)
    good = [p for p in pk if p["crc_ok"]]
    if not good:
        return _out("BLE decode", "fail", {"packets_crc_ok": 0, "sync_hits": len(pk)},
                    f"no BLE advertising packet with a valid CRC on channel {ch} ({len(pk)} sync hits)")
    devs, per = {}, {}
    d = np.angle(y[1:] * np.conj(y[:-1])) * SPS * 1e6 / (2 * np.pi)
    iv = []
    for p in good:
        devs.setdefault(p["adva"], p["name"])
        a, b = p["sample"], min(len(d), p["sample"] + (p["bits"] - 8) * SPS)      # sync found after the 8-bit preamble
        iv.append([max(0.0, p["t_s"] - 8e-6), p["t_s"] + (p["bits"] - 8) * 1e-6])
        lo10, hi90 = np.percentile(d[a:b], [10, 90])
        per.setdefault(p["adva"], []).append(((lo10 + hi90) / 2, 10 * np.log10(np.mean(np.abs(y[a:b]) ** 2) + 1e-30)))
    base = BLE_ADV_MHZ[ch] * 1e6 - fc
    dev = {a: {"packets": len(v), "f_hz": round(fc + base + float(np.median([q[0] for q in v])), 0),
               "level_dbfs": round(float(np.median([q[1] for q in v])), 1)} for a, v in per.items()}
    f0 = base + float(np.median([q[0] for v in per.values() for q in v]))
    where = ev.where(f0 - 0.5e6, f0 + 0.5e6, iv, len(y) / (SPS * 1e6), "middle of the two FSK levels in the decoded packets; +-0.5 MHz is 1 Mb/s GFSK",
                     "start and length of every decoded packet")
    who = ", ".join(f"{a}" + (f" ({n})" if n else "") for a, n in list(devs.items())[:4])
    return _out("BLE decode", "pass", {"channel": ch, "packets_crc_ok": len(good), "devices": [{"adva": a, "name": n, **dev[a]} for a, n in devs.items()]},
                f"{len(good)} advertising packets with valid CRC-24 on channel {ch}: {who}", where)

