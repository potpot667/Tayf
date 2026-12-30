"""More independent checks (notebook 15), next to tayf.dsp.verify and with the same output. Each one looks for something that
only one kind of transmitter makes, so a pass proves it and a miss proves nothing:

  - voice on a carrier (AM / narrow FM / carrier only): with quiet speech both are a strong line with weak sidebands, and their
    spectra look alike. The difference is the angle of the sidebands to the carrier: in phase they change its STRENGTH (AM), at
    90 degrees they change its PHASE (FM). Both are measured in the speech band and compared.
  - GSM: a GMSK signal squared has two lines exactly one symbol rate (270.833 kHz) apart, on GSM's 200 kHz raster.
  - FM broadcast: a stereo station's 19 kHz pilot, a line in the demodulated signal.
  - FM broadcast without a pilot (mono): measure the audio (the instantaneous frequency below 15 kHz) and turn the signal back by
    it. Analogue FM collapses into one thin line. Very slow digital signals would too, so it is only used in the broadcast band.
  - UMTS (3G): chips at 3.84 MHz leave a line at that frequency in |x|^2.
"""
from __future__ import annotations

import numpy as np
from scipy import fft as sfft
from scipy import ndimage

from . import evidence as ev
from .verify import _out

WHOLE = "found over the whole part that was read"

VOICE_HZ = (300.0, 3000.0)
VOICE_RATE = 16e3
VOICE_MAX_OBW = 25e3
VOICE_MIN_CARRIER = 0.5           # a strong line must remain: data (FSK, PSK) has none
VOICE_MIN_ON_S = 0.10             # shorter pieces (key fob pulses) are not voice
VOICE_RATIO_DB = 10.0             # phase over strength (or the other way round), in the speech band
VOICE_MAX_KEYED = 0.05            # share of the time at under 20 % of the mean strength: on/off keying
VOICE_MIN_INDEX = 0.02            # rad or share of the carrier; a silent transmitter and the HackRF stay below
GSM_BANDS = ((880e6, 915e6), (925e6, 960e6), (1710e6, 1785e6), (1805e6, 1880e6))
GSM_RATE = 270_833.333
GSM_MAX_OFF = 10e3
GSM_MIN_RATIO = 20.0              # noise, FM and other keying stay below 19 (700 signals tried)
PILOT_MIN_DB = 20.0
FM_BAND = (87.5e6, 108e6)
UNDO_AUDIO_HZ = 15e3
UNDO_BLOCK_S = 2e-3
UNDO_MIN_AFTER = 0.7              # share of the power in the line once the FM is undone; real signals that are not FM: up to 0.59 (key fob)
UNDO_MAX_BEFORE = 0.6             # ... and it was not a plain carrier before
UNDO_MIN_SWING = 5e3              # Hz
UNDO_MAX_ENVELOPE = 0.4           # spread of the strength: FM keeps it steady
CHIP_3G = 3.84e6
CHIP_MIN_RATIO = 30.0


def _piece(x: np.ndarray, fs: float, centre: float, half: float, rate: float, max_s: float) -> tuple[np.ndarray, float]:
    """The band centre +- half, moved to 0 Hz, at about `rate` (>= 2 x half)."""
    n = sfft.prev_fast_len(min(len(x), int(max_s * fs)))
    m = sfft.next_fast_len(max(64, int(round(rate * n / fs))))
    X = sfft.fft(np.asarray(x[:n], np.complex64), workers=-1)
    k0, h = int(round(centre * n / fs)), min(int(half * n / fs), m // 2 - 1)
    Y = np.zeros(m, np.complex64)
    i = np.arange(-h, h + 1)
    Y[i % m] = X[(k0 + i) % n]
    return sfft.ifft(Y, workers=-1) * (m / n), m / n * fs


def voice_on_carrier(x: np.ndarray, fs: float, offset_hz: float, bw_hz: float) -> dict:
    name = "Voice on a carrier"
    if bw_hz > VOICE_MAX_OBW:
        return _out(name, "not_applicable", evidence="wider than a voice channel (> 25 kHz)")
    y, r = _piece(x, fs, offset_hz, VOICE_RATE / 2.2, VOICE_RATE, 6.0)
    w = max(1, int(0.01 * r))
    p = ndimage.uniform_filter1d(np.abs(y) ** 2, w)
    on = p > np.percentile(p, 95) / 4                          # within 6 dB of its strong moments
    lab, k = ndimage.label(on)
    seg = [s[0] for s in ndimage.find_objects(lab) if s[0].stop - s[0].start >= (VOICE_MIN_ON_S + 0.04) * r]
    if not seg:
        return _out(name, "not_applicable", evidence="never on for 0.1 s at a time")
    a2 = q2 = noise = c2 = t2 = n_tot = low = 0.0
    for s in seg:
        z = y[s.start + int(0.02 * r):s.stop - int(0.02 * r)]
        n = len(z)
        f = sfft.fftfreq(n, 1 / r)
        fa = np.abs(f)
        Z = np.abs(sfft.fft(z * np.hanning(n))) ** 2
        k0 = int(Z.argmax())
        c2 += float(Z[np.abs(f - f[k0]) <= max(60.0, 4 * r / n)].sum()); t2 += float(Z.sum())
        z = z * np.exp(-2j * np.pi * f[k0] * np.arange(n) / r)
        slow = sfft.ifft(sfft.fft(z) * (fa <= 60.0))             # the carrier itself, with its slow drift
        z = z * np.exp(-1j * np.angle(slow)) / np.abs(slow).mean()
        edge = np.minimum(1, np.minimum(np.arange(n), np.arange(n)[::-1]) / (0.01 * r))
        mag = np.abs(z)
        low += float((mag < 0.2).sum())
        A, Q = (np.abs(sfft.fft((v - v.mean()) * edge)) ** 2 / n for v in (mag, z.imag))
        g = (fa >= VOICE_HZ[0]) & (fa <= VOICE_HZ[1])
        h = (fa >= 4500.0) & (fa <= 7000.0)                      # above speech: noise only, the same in both
        a2 += float(A[g].sum()); q2 += float(Q[g].sum()); noise += float(min(A[h].mean(), Q[h].mean()) * g.sum()); n_tot += n
    carrier, keyed = c2 / t2, low / n_tot
    a2, q2, noise = a2 / n_tot, q2 / n_tot, noise / n_tot
    am, pm = np.sqrt(max(a2 - noise, 0.0)), np.sqrt(max(q2 - noise, 0.0))
    ratio = 10 * np.log10(max(pm ** 2, 0.3 * noise + 1e-12) / max(am ** 2, 0.3 * noise + 1e-12))
    value = {"carrier": round(carrier, 3), "phase_rad": round(float(pm), 4), "strength": round(float(am), 4), "noise": round(float(np.sqrt(noise)), 4),
             "phase_over_strength_db": round(float(ratio), 1), "keyed": round(keyed, 3), "modulation": None}
    text = f"speech moves the phase by {pm:.3f} rad and the strength by {100 * am:.1f} % ({ratio:+.0f} dB); {100 * carrier:.0f} % of the power is the carrier"
    if carrier < VOICE_MIN_CARRIER or keyed > VOICE_MAX_KEYED:
        return _out(name, "fail", value, text + (": keyed on and off" if keyed > VOICE_MAX_KEYED else ": no dominant carrier"))
    if max(am, pm) < VOICE_MIN_INDEX:
        value["modulation"] = "carrier" if carrier >= 0.9 and np.median([s.stop - s.start for s in seg]) >= 0.5 * r else None
        text = f"steady carrier, nothing on it in the speech band (phase {pm:.3f} rad, strength {100 * am:.1f} %)"
    elif ratio >= VOICE_RATIO_DB:
        value["modulation"] = "NBFM"
    elif ratio <= -VOICE_RATIO_DB:
        value["modulation"] = "AM"
    where = ev.where(offset_hz - VOICE_HZ[1], offset_hz + VOICE_HZ[1], [[s.start / r, s.stop / r] for s in seg], len(y) / r, "carrier +- the speech band", "while the carrier is on")
    return _out(name, "pass" if value["modulation"] else "fail", value, text, where if value["modulation"] else None)


def gsm_rate(x: np.ndarray, fs: float, fc: float, f_center_hz: float, bw_hz: float) -> dict:
    name = "GSM symbol rate"
    if not any(a <= f_center_hz <= b for a, b in GSM_BANDS):
        return _out(name, "not_applicable", evidence="outside the GSM bands")
    if not 80e3 <= bw_hz <= 600e3:
        return _out(name, "not_applicable", evidence="not the width of a GSM carrier")
    f0 = round(f_center_hz / 200e3) * 200e3
    y, r = _piece(x, fs, f0 - fc, 100e3, 1e6, 2.0)
    n = len(y)
    Z = np.abs(sfft.fft(y ** 2, workers=-1)) ** 2
    df = r / n
    s, B = GSM_RATE / df, int(2 * GSM_MAX_OFF / df)
    o = np.arange(-B, B + 1)
    lo, hi = np.round(o - s / 2).astype(int), np.round(o - s / 2 + s).astype(int)
    med = np.median(Z[np.r_[lo, hi] % n]) + 1e-30
    q = np.minimum(Z[lo % n], np.maximum(Z[hi % n], np.maximum(Z[(hi - 1) % n], Z[(hi + 1) % n]))) / med      # both must stand out
    i = int(q.argmax())
    value = {"ratio": round(float(q[i]), 1), "carrier_hz": f0, "offset_hz": round(float(o[i] * df / 2), 1)}
    return _out(name, "pass" if q[i] >= GSM_MIN_RATIO else "fail", value,
                f"squared signal: two lines 270.833 kHz apart, {q[i]:.0f} x their surroundings, on the channel at {f0 / 1e6:.1f} MHz",
                ev.where(f0 - fc - 100e3, f0 - fc + 100e3, [[0.0, n / r]], n / r, "the 200 kHz GSM channel", WHOLE) if q[i] >= GSM_MIN_RATIO else None)


def fm_pilot(x: np.ndarray, fs: float, offset_hz: float, bw_hz: float) -> dict:
    name = "FM stereo pilot"
    if not 40e3 <= bw_hz <= 400e3 or fs < 200e3:
        return _out(name, "not_applicable", evidence="not the width of an FM broadcast station")
    y, r = _piece(x, fs, offset_hz, 100e3, 256e3, 1.0)
    d = np.angle(y[1:] * np.conj(y[:-1]))
    n = len(d)
    D = np.abs(sfft.rfft((d - d.mean()) * np.hanning(n))) ** 2
    f = np.fft.rfftfreq(n, 1 / r)
    e = np.abs(f - 19e3)
    line = D[e <= max(3.0, 2 * r / n)].max()
    floor = D[(e > 100) & (e < 1500)].mean()
    db = 10 * np.log10(line / (floor + 1e-30))
    k = np.flatnonzero(e <= max(3.0, 2 * r / n))
    hz = float(f[k[D[k].argmax()]])
    return _out(name, "pass" if db >= PILOT_MIN_DB else "fail", {"pilot_db": round(float(db), 1), "pilot_hz": round(hz, 1)},
                f"line at {hz / 1e3:.3f} kHz in the demodulated signal, {db:.0f} dB over its surroundings",
                ev.where(offset_hz - bw_hz / 2, offset_hz + bw_hz / 2, [[0.0, n / r]], n / r, "the demodulated band", WHOLE) if db >= PILOT_MIN_DB else None)


def fm_undo(x: np.ndarray, fs: float, offset_hz: float, f_center_hz: float, bw_hz: float) -> dict:
    name = "FM undone by its own audio"
    if not FM_BAND[0] <= f_center_hz <= FM_BAND[1]:
        return _out(name, "not_applicable", evidence="outside the FM broadcast band")
    if not 15e3 <= bw_hz <= 400e3 or fs < 200e3:
        return _out(name, "not_applicable", evidence="not the width of an FM broadcast station")
    y, r = _piece(x, fs, offset_hz, 100e3, 256e3, 1.0)
    b = int(UNDO_BLOCK_S * r)
    d = np.angle(y[1:] * np.conj(y[:-1]))
    k = len(d) // b
    if k < 25:
        return _out(name, "not_applicable", evidence="needs at least 50 ms")
    D = sfft.rfft(d)
    D[sfft.rfftfreq(len(d), 1 / r) > UNDO_AUDIO_HZ] = 0
    audio = sfft.irfft(D, len(d))                                # rad per sample

    def line(v):                                                 # share of the power that is one steady line, 2 ms at a time
        v = v[:k * b].reshape(k, b)
        return float((np.abs(v.mean(1)) ** 2).sum() / (np.abs(v) ** 2).mean(1).sum())
    before = line(y[1:] * np.exp(-1j * np.median(audio) * np.arange(len(d))))
    after = line(y[1:] * np.exp(-1j * np.cumsum(audio, dtype=np.float64)))
    e = len(audio) // 50
    swing = float(np.percentile(np.abs(audio - np.median(audio))[e:-e], 95) * r / 2 / np.pi)
    mag = np.abs(y)
    env = float(mag.std() / mag.mean())
    ok = after >= UNDO_MIN_AFTER and before <= UNDO_MAX_BEFORE and swing >= UNDO_MIN_SWING and env <= UNDO_MAX_ENVELOPE
    value = {"line_before": round(before, 3), "line_after": round(after, 3), "swing_hz": round(swing), "envelope_spread": round(env, 2)}
    return _out(name, "pass" if ok else "fail", value,
                f"turned back by its own audio, the signal becomes one line: {100 * before:.0f} -> {100 * after:.0f} % of the power (swing {swing / 1e3:.0f} kHz)",
                ev.where(offset_hz - bw_hz / 2, offset_hz + bw_hz / 2, [[0.0, len(y) / r]], len(y) / r, "the demodulated band", WHOLE) if ok else None)


def umts_chip_rate(x: np.ndarray, fs: float, offset_hz: float, bw_hz: float) -> dict:
    name = "3G chip rate"
    if not 3.0e6 <= bw_hz <= 6e6 or fs < 9e6:
        return _out(name, "not_applicable", evidence="not the width of a 3G carrier")
    y, r = _piece(x, fs, offset_hz, 2.5e6, 10e6, 0.5)
    n = len(y)
    P = np.abs(sfft.fft(np.abs(y) ** 2, workers=-1)) ** 2
    k, b = CHIP_3G * n / r, max(2, int(30 / (r / n)))            # +- 8 ppm
    c = np.arange(int(k) - b, int(k) + b + 1)
    ref = P[int(k) - 60 * b:int(k) + 60 * b]
    q = float(P[c].max() / (np.median(ref) + 1e-30))
    return _out(name, "pass" if q >= CHIP_MIN_RATIO else "fail", {"ratio": round(q, 1), "chip_hz": round(float(c[P[c].argmax()] * r / n), 1)},
                f"|x|^2 line at 3.84 MHz, {q:.0f} x its surroundings",
                ev.where(offset_hz - 2.5e6, offset_hz + 2.5e6, [[0.0, n / r]], n / r, "the 5 MHz channel", WHOLE) if q >= CHIP_MIN_RATIO else None)
