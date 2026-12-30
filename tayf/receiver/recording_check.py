"""Is this recording usable, or should it be made again? Asked right after Stop, while the setup still stands.

Measured on the whole file (raw ADC samples only):
  length      noise needs longer than a signal: false alarms are rare events
  clipping    share of samples at full scale, over the file AND in the worst 10 ms: a short strong burst
              can clip badly and still be 0.01 % of a long recording
  gain        the receiver's own noise must stand above the ADC's (the gain rule, receiver.check). If it
              does not, and nothing strong is on the air, weak signals are lost in the converter's steps
  lost samples   positions noted by the recorder

The verdict is "good" or "repeat" with reasons; notes never change it. It judges the acquisition only,
never what the signal is.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from ..core.sigmf_io import DATATYPES, SigMFRecording
from .check import fit_for, receiver_floor

SLOT_S = 0.010
MIN_S = 5.0                     # shorter than this: too little to work with
MIN_NOISE_S = 10.0              # noise recordings (50 ohm load, empty band)
CLIP_PCT = 0.01                 # same limit as the label quality check (tayf.ml.real.QUALITY)
CLIP_SLOT_PCT = 1.0             # worst 10 ms
GAIN_MARGIN_DB = 3.0            # receiver noise over the ADC floor
STRONG_DBFS = -30.0             # a signal this strong uses the converter well at any gain setting
_FULL = {"ci8": (127, -127), "cu8": (255, 0), "ci16_le": (32512, -32512)}


def gain_margin_db(profile: dict | None, f_hz: float, lna, vga, amp=False) -> float | None:
    """Receiver noise over the ADC's own noise at these gains (dB); None if not known."""
    fit = fit_for(profile, f_hz) if f_hz > 0 else None
    if fit is None or lna is None or vga is None or amp:
        return None
    total = receiver_floor(fit, lna, vga)
    adc = fit["adc_floor_dbfs_hz"]
    rx = 10 ** (total / 10) - 10 ** (adc / 10)
    return round(10 * np.log10(max(rx, 1e-30)) - adc, 1)


def measure(rec: SigMFRecording, profile: dict | None = None) -> dict:
    """One pass over the file. Integer files only: a filtered channel no longer shows the ADC."""
    fs, g = rec.settings.sample_rate_hz, rec.meta["global"]
    m = {"duration_s": round(rec.duration_s, 2), "clip_pct": None, "clip_worst_10ms_pct": None, "level_dbfs": None,
         "level_loudest_dbfs": None, "gain_margin_db": None, "lost_places": None, "segments": sum(not c.get("tayf:settling") for c in rec.meta.get("captures", [])),
         "measured": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if "tayf:discontinuities" in g:
        m["lost_places"] = len(g["tayf:discontinuities"])
    if not rec.raw_adc or not rec.n_samples:
        return m
    dtype, scale, offset = DATATYPES[rec.datatype]
    hi, lo = _FULL[rec.datatype]
    raw = np.memmap(rec.data_path, dtype=dtype, mode="r", shape=(2 * rec.n_samples,))
    slot = max(1, int(SLOT_S * fs))
    skip = max(1, slot // 2500)                   # power: 2500 samples per 10 ms give it within 0.1 dB
    step = 2 * slot * max(1, 1_000_000 // slot)   # 2 MB at a time stays in the processor's cache
    n_clip, worst, powers = 0, 0.0, []
    for a in range(0, len(raw), step):
        x = np.asarray(raw[a:a + step])
        if x.max() >= hi or x.min() <= lo:                                    # count only where there is something
            bad = ((x >= hi) | (x <= lo)).reshape(-1, 2).any(1)
            n_clip += int(np.count_nonzero(bad))
            full = len(bad) // slot
            if full:
                worst = max(worst, 100 * float(bad[:full * slot].reshape(full, slot).mean(1).max()))
        z = (x.reshape(-1, 2)[::skip].astype(np.float32) - offset) * scale
        k = max(1, slot // skip)
        full = len(z) // k
        if full:
            s = z[:full * k].reshape(full, k, 2)
            powers.append(s.var(axis=1).sum(axis=1))                          # without DC
    del raw                                                                   # let go of the file (Windows)
    m["clip_pct"], m["clip_worst_10ms_pct"] = round(100 * n_clip / rec.n_samples, 4), round(worst, 2)
    if powers:
        p = np.concatenate(powers)
        m["level_dbfs"] = round(float(10 * np.log10(p.mean() + 1e-12)), 1)
        m["level_loudest_dbfs"] = round(float(10 * np.log10(np.percentile(p, 99.5) + 1e-12)), 1)
    s = rec.settings
    m["gain_margin_db"] = gain_margin_db(profile, s.center_freq_hz, s.lna_gain_db, s.vga_gain_db, s.amp_on)
    return m


def judge(m: dict, condition: str | None = None) -> dict:
    """Verdict on the measurements. condition = what was on the air, if the user said it."""
    bad, notes = [], []
    noise = condition in ("50 ohm load", "empty band")
    need = MIN_NOISE_S if noise else MIN_S
    if m["duration_s"] < need:
        bad.append(f"Only {m['duration_s']:g} s long: record at least {need:g} s" + (" of noise" if noise else ""))
    if m["clip_pct"] is None:
        notes.append("Not raw converter samples: level and clipping cannot be checked")
    else:
        if m["clip_pct"] > CLIP_PCT:
            bad.append(f"Clipping: {m['clip_pct']:g} % of the samples. Lower the VGA by 4-6 dB")
        elif m["clip_worst_10ms_pct"] > CLIP_SLOT_PCT:
            bad.append(f"The strongest moments clip ({m['clip_worst_10ms_pct']:g} % within 10 ms). Lower the VGA by 4-6 dB, or step back")
        elif m["clip_pct"]:
            notes.append(f"A few clipped samples ({m['clip_pct']:g} %): fine")
        gm, loud = m["gain_margin_db"], m["level_loudest_dbfs"]
        if gm is not None and gm < GAIN_MARGIN_DB and loud is not None and loud < STRONG_DBFS:
            text = f"Gain too low: the receiver's noise is {abs(gm):g} dB {'below' if gm < 0 else 'above'} the converter's own (3 dB above needed)"
            if condition == "source off":
                notes.append(text + ". Kept: a source-off recording must use the gain of its source-on one")
            else:
                bad.append(text + ". Raise the LNA first, then the VGA")
    if m["lost_places"]:
        bad.append(f"Samples were lost in {m['lost_places']} place{'s' if m['lost_places'] > 1 else ''}")
    elif m["lost_places"] is None:
        notes.append("Lost samples: not known (this file does not say)")
    if m["segments"] > 1:
        notes.append(f"Frequency or gain changed while recording ({m['segments']} segments)")
    return {"verdict": "repeat" if bad else "good", "reasons": bad, "notes": notes, "measured": m}
