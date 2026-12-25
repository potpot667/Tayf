"""Where a verification check found its evidence, and whether that is the selected signal.

A pass proves that such a transmitter is in the analysed band. It does not by itself prove that it
is the signal the user selected: a neighbour's Bluetooth packet in the same channel passes too.
So every pass carries its frequency band and its time intervals, and these are compared with the
selected signal's occupied band and with the times that signal is on.

  signal_time_covered_pct    |E n A| / |A|   share of the signal's own on-time the evidence explains
  evidence_in_signal_pct     |E n A| / |E|   share of the evidence that falls while the signal is on
  frequency_overlap_pct      overlap of the two bands / the narrower of them

(E = evidence intervals, A = the signal's activity, both within the part of the capture the check read.)
`state` only says whether the two meet at all ("same band and time") or not; no share is turned
into a limit, and no answer is changed by it.
"""
from __future__ import annotations

import numpy as np

from ..core.quality import merge_intervals

SLOT_S = 1e-4                   # time grid for the comparison
MAX_LISTED = 200


def where(f_lo: float, f_hi: float, intervals_s: list, examined_s: float, f_how: str, t_how: str) -> dict:
    """A located piece of evidence. Frequencies relative to the capture's centre until to_absolute()."""
    iv = merge_intervals([[float(a), float(b)] for a, b in intervals_s], gap=1e-6)
    return {"f_lo_hz": float(f_lo), "f_hi_hz": float(f_hi), "f_center_hz": float((f_lo + f_hi) / 2), "f_how": f_how,
            "examined_ms": [0.0, round(1e3 * examined_s, 3)], "intervals_ms": [[round(1e3 * a, 4), round(1e3 * b, 4)] for a, b in iv],
            "total_ms": round(1e3 * sum(b - a for a, b in iv), 3), "t_how": t_how}


def to_absolute(w: dict, fc: float) -> dict:
    return {**w, **{k: round(w[k] + fc, 1) for k in ("f_lo_hz", "f_hi_hz", "f_center_hz")}}


def activity_slots(env: np.ndarray, on_db: float, fs: float, continuous: bool = False) -> tuple[float, np.ndarray]:
    """(slot length in s, on/off per slot) from the Inspector's envelope and its on-threshold: a slot is
    on when at least 10 % of its samples are (single noise samples do not make a slot active)."""
    m = max(1, int(round(SLOT_S * fs)))
    k = max(1, len(env) // m)
    if continuous:
        return m / fs, np.ones(k, bool)
    on = env[:k * m] >= 10 ** (on_db / 10)
    return m / fs, on.reshape(k, -1).mean(1) >= 0.1 if len(env) >= m else np.array([bool(on.any())])


def associate(w: dict, f_center_hz: float, bw_hz: float, active: tuple | None = None) -> dict:
    """Compare located evidence (absolute frequencies) with the selected signal's band and activity."""
    lo, hi = f_center_hz - bw_hz / 2, f_center_hz + bw_hz / 2
    over = min(hi, w["f_hi_hz"]) - max(lo, w["f_lo_hz"])
    f_pct = 100 * max(0.0, over) / max(1.0, min(bw_hz, w["f_hi_hz"] - w["f_lo_hz"]))
    out = {"frequency_overlap_pct": round(f_pct, 1), "f_offset_hz": round(w["f_center_hz"] - f_center_hz, 1),
           "signal_time_covered_pct": None, "evidence_in_signal_pct": None}
    if not w["intervals_ms"]:
        return {**out, "state": "not located in time"}
    if active is None:
        return {**out, "state": "same band, time not compared" if over > 0 else "other band"}
    slot, on = active
    n = min(len(on), max(1, int(np.ceil(w["examined_ms"][1] / 1e3 / slot))))
    e = np.zeros(n)                                              # share of each slot the evidence fills
    for a, b in w["intervals_ms"]:
        a, b = a / 1e3 / slot, b / 1e3 / slot
        i0, i1 = int(a), min(n, int(np.ceil(b)))
        for i in range(i0, i1):
            e[i] += max(0.0, min(b, i + 1) - max(a, i))
    both, A = float(e[on[:n]].sum()), float(on[:n].sum())
    out["signal_time_covered_pct"] = round(100 * min(1.0, both / A), 1) if A else None
    out["evidence_in_signal_pct"] = round(100 * min(1.0, both / e.sum()), 1) if e.sum() else None
    out["state"] = "other band" if over <= 0 else ("same band and time" if both > 0 else "same band, other time")
    return out
