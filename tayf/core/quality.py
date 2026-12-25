"""Acquisition quality of one capture: clipping and discontinuities, kept with the result.

Clipping. An ADC sample whose I or Q sits at full scale (|I| or |Q| >= 127/128) was limited: the
true value is lost and the error spreads over the whole spectrum. Counted on the samples as they
left the ADC, before DC removal (subtracting a mean moves full scale). Not measurable on a channel
that was already filtered (cf32 captures): such a file carries the numbers of the capture it was cut from.

Discontinuities. If d samples are lost between x[k-1] and x[k], a carrier at offset f jumps in phase
by 2 pi f d / fs: a false burst edge, a spectral splash and a broken symbol clock at that point.
Marked with their position; `lost` is None when the driver only says "overflow" and not how much.

Three states, never merged: "good" (checked, nothing found), "degraded" (found), "unknown" (this
source does not say, e.g. recordings made before discontinuities were stored). Reported only: no
answer is changed or withheld because of it.
"""
from __future__ import annotations

import numpy as np

from .models import IQBlock

FULL_SCALE = 127 / 128
CLIP_WARN_PCT = 0.1             # as dsp.health.CLIP_WARN
SLOT_S = 1e-3                   # clipping is located in slots this long
MAX_LISTED = 2000


def clipped_mask(x: np.ndarray) -> np.ndarray:
    return (np.abs(x.real) >= FULL_SCALE) | (np.abs(x.imag) >= FULL_SCALE)


def merge_intervals(iv: list, gap: float = 0.0) -> list:
    """Sorted, joined intervals [[a, b], ...]: pieces closer than `gap` become one."""
    out: list = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def measure_quality(block: IQBlock) -> dict:
    """Quality of the raw samples of `block` (call before DC removal)."""
    if block.inherited_quality:
        return _inherit(block)
    fs, n = block.sample_rate_hz, len(block)
    clip = {"measured": bool(block.raw_adc), "samples": None, "pct": None, "peak": None, "slots_pct": None, "intervals_ms": []}
    if block.raw_adc and n:
        idx = np.flatnonzero(clipped_mask(block.samples))
        slot = max(1, int(SLOT_S * fs))
        slots = np.unique(idx // slot)
        iv = merge_intervals([[s * slot, min(n, (s + 1) * slot)] for s in slots.tolist()])
        clip.update(samples=int(len(idx)), pct=round(100 * len(idx) / n, 5),
                    peak=round(float(max(np.abs(block.samples.real).max(), np.abs(block.samples.imag).max())), 4),
                    slots_pct=round(100 * len(slots) / max(1, int(np.ceil(n / slot))), 3), n_intervals=len(iv),
                    intervals_ms=[[round(1e3 * a / fs, 3), round(1e3 * b / fs, 3)] for a, b in iv[:MAX_LISTED]])
    gaps = [{**g, "t_ms": round(1e3 * g["sample"] / fs, 4)} for g in block.gaps]
    issues = []
    if clip["samples"]:
        issues.append(f"{clip['pct']:g} % of the samples clipped, in {clip['slots_pct']:g} % of the 1 ms slots")
    if gaps:
        issues.append(f"{len(gaps)} discontinuit{'y' if len(gaps) == 1 else 'ies'} in the samples")
    if clip["measured"] and not block.gaps_known:
        issues.append("lost samples not known: this source does not record them")
    state = "degraded" if gaps or (clip["pct"] or 0) > CLIP_WARN_PCT else \
        "good" if block.gaps_known and clip["measured"] else "unknown"
    return {"state": state, "samples": n, "duration_s": round(n / fs, 6), "clipping": clip,
            "continuity": "broken" if gaps else ("continuous" if block.gaps_known else "unknown"),
            "discontinuities": gaps[:MAX_LISTED], "n_discontinuities": len(gaps), "issues": issues, "inherited": False}


def _inherit(block: IQBlock) -> dict:
    """The parent capture's quality, its times moved to the part of the file this block covers
    (counts and percentages stay the whole parent's; `inherited` says so)."""
    q = block.inherited_quality
    t0 = 1e3 * block.start_index / block.sample_rate_hz
    t1 = t0 + 1e3 * len(block) / block.sample_rate_hz
    iv = [[round(max(a, t0) - t0, 3), round(min(b, t1) - t0, 3)] for a, b in q["clipping"].get("intervals_ms", []) if a < t1 and b > t0]
    gaps = [{**g, "t_ms": round(g["t_ms"] - t0, 4)} for g in q.get("discontinuities", []) if t0 <= g["t_ms"] < t1]
    return {**q, "clipping": {**q["clipping"], "intervals_ms": iv}, "discontinuities": gaps, "inherited": True}


def touched(t0_ms: float, t1_ms: float, quality: dict) -> dict:
    """Does [t0, t1] (ms into the capture) contain clipped samples or a discontinuity?"""
    clip = any(a < t1_ms and b > t0_ms for a, b in (quality.get("clipping") or {}).get("intervals_ms", []))
    gap = any(t0_ms <= g["t_ms"] < t1_ms for g in quality.get("discontinuities", []))
    return {"clipped": clip, "gap": gap}
