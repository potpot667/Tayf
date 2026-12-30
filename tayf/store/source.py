"""The exact raw samples behind an observation.

An observation keeps a filtered channel, but what it was measured on are raw samples: a stretch of a recording, or
the block taken from the live stream (kept as its own file in captures/raw/). The link is
    recording ID + segment ID + first sample + one past the last + SHA-256 of those samples' bytes.
IDs, not names, so it survives renames and moves; the hash proves on every read that they are the same samples.
Stored in the database (observations.raw_*) and in the capture's own header (tayf:source).

A live observation made while recording also knows where its samples are in that recording (`in_recording`):
open_recording() gives the whole file and the place in it, for anything longer than the observation itself.
An observation made from a saved capture (a filtered channel) is linked to the raw samples behind that capture.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from ..core.models import IQBlock
from ..core.sigmf_io import SigMFRecording


class SourceError(LookupError):
    """The raw samples of an observation are not available, and why."""


def describe(rec: SigMFRecording, start: int, end: int, kind: str) -> dict:
    """The link to samples start .. end-1 of a recording. kind: 'recording' or 'live capture'."""
    first, last = rec.segment_at(start), rec.segment_at(end - 1)
    out = {"kind": kind, "recording_id": rec.recording_id, "segment_id": first["id"], "sample_start": int(start),
           "sample_end": int(end), "sample_count": int(end - start), "sha256": hashlib.sha256(rec.raw_bytes(start, end)).hexdigest()}
    if last["index"] != first["index"]:                  # the settings changed inside: say so, never hide it
        out["also_in_segment"] = last["id"]
    return out


def find(store, layout, recording_id: str) -> list[Path]:
    """Files with this permanent ID: where the database says, else every header in Tayf's folders."""
    known = []
    for p in store.recording_paths(recording_id):
        try:
            if json.loads(p.read_text())["global"].get("tayf:recording_id", recording_id) == recording_id:
                known.append(p)
        except (OSError, ValueError, KeyError):
            continue
    if known:
        return known
    return [p for d in layout.recording_folders() for p in sorted(d.glob("*.sigmf-meta")) if recording_id in p.read_text()
            and json.loads(p.read_text())["global"].get("tayf:recording_id") == recording_id]


def open_source(store, layout, oid: int) -> tuple[SigMFRecording, dict]:
    """(recording, observation row) after checking that the samples are the ones that were measured."""
    o = store.observation(oid)
    if o is None:
        raise SourceError(f"There is no observation #{oid}")
    if o["raw_link"] not in ("recording", "live capture"):
        raise SourceError(o["raw_note"] or "The raw samples of this observation were not kept")
    return _open_checked(store, layout, o["raw_recording_id"], o["raw_sample_start"], o["raw_sample_end"], o["raw_sha256"]), o


def _open_checked(store, layout, recording_id: str, start: int, end: int, sha256: str) -> SigMFRecording:
    files = find(store, layout, recording_id)
    if not files:
        raise SourceError(f"The recording {recording_id} is gone (deleted, or moved out of Tayf's data folder)")
    for p in files:
        try:
            rec = SigMFRecording.open(p)
            if hashlib.sha256(rec.raw_bytes(start, end)).hexdigest() == sha256:
                return rec
        except (OSError, ValueError):
            continue
    raise SourceError(f"{files[0].name}: these are not the samples that were measured (the data file was changed)")


def open_recording(store, layout, oid: int) -> tuple[SigMFRecording, int, int]:
    """The full recording an observation belongs to, and where in it: (recording, first sample, one past the last)."""
    o = store.observation(oid)
    if o is None:
        raise SourceError(f"There is no observation #{oid}")
    if o["in_recording_id"]:
        a = o["in_recording_start"]
        b = a + o["raw_sample_end"] - o["raw_sample_start"]
        return _open_checked(store, layout, o["in_recording_id"], a, b, o["raw_sha256"]), a, b
    if o["raw_link"] == "live capture":
        raise SourceError("Made live with no recording running: only the inspected samples were kept")
    rec, o = open_source(store, layout, oid)
    return rec, o["raw_sample_start"], o["raw_sample_end"]


def behind_capture(store, layout, cap: SigMFRecording, start: int, count: int) -> tuple[dict | None, str]:
    """(link or None, note) for samples of a saved capture: the raw samples that channel was cut from. The channel
    runs at a lower rate, so the raw stretch is rounded outwards to whole channel samples."""
    g = cap.meta["global"]
    what = f"Measured on the filtered channel of capture #{g.get('tayf:observation_id')}" if g.get("tayf:observation_id") else \
        f"Measured on the filtered channel {cap.name}"
    s = g.get("tayf:source") or {}
    if s.get("kind") not in ("recording", "live capture"):
        return None, f"{what}, whose raw samples were not kept"
    try:
        raw = _open_checked(store, layout, s["recording_id"], s["sample_start"], s["sample_end"], s["sha256"])
    except SourceError as e:
        return None, f"{what}; its raw samples are not available: {e}"
    ratio = raw.settings.sample_rate_hz / cap.settings.sample_rate_hz
    a = s["sample_start"] + math.floor(start * ratio)
    b = min(s["sample_end"], s["sample_start"] + math.ceil((start + count) * ratio))
    out = describe(raw, a, b, s["kind"])
    if s.get("in_recording"):
        r = s["in_recording"]
        k = r["sample_start"] - s["sample_start"]
        out["in_recording"] = {**r, "sample_start": a + k, "sample_end": b + k}
    return out, f"{what}; these are the raw samples it was cut from"


def read(store, layout, oid: int) -> IQBlock:
    """The raw samples of an observation, exactly those that were measured."""
    rec, o = open_source(store, layout, oid)
    return rec.read(o["raw_sample_start"], o["raw_sample_end"] - o["raw_sample_start"])


def status(store, layout, oid: int) -> dict:
    """The link and whether it holds right now."""
    o = store.observation(oid)
    if o is None:
        raise KeyError(f"There is no observation #{oid}")
    out = {"observation_id": oid, "kind": o["raw_link"], "recording_id": o["raw_recording_id"], "segment_id": o["raw_segment_id"],
           "sample_start": o["raw_sample_start"], "sample_end": o["raw_sample_end"], "note": o["raw_note"],
           "freq_lower_hz": o["freq_lower_hz"], "freq_upper_hz": o["freq_upper_hz"], "edges_basis": o["edges_basis"],
           "center_hz": o["center_freq_hz"], "width_hz": o["bandwidth_hz"], "available": False, "file": None, "reason": None}
    try:
        rec, _ = open_source(store, layout, oid)
        out.update(available=True, file=str(rec.meta_path))
    except SourceError as e:
        out["reason"] = str(e)
    full = {"available": False, "file": None, "recording_id": None, "sample_start": None, "sample_end": None, "reason": None}
    try:
        rec, a, b = open_recording(store, layout, oid)
        full.update(available=True, file=str(rec.meta_path), recording_id=rec.recording_id, sample_start=a, sample_end=b)
    except SourceError as e:
        full.update(recording_id=o["in_recording_id"], reason=str(e))
    return {**out, "full_recording": full}
