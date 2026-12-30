"""Real recordings -> verified, labelled examples (Phase 4 step 6).

Workflow (docs/pilot_session_1.md):
  1. record with Tayf (raw SigMF) or save an Inspector observation (channel SigMF);
  2. `check()` measures it: clipping, ADC level, and the Signal Inspector at the signal's
     frequency/width (found? SNR, OBW, timing);
  3. `annotate()` writes the label into the recording's .sigmf-meta as a SigMF annotation,
     with the session ID, the source and its configuration, the condition (source on/off,
     empty band, 50 ohm load), the source-off twin, the measured evidence and a quality verdict;
     one row per label also goes to data/real/labels.csv;
  4. `build_dataset()` cuts every labelled span into 4096-sample channel snippets the way
     tayf.ml.spec defines an example (signal at 0 Hz, channel ~5x its OBW), at most
     PER_RECORDING per label, in the synthetic dataset's format (index.jsonl + iq_<label>.npy),
     so tayf.ml.dataset.load / extract_features work unchanged. group = session.

Nothing here trains or changes a model.
"""
from __future__ import annotations

import csv
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..core.sigmf_io import SigMFRecording, meta_path_for
from ..dsp.inspect import inspect
from ..dsp.preprocess import DATASET_V1, cut
from ..store.files import CONDITIONS, HELD_OUT
from ..store.layout import parse_session
from .labels import MOD_CLASSES
from .spec import CHANNEL_OVERSAMPLE, SNIPPET_LEN

MAX_READ_S = 2.0              # seconds read per check / per label (enough for >= 50 snippets)
MAX_READ_SAMPLES = 20_000_000
CHANNEL_RATIO = 4.0           # snippet sample rate / OBW (spec allows 3-8; synthetic examples use 3.5-5.5)
PER_RECORDING = 50            # snippets per labelled span at most (one recording must not dominate)
SNIPPET_MIN_SNR_DB = 3.0      # signal snippets: in-band SNR estimate needed to keep one (skips gaps between bursts)
QUALITY = {"clip_pct_max": 0.01, "adc_dbfs": (-30.0, -12.0), "snr_min_db": 10.0}
AUTO = "auto"                  # labels.csv of the file's own session folder


def session_folder_of(path: str | Path) -> Path | None:
    """sessions/<id>/ (or unsorted/) holding a recording or capture: <folder>/recordings|captures/<file>."""
    p = Path(path).resolve()
    if p.parent.name in ("recordings", "captures"):
        return p.parent.parent
    return None


def session_id_of(path: str | Path) -> str | None:
    f = session_folder_of(path)
    if f is None or f.parent.name != "sessions":
        return None
    try:
        parse_session(f.name)
        return f.name
    except ValueError:
        return None


LABEL_COLUMNS = ["file", "kind", "label", "condition", "frequency_MHz", "width_kHz", "from_s", "to_s", "distance_m",
                 "source", "config", "twin", "verified", "quality", "reasons", "snr_dB", "obw_kHz",
                 "antenna", "lna_dB", "vga_dB", "labelled",
                 "recording_id", "segment_id", "sample_start", "sample_end", "freq_lower_Hz", "freq_upper_Hz"]
# Only labels, i.e. what a person states about a source, with "verified" yes or no. What the model says
# (tayf:prediction in a capture, predicted_* in the database) never enters this table or the annotations.


def _segment_of(meta: dict, sample: int) -> str | None:
    caps = [c for c in meta.get("captures", []) if c.get("core:sample_start", 0) <= sample]
    return max(caps, key=lambda c: c.get("core:sample_start", 0)).get("tayf:segment_id") if caps else None


def write_labels_csv(folder: str | Path) -> Path:
    """Regenerate <session>/labels.csv from the labels inside the session's files (the files are
    the truth; the table is a readable copy, rewritten after every label)."""
    folder = Path(folder)
    rows = []
    for kind in ("recordings", "captures"):
        for meta_path in sorted((folder / kind).glob("*.sigmf-meta")):
            meta = json.loads(meta_path.read_text())
            g = meta.get("global", {})
            for a in meta.get("annotations", []):
                if not (a.get("core:label") and a.get("tayf:session")):     # Tayf labels only (not e.g. synthetic truth)
                    continue
                fs = g.get("core:sample_rate") or 1
                ev = a.get("tayf:evidence") or {}
                lo, hi = a.get("core:freq_lower_edge"), a.get("core:freq_upper_edge")
                rows.append([meta_path.name.removesuffix(".sigmf-meta"), kind[:-1], a["core:label"], a.get("tayf:condition"),
                             round((lo + hi) / 2e6, 6) if lo else None, round((hi - lo) / 1e3, 1) if lo else None,
                             round(a.get("core:sample_start", 0) / fs, 3),
                             round((a.get("core:sample_start", 0) + a.get("core:sample_count", 0)) / fs, 3),
                             a.get("tayf:distance_m"), a.get("tayf:source_device"), a.get("tayf:config"), a.get("tayf:twin"),
                             a.get("tayf:label_verified"), a.get("tayf:quality"), "; ".join(a.get("tayf:quality_reasons") or []),
                             ev.get("snr_db"), round(ev["obw_hz"] / 1e3, 1) if ev.get("obw_hz") else None,
                             g.get("tayf:antenna_id"), g.get("tayf:lna_gain_db"), g.get("tayf:vga_gain_db"), a.get("tayf:labelled"),
                             g.get("tayf:recording_id"), _segment_of(meta, a.get("core:sample_start", 0)), a.get("core:sample_start", 0),
                             a.get("core:sample_start", 0) + a.get("core:sample_count", 0), lo, hi])
    out = folder / "labels.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(LABEL_COLUMNS)
        w.writerows(rows)
    return out


def _open(path: str | Path) -> SigMFRecording:
    p = Path(path)
    return SigMFRecording.open(p if p.name.endswith(".sigmf-meta") else meta_path_for(p))


def read_span(path: str | Path, t0_s: float = 0.0, t1_s: float | None = None, max_s: float = MAX_READ_S):
    """(complex64 samples, sample rate, centre frequency of their segment) for a time span,
    at most max_s / MAX_READ_SAMPLES, never across a retune."""
    rec = _open(path)
    fs = rec.settings.sample_rate_hz
    a = int(t0_s * fs)
    b = rec.n_samples if t1_s is None else min(rec.n_samples, int(t1_s * fs))
    b = min(b, a + int(max_s * fs), a + MAX_READ_SAMPLES)
    for cap in rec.meta.get("captures", [])[1:]:                 # stop at the next segment
        s0 = int(cap.get("core:sample_start", 0))
        if a < s0 < b:
            b = s0
    blk = rec.read(a, b - a)
    return blk.samples, fs, blk.center_freq_hz


def flat_channel(x: np.ndarray, fs: float, offset_hz: float, fs_out: float) -> tuple[np.ndarray, float]:
    """The signal's channel at ~fs_out with a FLAT noise floor up to its edges, like the synthetic
    examples (an FFT cut without the Inspector channelizer's edge taper: the taper makes the
    channel edges look like a lower noise floor and the features read every snippet as a strong
    signal). One FFT of the whole span; the circular ringing of the sharp cut stays at the span ends."""
    return cut(x, fs, offset_hz, DATASET_V1, fs_out=fs_out)


def check(path: str | Path, f_hz: float, bw_hz: float, t0_s: float = 0.0, t1_s: float | None = None) -> dict:
    """Measurements behind a label: receiver health over the span + the Inspector at f_hz/bw_hz."""
    x, fs, fc = read_span(path, t0_s, t1_s)
    if abs(f_hz - fc) > 0.45 * fs:
        raise ValueError(f"{f_hz / 1e6:.4f} MHz is outside the trusted span of this recording "
                         f"({(fc - 0.45 * fs) / 1e6:.3f}-{(fc + 0.45 * fs) / 1e6:.3f} MHz)")
    rec = _open(path)
    raw_scale = rec.datatype in ("ci8", "cu8", "ci16_le")       # ADC samples (not a processed channel)
    clip = float(np.mean(np.maximum(np.abs(x.real), np.abs(x.imag)) >= 127 / 128 - 1e-6) * 100) if raw_scale else None
    xc = x - x.mean()
    adc = float(10 * np.log10(np.mean(np.abs(xc) ** 2) + 1e-30)) if raw_scale else None
    r = inspect(x, fs, f_hz - fc, bw_hz)
    b = r.bursts
    ev = {"checked": datetime.now(timezone.utc).isoformat(timespec="seconds"), "span_s": round(len(x) / fs, 3),
          "clip_pct": None if clip is None else round(clip, 4), "adc_dbfs": None if adc is None else round(adc, 1),
          "signal_found": bool(r.signal_found),
          # the snippet channel (CHANNEL_RATIO x the width) must not contain the LO's DC spike
          "lo_in_channel": bool(raw_scale and abs(f_hz - fc) < CHANNEL_RATIO * bw_hz / 2 + 0.002 * fs),
          "channel_ratio_possible": round(min(CHANNEL_RATIO, fs / max(bw_hz, 1.0)), 2)}
    if r.signal_found:
        ev.update({"f_center_hz": round(r.f_center_hz + fc, 1), "obw_hz": round(r.obw_hz, 1),
                   "bw26_hz": round(r.bw26_hz, 1), "snr_db": round(r.snr_db, 1),
                   "continuous": b.continuous, "bursts": b.count, "burst_unit": b.unit,
                   "burst_ms_median": b.length_ms.get("median"), "duty": round(b.duty, 3),
                   "carrier_fraction": round(r.carrier_fraction, 3),
                   "hints": [h["name"] if isinstance(h, dict) else str(h) for h in r.hints],
                   "warnings": [w for w in (r.width_warning, r.span_warning) if w]})
    return ev


def _verdict(ev: dict, condition: str, twin_ev: dict | None, verified: bool = True) -> tuple[str, list[str]]:
    """'good' or 'check' + the reasons; label evidence that a reviewer can read."""
    why, ok = [], True
    if not verified:
        ok = False; why.append("label not verified (source not under our control)")
    if ev["clip_pct"] is not None:
        if ev["clip_pct"] > QUALITY["clip_pct_max"]:
            ok = False; why.append(f"clipping {ev['clip_pct']} %")
        else:
            why.append("no clipping")
        lo, hi = QUALITY["adc_dbfs"]
        if not lo <= ev["adc_dbfs"] <= hi:
            why.append(f"ADC level {ev['adc_dbfs']} dBFS outside {lo}..{hi} (noted, not failed)")
    if ev.get("lo_in_channel"):
        ok = False; why.append("the channel contains the LO (HackRF DC spike): pick a span away from the tuned frequency")
    if ev.get("channel_ratio_possible", CHANNEL_RATIO) < CHANNEL_OVERSAMPLE[0]:
        ok = False; why.append(f"only {ev['channel_ratio_possible']}x oversampling possible at this sample rate "
                                f"(examples need >= {CHANNEL_OVERSAMPLE[0]}x): out of spec")
    if condition == "source on":
        if not ev["signal_found"]:
            ok = False; why.append("Inspector: no reliable signal")
        elif ev["snr_db"] < QUALITY["snr_min_db"]:
            ok = False; why.append(f"SNR {ev['snr_db']} dB < {QUALITY['snr_min_db']} (low-SNR set)")
        else:
            why.append(f"SNR {ev['snr_db']} dB, OBW {ev['obw_hz'] / 1e3:.1f} kHz")
        if ev.get("warnings"):
            ok = False; why.append("width/span warning")
        if twin_ev is not None:
            if twin_ev["signal_found"]:
                ok = False; why.append("source-off twin still shows a signal")
            else:
                why.append("source-off twin empty")
        else:
            why.append("no source-off twin")
    else:
        if ev["signal_found"]:
            ok = False; why.append(f"'{condition}' but the Inspector finds a signal ({ev.get('snr_db')} dB)")
        else:
            why.append("Inspector: no signal (as expected)")
    return ("good" if ok else "check"), why


def annotate(path: str | Path, label: str, session: str | None, f_hz: float, bw_hz: float, condition: str | None = None,
             source: str = "", config: str = "", t0_s: float = 0.0, t1_s: float | None = None,
             twin: str | Path | None = None, distance_m: float | None = None, family: str | None = None,
             notes: str = "", verified: bool = True, labels_csv: str | Path | None = AUTO) -> dict:
    """Check the span and write a label annotation (SigMF core + tayf: fields) into the meta file.
    verified=False: the label is a belief, not proven by a controlled source (e.g. someone else's
    router); such spans are kept for looking at but never count as 'good'.

    session: None = the session of the folder the file is in (data/sessions/<id>/...); given, it
    must match that folder. condition, source and distance_m default to what was said about the recording
    when it was named (tayf:details; else "source on"). labels_csv: AUTO = regenerate the session's labels.csv; a path =
    append one row there (tests); None = no table."""
    own = session_id_of(path)
    if session is None:
        if own is None:
            raise ValueError("This file is not inside a session folder: give the session ID")
        session = own
    elif own is not None and own != session:
        raise ValueError(f"This file belongs to session {own}, not {session}")
    parse_session(session)
    said = _open(path).meta["global"].get("tayf:details") or {}
    condition = condition or said.get("condition") or "source on"
    source = source or said.get("source") or ""
    distance_m = said.get("distance_m") if distance_m is None else distance_m
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    if label not in MOD_CLASSES and label not in HELD_OUT:
        raise ValueError(f"label {label!r}: a class ({', '.join(MOD_CLASSES)}) or a held-out label ({', '.join(HELD_OUT)})")
    if condition != "source on" and label != "Noise":
        raise ValueError("source-off / empty-band / 50 ohm spans are labelled Noise")
    ev = check(path, f_hz, bw_hz, t0_s, t1_s)
    twin_ev = check(twin, f_hz, bw_hz) if twin else None
    quality, why = _verdict(ev, condition, twin_ev, verified)
    rec = _open(path)
    fs = rec.settings.sample_rate_hz
    a = int(t0_s * fs)
    n = (rec.n_samples if t1_s is None else min(rec.n_samples, int(t1_s * fs))) - a
    ann = {"core:sample_start": a, "core:sample_count": n,
           "core:freq_lower_edge": f_hz - bw_hz / 2, "core:freq_upper_edge": f_hz + bw_hz / 2,
           "core:label": label, "tayf:session": session, "tayf:condition": condition,
           "tayf:family": family, "tayf:source_device": source, "tayf:config": config,
           "tayf:twin": Path(twin).name.removesuffix(".sigmf-meta") if twin else None,
           "tayf:twin_id": _open(twin).recording_id if twin else None,
           "tayf:distance_m": distance_m, "tayf:evidence": ev, "tayf:twin_evidence": twin_ev,
           "tayf:label_verified": verified, "tayf:quality": quality, "tayf:quality_reasons": why, "tayf:notes": notes,
           "tayf:labelled": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    meta = json.loads(rec.meta_path.read_text())
    keep = [x for x in meta.get("annotations", [])          # re-labelling the same span replaces it
            if not (x.get("core:sample_start") == a and x.get("core:freq_lower_edge") == ann["core:freq_lower_edge"])]
    meta["annotations"] = sorted(keep + [ann], key=lambda x: x.get("core:sample_start", 0))
    exts = meta["global"].setdefault("core:extensions", [])
    if not any(e.get("name") == "tayf" for e in exts):
        exts.append({"name": "tayf", "version": "0.1.0", "optional": True})
    sessions = sorted({x.get("tayf:session") for x in meta["annotations"] if x.get("tayf:session")})
    meta["global"]["tayf:sessions"] = sessions
    rec.meta_path.write_text(json.dumps(meta, indent=2))
    if labels_csv == AUTO:
        f = session_folder_of(rec.meta_path)
        if f is not None:
            write_labels_csv(f)
    elif labels_csv:
        p = Path(labels_csv)
        p.parent.mkdir(parents=True, exist_ok=True)
        new = not p.exists()
        with open(p, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["labelled", "session", "recording", "label", "condition", "f_mhz", "bw_khz", "t0_s", "t1_s",
                            "source", "config", "twin", "distance_m", "lna", "vga", "antenna", "quality", "reasons"])
            s = rec.settings
            w.writerow([ann["tayf:labelled"], session, rec.name, label, condition, f_hz / 1e6, bw_hz / 1e3, t0_s, t1_s,
                        source, config, ann["tayf:twin"], distance_m, s.lna_gain_db, s.vga_gain_db, s.antenna_id,
                        quality, "; ".join(why)])
    return ann


def labelled(paths) -> list[tuple[Path, dict]]:
    """(meta path, annotation) for every label annotation in the given recordings/observations."""
    out = []
    for p in paths:
        rec = _open(p)
        for ann in rec.meta.get("annotations", []):
            if ann.get("tayf:session") and ann.get("core:label"):
                out.append((rec.meta_path, ann))
    return out


def build_dataset(paths, out_dir: str | Path, per_recording: int = PER_RECORDING, include_check: bool = True,
                  progress=print) -> dict:
    """Cut every labelled span of `paths` into snippets (tayf.ml.spec) -> out_dir in the dataset format.
    include_check=False keeps only spans whose quality verdict is 'good'."""
    from .features import extract
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    per_label: dict[str, list[np.ndarray]] = {}
    metas: dict[str, list[dict]] = {}
    for meta_path, ann in labelled(paths):
        q = ann.get("tayf:quality", "check")
        if q != "good" and not include_check:
            continue
        rec = _open(meta_path)
        fs0 = rec.settings.sample_rate_hz
        a, n = int(ann["core:sample_start"]), int(ann["core:sample_count"])
        lo, hi = ann["core:freq_lower_edge"], ann["core:freq_upper_edge"]
        label, ev = ann["core:label"], ann.get("tayf:evidence", {})
        f0 = ev.get("f_center_hz") or (lo + hi) / 2
        width = ev.get("obw_hz") or (hi - lo)
        need_s = 2.0 * per_recording * SNIPPET_LEN / (CHANNEL_RATIO * width)    # narrow signals need a longer span
        x, fs, fc = read_span(meta_path, a / fs0, (a + n) / fs0, max_s=max(MAX_READ_S, need_s))
        y, fsc = flat_channel(x, fs, f0 - fc, CHANNEL_RATIO * width)
        ratio = fsc / width
        cands = []
        for k in range(len(y) // SNIPPET_LEN):
            z = y[k * SNIPPET_LEN:(k + 1) * SNIPPET_LEN]
            if label != "Noise":
                snr = extract(z, fsc)["snr_est_db"]
                if snr < SNIPPET_MIN_SNR_DB:
                    continue
            cands.append(k)
        pick = [cands[int(i)] for i in np.linspace(0, len(cands) - 1, min(per_recording, len(cands)))] if cands else []
        s = rec.settings
        for j, k in enumerate(pick):
            z = y[k * SNIPPET_LEN:(k + 1) * SNIPPET_LEN].astype(np.complex64)
            pw = float(np.mean(np.abs(z) ** 2))
            per_label.setdefault(label, []).append(z / np.sqrt(pw + 1e-30))
            metas.setdefault(label, []).append({
                "id": f"real-{ann['tayf:session']}-{rec.name}-{int(lo / 1e3)}k-{k:04d}", "source": "real",
                "label": label, "group": ann["tayf:session"], "split": "real", "fs_hz": float(fsc), "n": SNIPPET_LEN,
                "snr_db": None, "obw_hz": float(width), "level_dbfs": round(10 * np.log10(pw + 1e-30), 1),
                "airtime": None, "seed": 0, "family": ann.get("tayf:family"),
                "params": {"recording": rec.name, "condition": ann.get("tayf:condition"), "quality": q,
                           "label_verified": ann.get("tayf:label_verified", True),
                           "f_hz": float(f0), "t_s": round((a + k * SNIPPET_LEN * fs / fsc) / fs0, 4),
                           "channel_ratio": round(ratio, 2), "in_spec": bool(ratio >= CHANNEL_OVERSAMPLE[0]),
                           "inspector_snr_db": ev.get("snr_db"),
                           "source_device": ann.get("tayf:source_device"), "config": ann.get("tayf:config"),
                           "lna": s.lna_gain_db, "vga": s.vga_gain_db, "antenna": s.antenna_id, "hw": s.hardware},
                "impairments": {}})
        if progress:
            progress(f"  {rec.name} {label} ({ann.get('tayf:condition')}, {q}): {len(pick)} snippets of {len(cands)} usable")
    counts = {}
    with open(out / "index.jsonl", "w", encoding="utf-8") as fh:
        for label, rows in metas.items():
            for m in rows:
                fh.write(json.dumps(m) + "\n")
            arr = np.stack([np.stack([z.real, z.imag], -1) for z in per_label[label]]).astype(np.float16)
            np.save(out / f"iq_{label}.npy", arr)
            counts[label] = len(rows)
    info = {"version": "real-1", "source": "real", "snippet_len": SNIPPET_LEN, "per_recording": per_recording,
            "channel_ratio": CHANNEL_RATIO, "counts": counts,
            "sessions": sorted({m["group"] for rows in metas.values() for m in rows}),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seconds": round(time.time() - t_start, 1)}
    (out / "info.json").write_text(json.dumps(info, indent=2))
    return info
