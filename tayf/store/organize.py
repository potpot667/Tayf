"""One-off: move the files of the old flat layout (data/recordings, data/observations) into the
session layout of tayf/store/layout.py, rename them, write their metadata and update the database.

    python -m tayf data-organize            # dry run: prints the plan, changes nothing
    python -m tayf data-organize --apply    # backs up the database, then does it

Session of each file: an explicit rule list (RULES: UTC time ranges -> session ID, for sittings
whose ID the user chose), else <local date>-home-<antenna>. Synthetic recordings go to test-signals/.
"""
from __future__ import annotations

import json
import re
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from ..core.sigmf_io import SigMFRecording
from .layout import Layout, freq_tag, stamp

# (UTC start, UTC end, session ID, antenna, remarks)
RULES = [
    ("2026-11-16T21:00:00", "2026-11-16T23:59:59", "16-11-2026-home-whip-window", "whip-5dbi",
     "Whip by the window. FM 98 and 101 MHz (10 MS/s); 315.4 MHz with no key press (twin / noise); "
     "key-fob presses at 0.5 m, 1 m and far (across the room or the other room, not recorded which)."),
]
ANTENNA_WORD = {"whip-5dbi": "whip", "duck-8dbi": "duck", "telescopic": "telescopic"}


def _utc(s: str) -> datetime:
    t = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _session_for(t_utc: datetime, antenna: str | None) -> tuple[str, str | None, str]:
    for a, b, sid, ant, remarks in RULES:
        if _utc(a) <= t_utc <= _utc(b):
            return sid, ant, remarks
    word = ANTENNA_WORD.get(antenna or "", "unknownantenna")
    return f"{t_utc.astimezone():%d-%m-%Y}-home-{word}", antenna, "Moved from the old flat layout (2026-11-17)."


def plan(root: str | Path) -> list[dict]:
    lay = Layout(root)
    db = sqlite3.connect(lay.root / "tayf.db")
    db.row_factory = sqlite3.Row
    steps = []
    for meta in sorted((lay.root / "recordings").glob("*.sigmf-meta")):
        rec = SigMFRecording.open(meta)
        g = rec.meta["global"]
        t = rec.start_time if rec.start_time.tzinfo else rec.start_time.replace(tzinfo=timezone.utc)
        if (g.get("core:hw") or "") == "synthetic":
            steps.append({"kind": "test signal", "src_meta": meta, "src_data": rec.data_path,
                          "dst": lay.test_signals / rec.name.removesuffix(".bin"), "session": None})
            continue
        m = re.search(r"_(\d+)kHz$", rec.name)
        tuned = int(m.group(1)) * 1e3 if m else rec.settings.center_freq_hz
        sid, ant, remarks = _session_for(t, g.get("tayf:antenna_id"))
        dst = lay.sessions / sid / "recordings" / f"{stamp(t)}_{freq_tag(tuned)}"
        steps.append({"kind": "recording", "src_meta": meta, "src_data": rec.data_path, "dst": dst,
                      "session": sid, "antenna": ant, "remarks": remarks, "tuned_hz": tuned, "old": rec.name})
    for meta in sorted((lay.root / "observations").glob("*.sigmf-meta")):
        oid = int(re.search(r"obs_(\d+)_", meta.name).group(1))
        row = db.execute("SELECT * FROM observations WHERE id = ?", (oid,)).fetchone()
        if row is None:
            steps.append({"kind": "orphan capture (no database row): left in place", "src_meta": meta, "dst": None, "session": None})
            continue
        settings = json.loads(row["settings_json"] or "{}")
        t = _utc(row["time"])
        sid, ant, remarks = _session_for(t, settings.get("antenna_id"))
        dst = lay.sessions / sid / "captures" / f"{stamp(t)}_{freq_tag(row['center_freq_hz'])}_obs{oid:03d}"
        steps.append({"kind": "capture", "src_meta": meta, "src_data": meta.with_name(meta.name.replace(".sigmf-meta", ".sigmf-data")),
                      "dst": dst, "session": sid, "antenna": ant, "remarks": remarks, "obs_id": oid,
                      "r": {**json.loads(row["measurements_json"] or "{}"), "settings": settings}, "origin": row["origin"],
                      "old": meta.name.removesuffix(".sigmf-meta")})
    db.close()
    return steps


def apply(root: str | Path, steps: list[dict], log=print) -> None:
    lay = Layout(root)
    lay.backups.mkdir(parents=True, exist_ok=True)
    backup = lay.backups / f"tayf_{datetime.now():%Y-%m-%d_%H-%M-%S}_before-organize.db"
    shutil.copy2(lay.root / "tayf.db", backup)
    log(f"database backed up to {backup}")
    for old in lay.root.glob("tayf_backup_*.db"):
        old.replace(lay.backups / old.name)
    db = sqlite3.connect(lay.root / "tayf.db")
    for s in steps:
        if s["dst"] is None:
            continue
        if s.get("session"):
            lay.ensure_session(s["session"], s.get("antenna"), s.get("remarks", ""))
        dst_meta = s["dst"].with_name(s["dst"].name + ".sigmf-meta")
        dst_data = s["dst"].with_name(s["dst"].name + ".sigmf-data")
        dst_meta.parent.mkdir(parents=True, exist_ok=True)
        meta = json.loads(Path(s["src_meta"]).read_text())
        meta["global"].pop("core:dataset", None)                    # raw .bin imports become a normal .sigmf-data
        Path(s["src_data"]).replace(dst_data)                       # data first: if it is locked, nothing changed yet
        dst_meta.write_text(json.dumps(meta, indent=2))
        Path(s["src_meta"]).unlink()
        if s["kind"] == "recording":
            m = json.loads(dst_meta.read_text())
            m["global"].update({**lay.session_tags(s["session"], "recording"), "tayf:tuned_hz": s["tuned_hz"],
                                "tayf:old_name": s["old"]})
            dst_meta.write_text(json.dumps(m, indent=2))
        elif s["kind"] == "capture":
            lay.describe_capture(dst_meta, s["r"], s["origin"], s["obs_id"], s["session"])
            m = json.loads(dst_meta.read_text())
            m["global"]["tayf:old_name"] = s["old"]
            dst_meta.write_text(json.dumps(m, indent=2))
            db.execute("UPDATE observations SET iq_meta_path = ? WHERE id = ?", (str(dst_meta.resolve()), s["obs_id"]))
        old_meta = str(Path(s["src_meta"]).resolve())
        db.execute("UPDATE recordings SET meta_path = ?, name = ? WHERE meta_path = ?",
                   (str(dst_meta.resolve()), dst_meta.name.removesuffix(".sigmf-meta"), old_meta))
        log(f"  {s['kind']:12s} {Path(s['src_meta']).name}  ->  {dst_meta.relative_to(lay.root)}")
    db.commit()
    db.close()
    # receiver: dated profiles into receiver/history/
    hist = lay.receiver / "history"
    for p in list(lay.receiver.glob("profile_*.json")):
        hist.mkdir(parents=True, exist_ok=True)
        p.replace(hist / p.name)
    # empty old folders
    for name in ("recordings", "observations", "real", "session_iq"):
        d = lay.root / name
        if d.exists() and not any(d.iterdir()):
            d.rmdir()
            log(f"  removed empty folder {name}/")
