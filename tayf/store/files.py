"""Naming, describing, moving and deleting recording files.

The folder says where and with which setup; the file name says what was recorded:

    2026-12-26_10-31-52_98.000MHz_fm-band.sigmf-meta
    <local start time>_<tuned frequency>_<your name>

Time and frequency always stay in front: files sort by time, and anything that looks a recording up by its
time keeps finding it after a rename. What the user says about the recording goes into its own header as
`tayf:details` (name, signal, condition, source, distance, remarks). That is a statement, not a label:
labels carry a frequency, a width and measured evidence, and are made by tayf.ml.real.annotate.

A rename or move keeps everything that points at the file in step: the database rows, the source-off twin
named in other files' labels, the session written in its own labels, both folders' labels.csv.
Deleting uses the Recycle Bin.
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path

from ..core.sigmf_io import SigMFRecording, write_json as _write_json
from .layout import Layout, freq_tag, parse_session, stamp

CONDITIONS = ("source on", "source off", "empty band", "50 ohm load")
HELD_OUT = ("DSSS", "OQPSK-HS", "4FSK-dPMR")    # real labels that are not classes of the model
DETAIL_KEYS = ("name", "signal", "condition", "source", "distance_m", "remarks")
MAX_NAME = 60
PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_[\d.]+MHz(?:_obs\d+)?)(?:_(.*))?$")
KEEP = object()                                 # "leave it as it is" (folder: None means unsorted; antenna: None means not known)


def slug(name: str | None) -> str:
    """'Key fob, 1 m' -> 'key-fob-1-m' (letters and digits of any language)."""
    return "-".join(re.findall(r"[^\W_]+", (name or "").lower()))[:MAX_NAME].strip("-")


def split_name(name: str) -> tuple[str | None, str]:
    """('2026-..._98.000MHz', 'fm-band') of a file name; (None, name) if it is not one of ours."""
    m = PREFIX_RE.match(name)
    return (m.group(1), m.group(2) or "") if m else (None, name)


def _data(meta_path: Path) -> Path:
    return meta_path.with_suffix(".sigmf-data")


def _trash(paths: list[Path]) -> None:
    from send2trash import send2trash
    send2trash([str(p) for p in paths if p.exists()])


class RecordingFiles:
    def __init__(self, layout: Layout, store, profile=lambda: None):
        self.layout, self.store, self.profile = layout, store, profile
        self._lock = threading.RLock()

    # ------------------------------------------------------------ looking
    def path(self, rid: int) -> Path:
        r = self.store.recording(rid)
        if r is None or not Path(r["meta_path"]).exists():
            raise KeyError("No such recording")
        return Path(r["meta_path"])

    def _managed(self, meta: Path) -> str:
        """Which kind of place a file is in; only Tayf's own folders are changed."""
        if meta.parent == self.layout.test_signals:
            return "test signal"
        if meta.parent.name == "raw" and meta.parent.parent.name == "captures":
            return "raw capture"
        if meta.parent.name in ("recordings", "captures") and self.layout.root in meta.parents:
            return meta.parent.name[:-1]
        return "outside"

    def brief(self, meta_path: str | Path) -> dict:
        """What the recordings list shows about one file."""
        p = Path(meta_path)
        g = json.loads(p.read_text())
        labels = [a for a in g.get("annotations", []) if a.get("tayf:session") and a.get("core:label")]
        kind = self._managed(p)
        chk = g["global"].get("tayf:check")
        return {"kind": kind, "details": g["global"].get("tayf:details"), "check": chk, "labels": len(labels),
                "named": bool(split_name(p.name.removesuffix(".sigmf-meta"))[1]) or kind in ("test signal", "outside", "raw capture"),
                "editable": kind == "recording", "deletable": kind in ("recording", "test signal", "raw capture")}

    def info(self, rid: int) -> dict:
        p = self.path(rid)
        rec = SigMFRecording.open(p)
        prefix, given = split_name(rec.name)
        return {"id": rid, "file": rec.name, "prefix": prefix or self._prefix(rec), "given": given if prefix else "",
                "folder": self.layout.session_of(p), "duration_s": rec.duration_s, "center_freq_hz": rec.settings.center_freq_hz,
                "mbytes": round(rec.data_path.stat().st_size / 1e6, 1), "antenna_id": rec.settings.antenna_id,
                "recording_id": rec.recording_id, "observations": self.store.observations_using(rec.recording_id),
                "twin_of": self.twin_users(rec.name), **self.brief(p)}

    def twin_users(self, name: str) -> list[str]:
        """Recordings whose labels name this file as their source-off twin."""
        out = []
        for m in self.layout.all_meta_files():
            text = m.read_text()
            if name in text and any(a.get("tayf:twin") == name for a in json.loads(text).get("annotations", [])):
                out.append(m.name.removesuffix(".sigmf-meta"))
        return out

    @staticmethod
    def _prefix(rec: SigMFRecording) -> str:
        return f"{stamp(rec.start_time)}_{freq_tag(rec.meta['global'].get('tayf:tuned_hz') or rec.settings.center_freq_hz)}"

    # ------------------------------------------------------------ quality
    def check(self, rid: int, again: bool = False) -> dict:
        """Measure the recording once (stored in its header) and judge it."""
        with self._lock:
            return self.check_file(self.path(rid), again)

    def check_file(self, p: Path, again: bool = False) -> dict:
        from ..receiver.recording_check import judge, measure
        rec = SigMFRecording.open(p)
        g = rec.meta["global"]
        m = None if again else (g.get("tayf:check") or {}).get("measured")
        c = judge(m or measure(rec, self.profile()), (g.get("tayf:details") or {}).get("condition"))
        if c != g.get("tayf:check"):
            g["tayf:check"] = c
            _write_json(p, rec.meta)
        return c

    # ------------------------------------------------------------ changing
    @staticmethod
    def clean_details(d: dict) -> dict:
        from ..ml.labels import MOD_CLASSES
        out = {k: d.get(k) for k in DETAIL_KEYS}
        for k in ("name", "signal", "condition", "source", "remarks"):
            out[k] = (str(out[k]).strip() or None) if out[k] is not None else None
        if out["condition"] and out["condition"] not in CONDITIONS:
            raise ValueError(f"condition must be one of: {', '.join(CONDITIONS)}")
        if out["signal"] and out["signal"] not in MOD_CLASSES and out["signal"] not in HELD_OUT and out["signal"] != "several":
            raise ValueError(f"unknown signal type {out['signal']!r}")
        if out["condition"] in ("empty band", "50 ohm load") and out["signal"] not in (None, "Noise"):
            raise ValueError("An empty band or a 50 ohm load holds only noise: choose Noise, or another condition")
        if out["distance_m"] is not None:
            out["distance_m"] = float(out["distance_m"])
            if not 0 <= out["distance_m"] < 1e6:
                raise ValueError("The distance must be zero or more, in metres")
        return out

    @staticmethod
    def _set_antenna(meta: dict, antenna: str | None, why: str | None) -> None:
        """What was on the connector, everywhere the header says it. None: not known (no guess)."""
        g = meta["global"]
        for d in (g, *meta.get("captures", [])):
            if antenna:
                d["tayf:antenna_id"] = antenna
            else:
                d.pop("tayf:antenna_id", None)
        for k in ("tayf:antenna_from", "tayf:antenna_note"):
            g.pop(k, None)
        if why:
            g["tayf:antenna_note"] = why

    def update(self, rid: int, details: dict | None = None, session=KEEP, antenna=KEEP, antenna_note: str | None = None) -> dict:
        """Name / describe a recording, say which antenna it was made with, and / or move it to another data folder."""
        with self._lock:
            p = self.path(rid)
            kind = self._managed(p)
            if kind != "recording":
                raise ValueError({"outside": "This file was imported from outside Tayf's data folder: it is not renamed or moved",
                                  "test signal": "Test signals keep their name", "raw capture": "This belongs to a saved capture and keeps its name",
                                  }.get(kind, "Only recordings can be renamed here"))
            d = None if details is None else self.clean_details(details)
            rec = SigMFRecording.open(p)
            if antenna is not KEEP:
                antenna = antenna or None
                if antenna and antenna not in {a["id"] for a in self.store.antennas()}:
                    raise ValueError(f"There is no antenna {antenna!r} in the list")
            ant = rec.settings.antenna_id if antenna is KEEP else antenna
            cond = (d or rec.meta["global"].get("tayf:details") or {}).get("condition")
            if ant and (d is not None or antenna is not KEEP) and cond and ant.startswith("load-") != (cond == "50 ohm load"):
                raise ValueError("The 50 ohm load was on the connector, so nothing could be on the air: choose the antenna that was used, or "
                                 "\"50 ohm load\"" if ant.startswith("load-") else f"With the antenna {ant} on, this was not a 50 ohm load recording")
            if antenna is not KEEP:
                self._set_antenna(rec.meta, antenna, antenna_note)
                _write_json(p, rec.meta)
            old = self.layout.session_of(p)
            if session is KEEP:
                session = old
            elif session is not None:
                parse_session(session)
                if not self.layout.session_dir(session).exists():
                    raise ValueError(f"There is no data folder {session}")
            new = self.relocate(p, session, None if d is None else d["name"] or "", d)
            if d is not None:                                     # the verdict depends on what was on the air
                c = json.loads(new.read_text())["global"].get("tayf:check")
                if c:
                    self.check_file(new)
            self.store.add_recording(SigMFRecording.open(new))    # same row, refreshed (antenna, description)
            return self.info(rid)

    def relocate(self, p: Path, session: str | None, name: str | None = None, details: dict | None = None,
                 extra: dict | None = None) -> Path:
        """Move and / or rename one recording or capture, and everything that points at it.
        name None = keep the given name; details / extra = header fields to write."""
        with self._lock:
            rec = SigMFRecording.open(p)
            kind, old_session, meta = p.parent.name, self.layout.session_of(p), rec.meta
            if rec.data_path != _data(p):
                raise ValueError("This recording's samples are in a file outside Tayf's data folder")
            prefix, given = split_name(rec.name)
            word = slug(name) if name is not None else given if prefix else ""
            base = (prefix or self._prefix(rec)) + (f"_{word}" if word else "")
            folder = self.layout.folder(kind, session)
            dst = p if folder == p.parent and base == rec.name else \
                (lambda b: b.with_name(b.name + ".sigmf-meta"))(self.layout._unique(folder / base))
            new_name = dst.name.removesuffix(".sigmf-meta")
            g = meta["global"]
            if details is not None:
                g["tayf:details"] = details
            g.update(extra or {})
            if new_name != rec.name:
                g["tayf:previous_names"] = [*g.get("tayf:previous_names", []), rec.name]
            if session != old_session:
                for k in ("tayf:place", "tayf:note", "tayf:session_antenna"):
                    g.pop(k, None)
                g.update(self.layout.session_tags(session, kind[:-1]))
                for a in meta.get("annotations", []):
                    if a.get("tayf:session"):
                        a["tayf:session"] = session or a["tayf:session"]
                if "tayf:sessions" in g and session:
                    g["tayf:sessions"] = [session]
                g["core:description"] = re.sub(r" \(session [^)]*\)$", "", g.get("core:description", "")) + (f" (session {session})" if session else "")
            if session is None and any(a.get("tayf:session") for a in meta.get("annotations", [])) and old_session:
                raise ValueError("This recording has labels: they need a data folder, so it cannot go to unsorted")
            twins = self.twin_users(rec.name) if new_name != rec.name else []
            raw = g.get("tayf:raw")
            if dst != p:
                self._move_pair(p, dst)
                if raw and folder != p.parent and (p.parent / raw).exists():     # the wide raw samples of a capture
                    (folder / raw).parent.mkdir(parents=True, exist_ok=True)
                    self._move_pair(p.parent / raw, folder / raw)
                    self.store.move_file(p.parent / raw, folder / raw)
            _write_json(dst, meta)
            for m in self.layout.all_meta_files() if twins else []:
                if m.name.removesuffix(".sigmf-meta") in twins:
                    t = json.loads(m.read_text())
                    for a in t["annotations"]:
                        if a.get("tayf:twin") == rec.name:
                            a["tayf:twin"] = new_name
                    _write_json(m, t)
            self.store.move_file(p, dst)
            self._refresh_tables({old_session, session, *(self.layout.session_of(m) for m in self.layout.all_meta_files()
                                                          if m.name.removesuffix(".sigmf-meta") in twins)})
            if session != old_session:
                self.layout.remove_if_empty(old_session)
            return dst

    @staticmethod
    def _move_pair(p: Path, dst: Path) -> None:
        """Samples first: if another program holds them, nothing has changed yet."""
        try:
            _data(p).rename(_data(dst))
        except PermissionError:
            raise RuntimeError("The recording is still in use: close it (Home) and try again") from None
        try:
            p.rename(dst)
        except OSError:
            _data(dst).rename(_data(p))
            raise RuntimeError("The recording is still in use: close it (Home) and try again") from None

    def _refresh_tables(self, sessions) -> None:
        for s in sessions:
            f = self.layout.labels_csv_for(s)
            if f.exists() or (s and self._has_labels(s)):
                from ..ml.real import write_labels_csv
                write_labels_csv(f.parent)

    def _has_labels(self, sid: str) -> bool:
        return any('"tayf:labelled"' in m.read_text() for m in self.layout.session_dir(sid).glob("*/*.sigmf-meta"))

    def delete(self, rid: int) -> dict:
        """Both files to the Recycle Bin, the list entry removed, an emptied folder tidied away."""
        with self._lock:
            p = self.path(rid)
            if not self.brief(p)["deletable"]:
                raise ValueError("This file is outside Tayf's data folder: delete it in Explorer")
            session = self.layout.session_of(p)
            try:
                _trash([_data(p)])                   # samples first, as above
            except OSError:
                raise RuntimeError("The recording is still in use: close it (Home) and try again") from None
            _trash([p])
            self.store.forget_recording(rid)
            self._refresh_tables({session})
            removed = self.layout.remove_if_empty(session)
            return {"deleted": p.name.removesuffix(".sigmf-meta"), "folder_removed": session if removed else None}
