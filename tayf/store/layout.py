"""Where every file goes, what it is called and what it says about itself.

    data/
      sessions/<dd-mm-yyyy-place[-note]>/     one folder per recording session (a sitting, one setup)
        session.json                           date, place, note, antenna, remarks
        labels.csv                             every label of the session (also inside each file)
        recordings/<yyyy-mm-dd_hh-mm-ss>_<f>MHz[_<name>].sigmf-meta|-data      Record button: full span, raw
        captures/<yyyy-mm-dd_hh-mm-ss>_<f>MHz_obs<id>[_<name>].sigmf-meta|-data  saved Inspector / burst captures
        captures/raw/<same>_raw.sigmf-meta|-data    the untouched full-span samples a live capture was cut from
      unsorted/recordings|captures/            made while no session was set
      test-signals/                            synthetic recordings ("Test signals" buttons)
      receiver/profile.json (+ history/)       the HackRF's fingerprint
      ml/                                      datasets built from the sessions
      backups/                                 database backups
      tmp/                                     unsaved inspections of the running session
      current_session.json                     the session new files go into
      tayf.db                                  the index (observations, history) pointing at the files

Times in file names are LOCAL (as on the user's clock) and sortable; frequencies carry their unit.
Every file's SigMF header also names its session, place, note, kind and how it was made.
The session ID format is dd-mm-yyyy-place[-note] (user's choice, 2026-11-17).
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime
from pathlib import Path

from ..paths import DATA_DIR

SESSION_RE = re.compile(r"^(\d{2})-(\d{2})-(\d{4})-([a-z0-9]+)((?:-[a-z0-9]+)*)$")
EXAMPLES = "16-11-2026-home-whip-window or 17-11-2026-livingroom-duck-undertable"


def parse_session(session: str) -> dict:
    """{'date', 'place', 'note'} of a session ID dd-mm-yyyy-place[-note], or ValueError with examples."""
    m = SESSION_RE.match(session or "")
    if not m:
        raise ValueError(f"session {session!r} must be dd-mm-yyyy-place[-note], lowercase, words joined by '-', e.g. {EXAMPLES}")
    try:
        d = date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    except ValueError:
        raise ValueError(f"session {session!r}: {m.group(1)}-{m.group(2)}-{m.group(3)} is not a real date (dd-mm-yyyy)") from None
    return {"date": d, "place": m.group(4), "note": m.group(5).lstrip("-").replace("-", " ")}


def make_session_id(place: str, note: str = "", day: date | None = None) -> str:
    """Build an ID from free text: 'Living room', 'whip under table' -> 17-11-2026-livingroom-whip-under-table."""
    def words(s: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", (s or "").lower())
    p, n = "".join(words(place)), "-".join(words(note))
    if not p:
        raise ValueError("A session needs a place (e.g. home, lab, balcony)")
    sid = f"{(day or date.today()):%d-%m-%Y}-{p}" + (f"-{n}" if n else "")
    parse_session(sid)
    return sid


def stamp(t: datetime) -> str:
    """Local, sortable: 2026-11-16_23-36-12."""
    return t.astimezone().strftime("%Y-%m-%d_%H-%M-%S")


def freq_tag(hz: float) -> str:
    return f"{hz / 1e6:.3f}MHz"


class Layout:
    """The folder structure under one data folder (the project's data/, or a test's)."""

    def __init__(self, root: str | Path = DATA_DIR):
        self.root = Path(root).resolve()
        self.sessions = self.root / "sessions"
        self.unsorted = self.root / "unsorted"
        self.test_signals = self.root / "test-signals"
        self.backups = self.root / "backups"
        self.tmp = self.root / "tmp"
        self.receiver = self.root / "receiver"
        self.ml = self.root / "ml"
        self.current_file = self.root / "current_session.json"

    # ------------------------------------------------------------ sessions
    def session_dir(self, sid: str) -> Path:
        parse_session(sid)
        return self.sessions / sid

    def ensure_session(self, sid: str, antenna: str | None = None, remarks: str = "") -> dict:
        """Create the session folder and session.json (or update antenna/remarks if given)."""
        info = parse_session(sid)
        d = self.session_dir(sid)
        (d / "recordings").mkdir(parents=True, exist_ok=True)
        (d / "captures").mkdir(parents=True, exist_ok=True)
        p = d / "session.json"
        old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        meta = {"id": sid, "date": info["date"].isoformat(), "place": info["place"], "note": info["note"],
                "antenna": antenna or old.get("antenna"), "remarks": remarks or old.get("remarks", ""),
                "created": old.get("created") or datetime.now().astimezone().isoformat(timespec="seconds")}
        p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    def session_info(self, sid: str) -> dict:
        p = self.session_dir(sid) / "session.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        i = parse_session(sid)
        return {"id": sid, "date": i["date"].isoformat(), "place": i["place"], "note": i["note"]}

    def list_sessions(self) -> list[dict]:
        out = []
        for d in self.sessions.glob("*") if self.sessions.exists() else []:
            try:
                day = parse_session(d.name)["date"]
            except ValueError:
                continue
            s = self.session_info(d.name)
            s.update({"recordings": len(list((d / "recordings").glob("*.sigmf-meta"))),
                      "captures": len(list((d / "captures").glob("*.sigmf-meta"))), "_day": day})
            out.append(s)
        out.sort(key=lambda s: (s["_day"], s["id"]), reverse=True)
        for s in out:
            s.pop("_day")
        return out

    def similar_today(self, sid: str, antenna: str | None) -> list[str]:
        """Folders of the same day and place that look like the same sitting (same antenna, or not known).
        Training treats every folder as an independent session, so one sitting must stay in one folder."""
        new = parse_session(sid)
        out = []
        for s in self.list_sessions():
            if s["id"] != sid and s["date"] == new["date"].isoformat() and s["place"] == new["place"]:
                if not antenna or not s.get("antenna") or s["antenna"] == antenna:
                    out.append(s["id"])
        return out

    def remove_if_empty(self, sid: str | None) -> bool:
        """Remove a session folder that holds no recording or capture any more (never the current one,
        never one with files of the user's own in it)."""
        if not sid or sid == self.current():
            return False
        d = self.session_dir(sid)
        if not d.exists() or any(f.name not in ("session.json", "labels.csv") for f in d.rglob("*") if f.is_file()):
            return False
        for f in ("session.json", "labels.csv"):
            (d / f).unlink(missing_ok=True)
        for sub in sorted((x for x in d.rglob("*") if x.is_dir()), key=lambda x: -len(x.parts)):
            sub.rmdir()
        d.rmdir()
        return True

    def current(self) -> str | None:
        """The session new recordings and saved captures go into (None: unsorted)."""
        try:
            sid = json.loads(self.current_file.read_text(encoding="utf-8")).get("id")
            return sid if sid and (self.sessions / sid).exists() else None
        except (OSError, ValueError):
            return None

    def set_current(self, sid: str | None, antenna: str | None = None, remarks: str = "") -> dict | None:
        if sid is None:
            self.current_file.unlink(missing_ok=True)
            return None
        meta = self.ensure_session(sid, antenna, remarks)
        self.current_file.parent.mkdir(parents=True, exist_ok=True)
        self.current_file.write_text(json.dumps({"id": sid}), encoding="utf-8")
        return meta

    def session_of(self, path: str | Path) -> str | None:
        """The session a file belongs to (from its folder), or None."""
        try:
            rel = Path(path).resolve().relative_to(self.sessions)
        except ValueError:
            return None
        return rel.parts[0] if rel.parts else None

    # ------------------------------------------------------------ names
    def folder(self, kind: str, sid: str | None) -> Path:
        """kind = 'recordings' or 'captures'; sid None -> unsorted."""
        d = (self.session_dir(sid) if sid else self.unsorted) / kind
        d.mkdir(parents=True, exist_ok=True)
        return d

    @staticmethod
    def _unique(base: Path) -> Path:
        b, k = base, 2
        while b.with_name(b.name + ".sigmf-meta").exists() or b.with_name(b.name + ".sigmf-data").exists():
            b, k = base.with_name(f"{base.name}_{k}"), k + 1
        return b

    def recording_base(self, t: datetime, tuned_hz: float, sid: str | None) -> Path:
        return self._unique(self.folder("recordings", sid) / f"{stamp(t)}_{freq_tag(tuned_hz)}")

    def capture_base(self, t: datetime, f_hz: float, obs_id: int, sid: str | None) -> Path:
        return self._unique(self.folder("captures", sid) / f"{stamp(t)}_{freq_tag(f_hz)}_obs{obs_id:03d}")

    def session_tags(self, sid: str | None, kind: str) -> dict:
        """SigMF global fields saying what a file is and where it belongs."""
        tags = {"tayf:kind": kind, "tayf:session": sid}
        if sid:
            info = parse_session(sid)
            tags.update({"tayf:place": info["place"], "tayf:note": info["note"],
                         "tayf:session_antenna": self.session_info(sid).get("antenna")})
        return tags

    def describe_capture(self, meta_path: Path, r: dict, origin: str | None, oid: int, sid: str | None) -> None:
        """Write what a saved capture is into its own SigMF header: session, receiver, how it was
        captured, and the Inspector's measurements (the file explains itself without the database).
        r = the inspection result (or the stored measurements + "settings")."""
        from .db import prediction_of
        meta = json.loads(Path(meta_path).read_text())
        s = r.get("settings") or {}
        b = r.get("bursts") or {}
        g = meta["global"]
        g.update(self.session_tags(sid, "capture"))
        g.update({
            "tayf:observation_id": oid,
            "tayf:how": "wait for burst" if r.get("trigger") else "inspect",
            "tayf:trigger": r.get("trigger"),
            "tayf:requested_hz": r.get("requested_hz"), "tayf:requested_bw_hz": r.get("requested_bw_hz"),
            "tayf:radio_mode": r.get("mode"), "tayf:origin": origin,
            "core:hw": s.get("hardware"),
            "tayf:antenna_id": s.get("antenna_id"),          # as chosen; never guessed from the folder
            "tayf:amp_on": s.get("amp_on"), "tayf:lna_gain_db": s.get("lna_gain_db"), "tayf:vga_gain_db": s.get("vga_gain_db"),
            "tayf:radio_sample_rate_hz": s.get("sample_rate_hz"), "tayf:radio_lo_hz": s.get("center_freq_hz"),
            "tayf:measured": {"f_center_hz": r.get("f_center_hz"), "f_lo_hz": r.get("f_lo_hz"), "f_hi_hz": r.get("f_hi_hz"), "obw_hz": r.get("obw_hz"), "bw26_hz": r.get("bw26_hz"),
                              "snr_db": r.get("snr_db"), "power_dbfs": r.get("power_dbfs"),
                              "carrier_fraction": r.get("carrier_fraction"), "continuous": b.get("continuous"),
                              "bursts": b.get("count"), "burst_unit": b.get("unit"), "burst_ms": b.get("length_ms"),
                              "period_ms": b.get("period_ms"),
                              "hints": [h.get("name") if isinstance(h, dict) else str(h) for h in r.get("hints") or []]},
            "tayf:prediction": prediction_of(r) if r.get("modulation") else None,     # the model's word; labels are annotations
            # the filtered channel cannot show clipping or lost samples any more: keep the capture's own record
            **({"tayf:acquisition": r["acquisition"], "tayf:preprocessing": r.get("preprocessing")} if r.get("acquisition") else {}),
            "core:description": f"Tayf capture #{oid}: {(r.get('f_center_hz') or 0) / 1e6:.4f} MHz, "
                                f"OBW {(r.get('obw_hz') or 0) / 1e3:.1f} kHz, SNR {r.get('snr_db') or 0:.1f} dB"
                                + (f" (session {sid})" if sid else ""),
        })
        q = r.get("acquisition")
        if q and q["continuity"] == "unknown":
            g.pop("tayf:discontinuities", None)
        elif q:
            g["tayf:discontinuities"] = [{"sample": int(d["t_ms"] / 1e3 * g["core:sample_rate"]), "kind": d["kind"], "lost": d["lost"],
                                          **{k: d[k] for k in ("lost_s", "estimated") if k in d}}
                                         for d in q["discontinuities"]]
        Path(meta_path).write_text(json.dumps(meta, indent=2))

    # ------------------------------------------------------------ finding files
    def recording_folders(self) -> list[Path]:
        """Every folder whose recordings the dashboard lists."""
        homes = (sorted(self.sessions.glob("*")) if self.sessions.exists() else []) + [self.unsorted]
        out = [d / "recordings" for d in homes] + [d / "captures" / "raw" for d in homes]
        return [p for p in out + [self.test_signals] if p.exists()]

    def all_meta_files(self) -> list[Path]:
        """Every real recording and capture (labelling, datasets); not the test signals."""
        pats = ["sessions/*/recordings/*.sigmf-meta", "sessions/*/captures/*.sigmf-meta",
                "unsorted/recordings/*.sigmf-meta", "unsorted/captures/*.sigmf-meta"]
        return sorted(p for pat in pats for p in self.root.glob(pat))

    def labels_csv_for(self, sid: str | None) -> Path:
        return (self.session_dir(sid) if sid else self.unsorted) / "labels.csv"


DEFAULT = Layout()
