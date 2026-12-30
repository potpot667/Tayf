"""FM stations heard so far: name, text and phone numbers they broadcast about themselves (data/stations.json).

Saved by itself while listening (public broadcasts, agreed 2026-12-29), so the spectrum can show names at once.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

SAVE_EVERY_S = 5.0


class Stations:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._saved = 0.0
        self._dirty = False
        try:
            self.known: dict[str, dict] = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.known = {}
        self.rev = 1

    @staticmethod
    def key(f_hz: float) -> str:
        return f"{round(f_hz / 1e5) / 10:.1f}"

    def note(self, f_hz: float, st: dict, when: str) -> None:
        """st: RDS.status(). Only a synchronised station with a name counts."""
        if st["state"] != "receiving" or not st["title"] or (st["blocks_ok_pct"] or 0) < 50:
            return
        with self._lock:
            k = self.key(f_hz)
            old = self.known.get(k) or {}
            same = old.get("pi") == st["pi"]
            new = {"f_hz": round(f_hz / 1e5) * 1e5, "pi": st["pi"], "title": st["title"],
                   "text": st["text"] or (old.get("text", "") if same else ""),
                   "phones": st["phones"] or (old.get("phones", []) if same else []),
                   "programme": st["programme"]}
            if same and not st["text"] and old.get("text"):         # the text gave the better title earlier
                new["title"] = old["title"]
            if {x: old.get(x) for x in new} != new:
                self.rev += 1
                self._dirty = True
            if old.get("last_heard", "")[:16] != when[:16]:
                self._dirty = True
            self.known[k] = {**new, "last_heard": max(when, old.get("last_heard", ""))}
            if self._dirty and time.monotonic() - self._saved > SAVE_EVERY_S:
                self._write()

    def flush(self) -> None:
        with self._lock:
            if self._dirty:
                self._write()

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.known, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.path)
        self._saved, self._dirty = time.monotonic(), False

    def table(self) -> list[dict]:
        with self._lock:
            return sorted(self.known.values(), key=lambda s: s["f_hz"])
