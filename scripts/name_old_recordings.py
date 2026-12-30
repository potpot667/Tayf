"""One-off (2026-12-26): give the recordings made before the naming form a name, details, quality check and
antenna, and move two files that sat in the wrong folder. Dry run unless --apply.
Samples are never touched; the database is backed up first (data/backups/).

    python scripts/name_old_recordings.py [--apply] [--data FOLDER]
"""
import argparse
import json
import sqlite3
from datetime import datetime
from pathlib import Path

from tayf.core.sigmf_io import SigMFRecording
from tayf.paths import DATA_DIR
from tayf.receiver.profile import load_profile
from tayf.store.db import Store
from tayf.store.files import RecordingFiles, split_name
from tayf.store.layout import Layout

ON, OFF, EMPTY = "source on", "source off", "empty band"
OFDM, DSSS = "ESP32-C5 Wi-Fi 6 Mb/s", "ESP32-C5 Wi-Fi 802.11b 1 Mb/s"
FM = dict(signal="WBFM", condition=ON, source="FM broadcast")
ROUTER = dict(signal="OFDM", condition=ON, source="Wi-Fi network, not a controlled source")
BLE = dict(signal="GFSK", source="ESP32-C5 BLE advertising, channel 37")


def wifi(ch, kind, cond, m=None):
    return dict(name=f"wifi-ch{ch}-{'dsss-' if kind == DSSS else ''}" + ("esp32-off" if cond == OFF else f"{m}m"),
                signal="DSSS" if kind == DSSS else "OFDM", condition=cond, source=kind, distance_m=m)


# start of the file name -> what is known about it (labels, session notes and CLAUDE.md)
RECORDINGS = {
    "2026-10-27_12-58-31": dict(FM, name="fm-band", remarks="First recording; low gain (LNA 16 / VGA 20)"),
    "2026-10-27_13-13-03": dict(FM, name="fm-band", remarks="Low gain"),
    "2026-10-28_03-34-54": dict(FM, name="fm-band-with-retune", remarks="Recording test: the frequency changes once"),
    "2026-11-11_00-20-23": dict(ROUTER, name="wifi-2g4-traffic", remarks="Wi-Fi channels 4-9, probably a 40 MHz network"),
    "2026-11-11_00-24-54": dict(ROUTER, name="wifi-5g-ch44", remarks="80 MHz network, weak; HackRF tuning spurs in the band"),
    "2026-11-11_00-35-53": dict(ROUTER, name="wifi-ch7-streaming", remarks="Strong packets clip (LNA 32 / VGA 20)"),
    "2026-11-11_00-51-46": dict(ROUTER, name="wifi-ch7-streaming-low-gain", remarks="Same as the one before, at low gain"),
    "2026-11-16_23-36-12": dict(FM, name="fm-band"),
    "2026-11-16_23-36-53": dict(FM, name="fm-band"),
    "2026-11-16_23-38-21": dict(name="key-fob-off", signal="Noise", condition=OFF, source="car key fob", remarks="No press; source-off proof of the key-fob captures"),
    "2026-11-17_22-01-01": dict(BLE, name="ble-esp32-off", condition=OFF, remarks="Phones nearby still advertise"),
    "2026-11-17_22-01-25": dict(BLE, name="ble-1m", condition=ON, distance_m=1.0),
    "2026-11-17_22-01-52": dict(BLE, name="ble-3m", condition=ON, distance_m=3.0),
    "2026-11-17_23-22-38": wifi(11, OFDM, OFF), "2026-11-17_23-23-33": wifi(11, OFDM, ON, 1), "2026-11-17_23-23-57": wifi(11, OFDM, ON, 3),
    "2026-11-18_01-13-09": wifi(6, OFDM, OFF), "2026-11-18_01-13-49": wifi(6, OFDM, ON, 1), "2026-11-18_01-14-14": wifi(6, OFDM, ON, 3),
    "2026-11-18_01-22-41": wifi(1, OFDM, OFF), "2026-11-18_01-23-03": wifi(1, OFDM, ON, 1), "2026-11-18_01-23-34": wifi(1, OFDM, ON, 3),
    "2026-11-18_01-53-12": wifi(1, DSSS, OFF), "2026-11-18_01-53-40": wifi(1, DSSS, ON, 1), "2026-11-18_01-54-00": wifi(1, DSSS, ON, 3),
    "2026-12-18_20-31-26": dict(FM, name="fm-band"),
}
MOVE = {"2026-12-17_22-24-25": "17-12-2026-home", "2026-12-18_20-31-26": "18-12-2026-home-whip"}


def capture(obs: int) -> dict:
    fob = dict(signal="OOK", condition=ON, source="car key fob")
    if obs == 76:
        return dict(FM, name="fm-station")
    if 53 <= obs <= 61:
        return dict(fob, name="key-fob-0-5m", distance_m=0.5)
    if 62 <= obs <= 71:
        return dict(fob, name="key-fob-1m", distance_m=1.0)
    return dict(fob, name="key-fob", remarks={51: "Distance not noted", 52: "Distance not noted", 72: "Probably a check press close by"}.get(obs, "Far away; distance not noted"))


def main():
    a = argparse.ArgumentParser(); a.add_argument("--apply", action="store_true"); a.add_argument("--data", default=str(DATA_DIR))
    a = a.parse_args()
    root = Path(a.data)
    lay = Layout(root)
    todo = []
    for p in sorted(lay.all_meta_files(), key=lambda p: p.name):
        prefix, given = split_name(p.name.removesuffix(".sigmf-meta"))
        g = json.loads(p.read_text())["global"]
        if p.parent == lay.test_signals or not prefix or g.get("tayf:details"):
            continue
        d = capture(g["tayf:observation_id"]) if p.parent.name == "captures" else RECORDINGS.get(prefix[:19])
        if d is None:
            print("not known, left alone:", p.name); continue
        s = MOVE.get(prefix[:19], lay.session_of(p))
        todo.append((p, s, d))
        print(f"{p.name.removesuffix('.sigmf-meta'):50s} -> {'' if s == lay.session_of(p) else s + '/'}{prefix}_{d['name']}")
    if not a.apply:
        print(f"\n{len(todo)} files. Dry run: nothing changed."); return
    bdir = root / "backups" / f"before_naming_{datetime.now():%Y-%m-%d_%H-%M-%S}"
    bdir.mkdir(parents=True)
    src, dst = sqlite3.connect(root / "tayf.db"), sqlite3.connect(bdir / "tayf.db")
    src.backup(dst); src.close(); dst.close()
    for p in lay.all_meta_files():                       # the headers and tables too: small, and all that changes
        t = bdir / p.relative_to(root); t.parent.mkdir(parents=True, exist_ok=True); t.write_bytes(p.read_bytes())
    for c in lay.sessions.glob("*/*.*"):
        t = bdir / c.relative_to(root); t.parent.mkdir(parents=True, exist_ok=True); t.write_bytes(c.read_bytes())
    store = Store(root / "tayf.db")
    try:
        prof = load_profile(root / "receiver")
        files = RecordingFiles(lay, store, lambda: prof)
        for p, s, d in todo:
            if s != lay.session_of(p):
                lay.ensure_session(s, SigMFRecording.open(p).settings.antenna_id)
            g = json.loads(p.read_text())["global"]
            extra = {}
            if not g.get("tayf:antenna_id") and s == lay.session_of(p) and lay.session_info(s).get("antenna"):
                extra = {"tayf:antenna_id": lay.session_info(s)["antenna"], "tayf:antenna_from": "folder"}
            new = files.relocate(p, s, d["name"], files.clean_details(d), extra)
            if new.parent.name == "recordings":
                files.check_file(new)
        for d in lay.sessions.iterdir():
            files._refresh_tables({d.name})
    finally:
        store.close()
    print(f"\n{len(todo)} files done. Old headers, tables and database: {bdir}")


if __name__ == "__main__":
    main()
