"""Data layout: sessions, file names, metadata inside files, labels per session, reorganising old files."""
import json
import sqlite3
import time
from datetime import date, datetime, timezone

import pytest

from tayf.core.sigmf_io import SigMFRecording, meta_path_for
from tayf.store.layout import Layout, make_session_id, parse_session


def test_session_ids_from_free_text():
    assert make_session_id("Living room", "whip under the table", date(2026, 11, 17)) == "17-11-2026-livingroom-whip-under-the-table"
    assert make_session_id("lab", "", date(2026, 11, 18)) == "18-11-2026-lab"
    with pytest.raises(ValueError):
        make_session_id("", "note")
    assert parse_session("16-11-2026-home-whip-window")["note"] == "whip window"


def test_dotted_names_keep_their_extension():
    assert meta_path_for("x/2026-11-16_23-36-12_98.000MHz").name == "2026-11-16_23-36-12_98.000MHz.sigmf-meta"
    assert meta_path_for("x/a_98.000MHz.sigmf-data").name == "a_98.000MHz.sigmf-meta"


def test_current_session_and_names(tmp_path):
    lay = Layout(tmp_path)
    assert lay.current() is None
    lay.set_current("16-11-2026-home-whip-window", antenna="whip-5dbi", remarks="by the window")
    assert lay.current() == "16-11-2026-home-whip-window"
    info = json.loads((tmp_path / "sessions" / "16-11-2026-home-whip-window" / "session.json").read_text())
    assert info["place"] == "home" and info["note"] == "whip window" and info["antenna"] == "whip-5dbi"
    t = datetime(2026, 11, 16, 21, 36, 12, tzinfo=timezone.utc)
    b = lay.recording_base(t, 98e6, lay.current())
    assert b.parent == tmp_path / "sessions" / "16-11-2026-home-whip-window" / "recordings"
    assert b.name.endswith("_98.000MHz") and b.name.startswith(t.astimezone().strftime("%Y-%m-%d_%H-%M-%S"))
    c = lay.capture_base(t, 314.352e6, 7, None)
    assert c.parent == tmp_path / "unsorted" / "captures" and c.name.endswith("_314.352MHz_obs007")
    assert [s["id"] for s in lay.list_sessions()] == ["16-11-2026-home-whip-window"]


def test_live_recording_and_saved_capture_go_into_the_session_with_metadata(tmp_path):
    from tayf.session.manager import SessionManager
    from tayf.store.db import Store
    m = SessionManager(Store(tmp_path / "t.db"), tmp_path)
    m.layout.set_current("17-11-2026-lab-whip-desk", antenna="whip-5dbi")
    try:
        m.open_live("sim", center_hz=433.92e6, sample_rate_hz=2e6, lna_db=24, vga_db=30)
        time.sleep(0.2)
        m.start_recording()
        time.sleep(0.5)
        saved = m.stop_recording()
        assert saved["session"] == "17-11-2026-lab-whip-desk" and saved["name"].endswith("_433.920MHz")
        g = SigMFRecording.open(saved["path"]).meta["global"]
        assert g["tayf:kind"] == "recording" and g["tayf:session"] == "17-11-2026-lab-whip-desk" and g["tayf:place"] == "lab"
        r = m.inspect(f_hz=433.92e6, bw_hz=20e3, seconds=1.0)
        assert r["signal_found"]
        out = m.save_inspection(r["series_key"])
        p = SigMFRecording.open(out["iq_path"])
        assert p.meta_path.parent == tmp_path / "sessions" / "17-11-2026-lab-whip-desk" / "captures"
        g = p.meta["global"]
        assert g["tayf:kind"] == "capture" and g["tayf:how"] == "inspect" and g["tayf:observation_id"] == out["observation_id"]
        assert g["tayf:measured"]["obw_hz"] > 0 and g["tayf:lna_gain_db"] == 24
    finally:
        m.close()


def test_labels_take_the_session_from_the_folder_and_fill_labels_csv(tmp_path):
    from tayf.ml.real import annotate
    from tayf.synth import write_am
    lay = Layout(tmp_path)
    lay.ensure_session("14-11-2026-lab-whip-desk")
    meta = write_am(lay.folder("recordings", "14-11-2026-lab-whip-desk") / "2026-11-14_10-00-00_120.500MHz")
    ann = annotate(meta, "AM", None, 120.7e6, 10e3, source="synthetic AM")
    assert ann["tayf:session"] == "14-11-2026-lab-whip-desk"
    rows = (tmp_path / "sessions" / "14-11-2026-lab-whip-desk" / "labels.csv").read_text().splitlines()
    assert len(rows) == 2 and rows[1].startswith("2026-11-14_10-00-00_120.500MHz,recording,AM,source on,120.7")
    annotate(meta, "AM", None, 120.7e6, 10e3, source="synthetic AM, again")              # relabel: replaced, not added
    assert len((tmp_path / "sessions" / "14-11-2026-lab-whip-desk" / "labels.csv").read_text().splitlines()) == 2
    with pytest.raises(ValueError):
        annotate(meta, "AM", "15-11-2026-lab", 120.7e6, 10e3)                         # not this file's session


def test_organize_moves_old_files_and_updates_the_database(tmp_path):
    from tayf.store.db import Store
    from tayf.store.organize import apply, plan
    from tayf.synth import write_am
    old = write_am(tmp_path / "recordings" / "live_20261116_213612_98000kHz")
    m = json.loads(old.read_text())
    m["global"].update({"core:hw": "HackRF One", "tayf:antenna_id": "whip-5dbi"})
    m["captures"][0]["core:datetime"] = "2026-11-16T21:36:12Z"
    old.write_text(json.dumps(m))
    st = Store(tmp_path / "tayf.db")
    rid = st.add_recording(SigMFRecording.open(old))
    st.close()
    steps = plan(tmp_path)
    assert steps[0]["session"] == "16-11-2026-home-whip-window" and steps[0]["dst"].name.endswith("_98.000MHz")
    apply(tmp_path, steps, log=lambda *_: None)
    new = list((tmp_path / "sessions" / "16-11-2026-home-whip-window" / "recordings").glob("*.sigmf-meta"))
    assert len(new) == 1 and not old.exists() and not (tmp_path / "recordings").exists()
    g = json.loads(new[0].read_text())["global"]
    assert g["tayf:session"] == "16-11-2026-home-whip-window" and g["tayf:old_name"] == "live_20261116_213612_98000kHz"
    row = sqlite3.connect(tmp_path / "tayf.db").execute("SELECT meta_path FROM recordings WHERE id = ?", (rid,)).fetchone()
    assert row[0] == str(new[0].resolve())
    assert list((tmp_path / "backups").glob("tayf_*_before-organize.db"))
