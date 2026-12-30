"""The recording scheme: naming after Stop, details, quality check, timer, move, delete, one folder per
sitting, and the raw samples kept with a capture."""
import json
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tayf.core.models import ReceiverSettings
from tayf.core.sigmf_io import SigMFRecording, write_recording
from tayf.ml.real import annotate
from tayf.receiver import recording_check as rc
from tayf.store import files as F
from tayf.store.db import Store
from tayf.store.layout import Layout

FS = 1e6
A, B = "14-11-2026-lab-whip-desk", "14-11-2026-lab-duck"
T0 = datetime(2026, 11, 14, 8, 0, 0, tzinfo=timezone.utc)
FIT = {"floor_vs_gain": {"fits": {"100000000": {"adc_floor_dbfs_hz": -121.0, "n_vga_dbfs_hz": -144.4, "n_front_dbfs_hz": -170.0}}}}


def make(lay, sid=A, minute=0, amp=0.1, seconds=0.5, name=None, f=100e6, lna=32, vga=24, tone=20e3):
    lay.ensure_session(sid, "whip-5dbi")
    n = int(seconds * FS)
    rng = np.random.default_rng(minute)
    x = (rng.normal(0, 0.01, n) + 1j * rng.normal(0, 0.01, n) + amp * np.exp(2j * np.pi * tone * np.arange(n) / FS)).astype(np.complex64)
    t = T0 + timedelta(minutes=minute)
    p = write_recording(lay.recording_base(t, f, sid), x, ReceiverSettings(f, FS, False, lna, vga, "whip-5dbi", hardware="HackRF One"), "ci8", t,
                        f"Recorded live (session {sid})")
    m = json.loads(p.read_text())
    m["global"].update({**lay.session_tags(sid, "recording"), "tayf:tuned_hz": f, "tayf:discontinuities": []})
    p.write_text(json.dumps(m))
    return p


@pytest.fixture
def world(tmp_path, monkeypatch):
    lay, st = Layout(tmp_path), Store(tmp_path / "tayf.db")
    binned = []
    monkeypatch.setattr(F, "_trash", lambda ps: [binned.append(p.name) or p.unlink() for p in ps if p.exists()])
    w = F.RecordingFiles(lay, st, lambda: FIT)
    w.binned = binned
    yield w
    st.close()


def test_a_name_keeps_time_and_frequency_in_front(world):
    p = make(world.layout)
    rid = world.store.add_recording(SigMFRecording.open(p))
    old = p.name.removesuffix(".sigmf-meta")
    samples = p.with_suffix(".sigmf-data").read_bytes()
    i = world.update(rid, {"name": "Key fob, 0.5 m!", "signal": "OOK", "condition": "source on", "distance_m": 0.5, "source": "my key"})
    assert i["file"] == old + "_key-fob-0-5-m" and i["given"] == "key-fob-0-5-m" and i["named"]
    new = world.path(rid)                                             # same database row
    assert new.with_suffix(".sigmf-data").read_bytes() == samples and not p.exists()
    g = json.loads(new.read_text())["global"]
    assert g["tayf:details"]["distance_m"] == 0.5 and g["tayf:previous_names"] == [old]
    assert world.update(rid, {"name": "second name"})["file"] == old + "_second-name"      # replaces, does not pile up
    assert world.update(rid, {"name": ""})["file"] == old                                 # and can be removed
    assert F.slug("محطة FM") == "محطة-fm"


def test_same_second_same_name_does_not_overwrite(world):
    a, b = make(world.layout), make(world.layout)
    assert a != b and b.name.count("_2.sigmf") == 1
    ids = [world.store.add_recording(SigMFRecording.open(p)) for p in (a, b)]
    names = {world.update(i, {"name": "fm"})["file"] for i in ids}
    assert len(names) == 2 and all(world.path(i).with_suffix(".sigmf-data").exists() for i in ids)


def test_labels_and_twins_follow_a_rename_and_a_move(world):
    lay = world.layout
    on, off = make(lay, minute=0), make(lay, minute=1, amp=0.0)
    ion, ioff = (world.store.add_recording(SigMFRecording.open(p)) for p in (on, off))
    annotate(on, "AM", None, 100.02e6, 10e3, twin=off, source="gen")
    before = json.loads(on.read_text())["annotations"][0]
    twin = world.update(ioff, {"name": "off", "condition": "source off"})
    assert twin["twin_of"] == [on.name.removesuffix(".sigmf-meta")]
    ann = json.loads(on.read_text())["annotations"][0]
    assert ann["tayf:twin"] == twin["file"] and {**ann, "tayf:twin": 0} == {**before, "tayf:twin": 0}
    assert twin["file"] in (lay.session_dir(A) / "labels.csv").read_text()
    lay.ensure_session(B, "duck-8dbi")
    world.update(ion, session=B)
    p = world.path(ion)
    m = json.loads(p.read_text())
    assert lay.session_of(p) == B and m["annotations"][0]["tayf:session"] == B and m["global"]["tayf:note"] == "duck"
    assert m["global"]["core:description"].endswith(f"(session {B})")
    assert len((lay.session_dir(B) / "labels.csv").read_text().splitlines()) == 2
    assert len((lay.session_dir(A) / "labels.csv").read_text().splitlines()) == 1
    with pytest.raises(ValueError, match="labels"):
        world.update(ion, session=None)
    with pytest.raises(ValueError, match="no data folder"):
        world.update(ion, session="15-11-2026-lab")
    world.update(ioff, session=B)                                     # the last one leaves: the old folder goes too
    assert not lay.session_dir(A).exists()


def test_details_are_checked_and_become_label_defaults(world):
    p = make(world.layout)
    rid = world.store.add_recording(SigMFRecording.open(p))
    for bad in ({"condition": "maybe"}, {"signal": "FM?"}, {"distance_m": -1}, {"signal": "OOK", "condition": "50 ohm load"}):
        with pytest.raises(ValueError):
            world.update(rid, bad)
    world.update(rid, {"name": "off", "condition": "source off", "source": "gen", "distance_m": 2})
    ann = annotate(world.path(rid), "Noise", None, 100.2e6, 10e3)
    assert (ann["tayf:condition"], ann["tayf:source_device"], ann["tayf:distance_m"]) == ("source off", "gen", 2)


def test_delete_uses_the_bin_and_tidies_an_empty_folder(world):
    p, q = make(world.layout), make(world.layout, minute=1)
    a, b = (world.store.add_recording(SigMFRecording.open(x)) for x in (p, q))
    assert world.delete(a)["folder_removed"] is None and len(world.binned) == 2
    (world.layout.session_dir(A) / "my notes.txt").write_text("keep")
    assert world.delete(b)["folder_removed"] is None                  # the user's own file stays
    assert (world.layout.session_dir(A) / "my notes.txt").exists() and world.store.recordings() == []


def test_quality_check(world, monkeypatch):
    monkeypatch.setattr(rc, "MIN_S", 0.4); monkeypatch.setattr(rc, "MIN_NOISE_S", 0.8)
    lay = world.layout

    def verdict(cond=None, **k):
        p = make(lay, **k)
        return rc.judge(rc.measure(SigMFRecording.open(p), FIT), cond)
    good = verdict()
    assert good["verdict"] == "good" and good["measured"]["level_dbfs"] == pytest.approx(-19.9, abs=0.3) and good["measured"]["clip_pct"] == 0
    assert "Only" in verdict(minute=1, seconds=0.2)["reasons"][0]
    assert "noise" in verdict("50 ohm load", minute=2, amp=0)["reasons"][0]
    assert "Clipping" in verdict(minute=3, amp=1.5)["reasons"][0]
    low = dict(amp=0.0, lna=16, vga=20)
    assert "Gain too low" in verdict(minute=4, **low)["reasons"][0]
    assert verdict("source off", minute=5, **low)["verdict"] == "good"          # must match its source-on gain
    assert verdict(minute=6, lna=16, vga=20, amp=0.2)["verdict"] == "good"      # a strong signal needs no more gain


def test_check_finds_a_short_clipping_burst_and_lost_samples(world):
    lay = world.layout
    p = make(lay, seconds=6)
    raw = np.memmap(p.with_suffix(".sigmf-data"), np.int8, "r+")
    raw[1_000_000:1_001_000] = 127                                   # 0.5 ms in 6 s: 0.008 % of the file
    raw.flush(); del raw
    c = rc.judge(rc.measure(SigMFRecording.open(p), FIT))
    assert c["measured"]["clip_pct"] < 0.01 and "strongest moments" in c["reasons"][0]
    m = json.loads(p.read_text()); m["global"]["tayf:discontinuities"] = [{"sample": 5, "kind": "overflow", "lost": None}]
    p.write_text(json.dumps(m))
    assert any("lost in 1 place" in r for r in rc.judge(rc.measure(SigMFRecording.open(p), FIT))["reasons"])


def test_load_is_offered_but_never_recommended_and_stays_deleted(tmp_path):
    s = Store(tmp_path / "t.db")
    assert "load-50ohm" in {a["id"] for a in s.antennas()} and all(a["id"] != "load-50ohm" for a in s.antennas_for(100e6))
    s.delete_antenna("load-50ohm"); s.close()
    s = Store(tmp_path / "t.db")
    assert "load-50ohm" not in {a["id"] for a in s.antennas()}
    s.close()


def test_api_one_folder_per_sitting_timer_naming_and_raw_capture(tmp_path, monkeypatch):
    from tayf.api.app import create_app
    monkeypatch.setattr(F, "_trash", lambda ps: [p.unlink() for p in ps if p.exists()])
    with TestClient(create_app(tmp_path)) as c:
        first = c.post("/api/datasession", json={"place": "lab", "note": "whip", "antenna": "whip-5dbi"}).json()["current"]["id"]
        r = c.post("/api/datasession", json={"place": "lab", "note": "whip fm 100", "antenna": "whip-5dbi"})
        assert r.status_code == 409 and r.json()["similar"] == [first]
        assert c.post("/api/datasession", json={"place": "lab", "note": "duck", "antenna": "duck-8dbi"}).status_code == 200
        assert c.post("/api/datasession", json={"place": "lab", "note": "whip b", "antenna": "whip-5dbi", "anyway": True}).status_code == 200
        assert c.post("/api/datasession", json={"id": first}).status_code == 200         # continuing asks nothing
        assert c.post("/api/session/live", json={"radio": "sim", "center_hz": 433.92e6, "sample_rate_hz": 2e6, "lna_db": 32, "vga_db": 30}).status_code == 200
        time.sleep(0.3)
        assert c.post("/api/session/record", json={"on": True, "seconds": 0}).status_code == 400
        assert c.post("/api/session/record", json={"on": True, "seconds": 0.5}).json()["recording"]["limit_s"] == 0.5
        t_end = time.time() + 20
        while c.get("/api/session").json()["recording"] and time.time() < t_end:
            time.sleep(0.05)
        saved = c.get("/api/session").json()["last_saved"]
        rec = SigMFRecording.open(saved["path"])
        assert rec.n_samples == 1_000_000                             # exactly the time asked for
        assert rec.settings.antenna_id is None                        # none chosen in Live: said, not guessed from the folder
        assert "No antenna" in rec.meta["global"]["tayf:antenna_note"]
        rid = saved["id"]
        assert c.post(f"/api/recordings/{rid}/check").json()["verdict"] == "repeat"       # half a second is too short
        assert c.patch(f"/api/recordings/{rid}", json={"details": {"name": "x", "signal": "nonsense"}}).status_code == 400
        out = c.patch(f"/api/recordings/{rid}", json={"details": {"name": "Fob", "signal": "OOK", "condition": "source on"}, "antenna_id": "whip-5dbi"}).json()
        assert out["antenna_id"] == "whip-5dbi"
        c.post("/api/session/control", json={"antenna_id": "duck-8dbi"})
        assert out["file"] == rec.name + "_fob" and out["check"]["verdict"] == "repeat"

        i = c.post("/api/session/inspect", json={"f_hz": 433.92e6, "bw_hz": 20e3, "seconds": 1.5}).json()
        assert i["signal_found"]
        s = c.post(f"/api/session/inspections/{i['series_key']}/save").json()
        cap = SigMFRecording.open(s["iq_path"])
        raw = SigMFRecording.open(cap.meta_path.parent / cap.meta["global"]["tayf:raw"])
        assert raw.datatype == "ci8" and raw.settings.sample_rate_hz == 2e6 and raw.n_samples == 3_000_000
        assert cap.settings.antenna_id == raw.settings.antenna_id == "duck-8dbi"
        rows = {r["name"]: r for r in c.get("/api/recordings").json()}
        assert rows[raw.name]["kind"] == "raw capture" and not rows[raw.name]["editable"]
        c.delete("/api/session")

        c.post("/api/session", json={"recording_id": rid})
        assert c.delete(f"/api/recordings/{rid}").status_code == 409  # open
        i = c.post("/api/session/inspect", json={"f_hz": 433.92e6, "bw_hz": 20e3, "seconds": 0.5}).json()
        if i["signal_found"]:                                         # from a recording: a reference, not a copy
            s = c.post(f"/api/session/inspections/{i['series_key']}/save").json()
            g = SigMFRecording.open(s["iq_path"]).meta["global"]
            assert g["tayf:parent"]["file"] == out["file"] and "tayf:raw" not in g
        c.delete("/api/session")
        t_end = time.time() + 5
        while (r := c.delete(f"/api/recordings/{rid}")).status_code == 409 and time.time() < t_end:
            time.sleep(0.1)
        assert r.status_code == 200 and rid not in {x["id"] for x in c.get("/api/recordings").json()}
