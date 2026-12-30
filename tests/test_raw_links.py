"""Permanent IDs and the exact raw samples behind an observation: they must survive renaming, moving (inside Tayf
and in Explorer) and reopening, and a changed file must be noticed, never served."""
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tayf.core.models import ReceiverSettings
from tayf.core.sigmf_io import SigMFRecording, SigMFWriter, add_ids, from_complex
from tayf.ml.real import annotate, write_labels_csv
from tayf.store import source
from tayf.store.layout import Layout

FS, A, B = 1e6, "14-11-2026-lab-whip-desk", "14-11-2026-lab-duck"
T0 = datetime(2026, 11, 14, 8, 0, 0, tzinfo=timezone.utc)
N1, N2 = 700_000, 900_000


def signal(n, f, seed):
    rng, t = np.random.default_rng(seed), np.arange(n) / FS
    return ((rng.normal(0, .01, n) + 1j * rng.normal(0, .01, n)) + .2 * np.exp(2j * np.pi * (f * t + 3 * np.sin(2 * np.pi * 1e3 * t)))).astype(np.complex64)


def two_segments(lay):
    """0.7 s at 100 MHz, then a retune: 0.9 s at 101 MHz, with a signal at +150 kHz in both."""
    lay.ensure_session(A, "load-50ohm")
    s = ReceiverSettings(100e6, FS, False, 32, 24, "whip-5dbi", hardware="HackRF One")
    w = SigMFWriter(lay.recording_base(T0, 100e6, A), s, "ci8", T0, f"Recorded live (session {A})")
    w.extra_global.update({**lay.session_tags(A, "recording"), "tayf:tuned_hz": 100e6})
    w.write_raw(from_complex(signal(N1, 150e3, 1), "ci8"))
    w.new_capture(N1, ReceiverSettings(101e6, FS, False, 24, 24, "whip-5dbi"))
    w.write_raw(from_complex(signal(N2, 150e3, 2), "ci8"))
    return w.close()


def bytes_of(meta: Path, a, b):
    return meta.with_suffix(".sigmf-data").read_bytes()[2 * a:2 * b]


def test_ids_are_made_once_and_never_changed(tmp_path):
    p = two_segments(Layout(tmp_path))
    m = json.loads(p.read_text())
    rid = m["global"]["tayf:recording_id"]
    assert [c["tayf:segment_id"] for c in m["captures"]] == [rid + ".s0", rid + ".s1"]
    assert m["global"]["core:sha512"] == hashlib.sha512(p.with_suffix(".sigmf-data").read_bytes()).hexdigest()
    assert not add_ids(m) and m["global"]["tayf:recording_id"] == rid
    for c in m["captures"]:
        c.pop("tayf:segment_id")
    del m["global"]["tayf:recording_id"]
    assert add_ids(m) and not add_ids(m) and m["global"]["tayf:recording_id"] != rid


def test_observation_finds_the_same_samples_after_rename_move_and_reopen(tmp_path):
    from tayf.api.app import create_app
    lay = Layout(tmp_path)
    p = two_segments(lay)
    lay.ensure_session(B, "duck-8dbi")
    whole = p.with_suffix(".sigmf-data").read_bytes()
    uid = SigMFRecording.open(p).recording_id
    with TestClient(create_app(tmp_path)) as c:
        store = c.app.state.store
        rid = next(r["id"] for r in c.get("/api/recordings").json() if r["uid"] == uid)
        c.post("/api/session", json={"recording_id": rid})

        def save(at_s, f):
            c.post("/api/session/control", json={"seek_s": at_s, "playing": False})
            r = c.post("/api/session/inspect", json={"f_hz": f, "bw_hz": 20e3, "seconds": 0.5}).json()
            assert r["signal_found"] and r["f_lo_hz"] < r["f_center_hz"] < r["f_hi_hz"]
            assert r["f_hi_hz"] - r["f_lo_hz"] == pytest.approx(r["obw_hz"], abs=0.3)
            return r, c.post(f"/api/session/inspections/{r['series_key']}/save").json()["observation_id"]
        r1, o1 = save(0.4, 100.15e6)                                  # 0.5 s from 0.4 s would cross the retune
        r2, o2 = save(1.0, 101.15e6)
        assert (r1["source"]["sample_start"], r1["source"]["sample_end"], r1["source"]["segment_id"]) == (N1 - 500_000, N1, uid + ".s0")
        assert (r2["source"]["sample_start"], r2["source"]["sample_end"], r2["source"]["segment_id"]) == (1_000_000, 1_500_000, uid + ".s1")
        assert abs(r2["f_center_hz"] - 101.15e6) < 500 and r2["settings"]["lna_gain_db"] == 24        # the second segment's settings
        c.delete("/api/session")

        def check():
            for o, r in ((o1, r1), (o2, r2)):
                s = c.get(f"/api/observations/{o}").json()
                a, b = r["source"]["sample_start"], r["source"]["sample_end"]
                assert s["available"], s["reason"]
                assert (s["sample_start"], s["sample_end"], s["recording_id"]) == (a, b, uid)
                assert bytes_of(Path(s["file"]), a, b) == whole[2 * a:2 * b]
                blk = source.read(store, lay, o)
                assert from_complex(blk.samples, "ci8").tobytes() == whole[2 * a:2 * b] and blk.center_freq_hz == (100e6 if o == o1 else 101e6)
                assert (s["center_hz"], s["width_hz"]) == (r["f_center_hz"], r["obw_hz"])             # centre and width are kept
                assert (s["freq_lower_hz"], s["freq_upper_hz"]) == (r["f_lo_hz"], r["f_hi_hz"])
            return Path(s["file"])
        check()
        assert c.get(f"/api/recordings/{rid}").json()["observations"] == [o1, o2]
        c.patch(f"/api/recordings/{rid}", json={"details": {"name": "renamed", "signal": "WBFM", "condition": "source on"}})
        assert check().name.endswith("_renamed.sigmf-meta")
        c.patch(f"/api/recordings/{rid}", json={"session": B})
        f = check()
        assert lay.session_of(f) == B
        # renamed and moved in Explorer, behind Tayf's back
        g = lay.unsorted / "recordings" / "my own name.sigmf-meta"
        g.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(f.with_suffix(".sigmf-data"), g.with_suffix(".sigmf-data")); shutil.move(f, g)
        assert check() == g                                            # found by its ID even before the list is refreshed
        assert next(r["id"] for r in c.get("/api/recordings").json() if r["uid"] == uid) == rid       # same row
        assert check() == g
        # a saved capture renamed in Explorer is found again too
        cap = Path(store.observation(o1)["iq_meta_path"])
        assert json.loads(cap.read_text())["global"]["tayf:source"] == r1["source"]
        for ext in (".sigmf-data", ".sigmf-meta"):
            cap.with_suffix(ext).rename(cap.with_name("elsewhere" + ext))
        c.get("/api/recordings")
        assert Path(store.observation(o1)["iq_meta_path"]).name == "elsewhere.sigmf-meta"
    with TestClient(create_app(tmp_path)) as c:                        # Tayf restarted, recording reopened
        store = c.app.state.store
        assert check() == g
        assert c.post("/api/session", json={"recording_id": rid}).status_code == 200
        check()
        c.delete("/api/session")
        d = g.with_suffix(".sigmf-data")                               # one changed sample is noticed, never served
        raw = bytearray(whole); raw[2 * (N1 - 10)] ^= 1; d.write_bytes(raw)
        s = c.get(f"/api/observations/{o1}").json()
        assert not s["available"] and "not the samples" in s["reason"]
        with pytest.raises(source.SourceError):
            source.read(store, lay, o1)
        assert c.get(f"/api/observations/{o2}").json()["available"]
        d.unlink(); g.unlink(); c.get("/api/recordings")
        assert "gone" in c.get(f"/api/observations/{o2}").json()["reason"]
        assert c.get("/api/observations/999").status_code == 404


def test_live_observation_keeps_its_raw_interval(tmp_path):
    from tayf.api.app import create_app
    with TestClient(create_app(tmp_path)) as c:
        c.post("/api/session/live", json={"radio": "sim", "center_hz": 98.0e6, "sample_rate_hz": 2e6, "lna_db": 32, "vga_db": 24})
        r = c.post("/api/session/inspect", json={"f_hz": 98.5e6, "bw_hz": 200e3, "seconds": 0.3}).json()
        assert r["signal_found"]
        o = c.post(f"/api/session/inspections/{r['series_key']}/save").json()["observation_id"]
        s = c.get(f"/api/observations/{o}").json()
        assert s["available"] and s["kind"] == "live capture" and (s["sample_start"], s["sample_end"]) == (0, 600_000)
        assert Path(s["file"]).parent.name == "raw" and Path(s["file"]).with_suffix(".sigmf-data").stat().st_size == 1_200_000
        store = c.app.state.store
        g = json.loads(Path(store.observation(o)["iq_meta_path"]).read_text())
        assert g["global"].get("tayf:antenna_id") is None                       # none chosen: none claimed
        # a prediction is kept as one; it is never an annotation, so it can never reach labels.csv
        assert g["global"]["tayf:prediction"]["label"] == s["prediction"]["label"] and g["annotations"] == []
        c.delete("/api/session")


def test_labels_csv_comes_from_the_headers_and_holds_no_prediction(tmp_path):
    import csv
    lay = Layout(tmp_path)
    p = two_segments(lay)
    annotate(p, "WBFM", None, 101.15e6, 20e3, t0_s=0.8, source="gen", verified=False)
    m = json.loads(p.read_text())
    m["global"]["tayf:prediction"] = {"label": "QPSK", "score": 0.9}
    p.write_text(json.dumps(m))
    table = lay.session_dir(A) / "labels.csv"
    first = table.read_text(); table.unlink()
    write_labels_csv(lay.session_dir(A))
    assert table.read_text() == first and "QPSK" not in first
    row = next(csv.DictReader(open(table, encoding="utf-8")))
    assert row["recording_id"] == m["global"]["tayf:recording_id"] and row["segment_id"].endswith(".s1") and row["verified"] == "False"
    assert (int(row["sample_start"]), int(row["sample_end"])) == (800_000, N1 + N2)
    assert (float(row["freq_lower_Hz"]), float(row["freq_upper_Hz"])) == (101.14e6, 101.16e6)


def test_the_load_and_a_signal_on_the_air_exclude_each_other(tmp_path):
    from tayf.store.db import Store
    from tayf.store.files import RecordingFiles
    lay, st = Layout(tmp_path), Store(tmp_path / "tayf.db")
    w = RecordingFiles(lay, st)
    rid = st.add_recording(SigMFRecording.open(two_segments(lay)))
    w.update(rid, antenna="load-50ohm", details={"signal": "Noise", "condition": "50 ohm load"})
    with pytest.raises(ValueError, match="choose the antenna"):
        w.update(rid, {"signal": "OOK", "condition": "source on"})
    with pytest.raises(ValueError, match="no antenna"):
        w.update(rid, antenna="nonsense")
    w.update(rid, {"signal": "OOK", "condition": "source on"}, antenna=None, antenna_note="wrongly filled in")
    m = json.loads(w.path(rid).read_text())
    assert "tayf:antenna_id" not in json.dumps(m) and m["global"]["tayf:antenna_note"] == "wrongly filled in"
    assert st.recording(rid)["antenna_id"] is None
    st.close()
