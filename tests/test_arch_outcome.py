"""Separate outcomes (tayf.ml.outcome), both OOD distances, evidence placed in frequency and time
(tayf.dsp.evidence), and acquisition quality kept with an inspection and its saved capture."""
import json

import numpy as np
import pandas as pd
import pytest

import tayf  # noqa: F401
from tayf.core.models import ReceiverSettings
from tayf.core.sigmf_io import SigMFRecording, write_recording
from tayf.dsp import evidence as ev, verify as v
from tayf.ml import classify as cl, outcome, signal_level as sl
from tayf.ml.features import FEATURE_NAMES
from tayf.ml.ood import fit
from tayf.session.manager import SessionManager
from tayf.store.db import Store
from test_phase4_checks import FS, N, _ble_packet_iq, _dsss, _noise, _ofdm, _with_noise

HAVE_MODEL = cl.MODEL_PATH.exists()


# ------------------------------------------------------------------ item 5: where the evidence is
def test_barker_located_in_time_and_frequency():
    rng = np.random.default_rng(2)
    x = _dsss(rng)
    x[int(0.25 * FS):] = 0                                                    # DSSS only in the first half
    x = x * np.exp(2j * np.pi * 0.6e6 / FS * np.arange(N))                    # carrier 0.6 MHz off
    r = v.dsss_barker((x + _noise(rng, 0.05)).astype(np.complex64), FS, 0, 20e6)
    w = r["where"]
    assert r["result"] == "pass" and abs(w["f_center_hz"] - 0.6e6) < 2e3
    assert w["intervals_ms"][0][0] < 2 and 245 < w["intervals_ms"][-1][1] <= 251
    assert abs(w["total_ms"] - 125) <= 2                                      # packets on 50 % of 250 ms


def test_prefix_located_in_time_and_frequency():
    rng = np.random.default_rng(1)
    x = _ofdm().copy()
    x[int(0.2 * FS):] = 0
    r = v.ofdm_cyclic_prefix(_with_noise(x, 10.0, rng), FS, 0, 18e6)
    w = r["where"]
    assert r["result"] == "pass" and w["intervals_ms"][-1][1] <= 202
    assert 12e6 < w["f_hi_hz"] - w["f_lo_hz"] <= 18e6 and abs(w["f_center_hz"]) < 2e6


def test_ble_packet_located():
    rng = np.random.default_rng(4)
    pkt, _, _ = _ble_packet_iq(rng)
    fs, at = 4e6, 20_000
    x = _noise(rng, 0.01, int(0.05 * fs))
    x[at:at + len(pkt)] += pkt
    x = (x * np.exp(2j * np.pi * 1.03e6 * np.arange(len(x)) / fs)).astype(np.complex64)      # +30 kHz crystal error
    r = v.ble_identity(x, fs, 2401e6, 2402e6)
    w = ev.to_absolute(r["where"], 2401e6)
    (a, b), = w["intervals_ms"]
    assert abs(a - 1e3 * at / fs) < 0.01 and abs(b - 1e3 * (at + len(pkt)) / fs) < 0.012
    assert abs(w["f_center_hz"] - 2402.03e6) < 15e3
    assert abs(r["value"]["devices"][0]["f_hz"] - 2402.03e6) < 15e3


def test_association_of_evidence_with_the_selected_signal():
    slot, on = 1e-3, np.zeros(100, bool)
    on[10:20] = True                                                           # the signal: 10-20 ms
    def w(a, b, f=100e6):
        return ev.where(f - 5e5, f + 5e5, [[a, b]], 0.1, "", "")
    s = ev.associate(w(0.010, 0.015), 100e6, 1e6, (slot, on))
    assert s["state"] == "same band and time" and s["signal_time_covered_pct"] == 50 and s["evidence_in_signal_pct"] == 100
    s = ev.associate(w(0.040, 0.050), 100e6, 1e6, (slot, on))
    assert s["state"] == "same band, other time" and s["signal_time_covered_pct"] == 0
    s = ev.associate(w(0.010, 0.015, 103e6), 100e6, 1e6, (slot, on))
    assert s["state"] == "other band" and s["frequency_overlap_pct"] == 0 and s["f_offset_hz"] == 3e6


def test_a_crashing_check_is_marked_and_stops_no_other(monkeypatch):
    rng = np.random.default_rng(1)
    monkeypatch.setattr(v, "dsss_barker", lambda *a: 1 / 0)
    r = cl._apply_checks(cl._result("Unknown", "x", "ml", "unknown"), _with_noise(_ofdm(), 10.0, rng), FS, 2412e6, 2412e6, 17e6)
    c = {c["check"]: c for c in r["checks"]}
    assert r["status"] == "verified" and "division" in c["DSSS Barker code"]["error"] and c["OFDM cyclic prefix"]["result"] == "pass"
    assert c["OFDM cyclic prefix"]["association"]["state"].startswith("same band")


# ------------------------------------------------------------------ item 4: both distances
def test_absolute_and_relative_distance_are_independent():
    rng = np.random.default_rng(0)
    F, y, g = [], [], []
    for c, m, sd in (("A", 0.0, 1.0), ("B", 0.5, 0.3)):                         # B is the tighter class
        for k in range(40):
            F.append(rng.normal(m, sd, (20, len(FEATURE_NAMES)))); y += [c] * 20; g += [f"{c}{k}"] * 20
    F = np.vstack(F).astype(np.float32)
    F[:, FEATURE_NAMES.index("snr_est_db")] += 20                              # every window valid
    guard = fit(pd.DataFrame(F, columns=FEATURE_NAMES).assign(label=y, group=g, split="train"))
    typical = rng.normal(0, 1, (30, len(FEATURE_NAMES))).astype(np.float32)
    typical[:, FEATURE_NAMES.index("snr_est_db")] += 20
    far = typical - 3                                                          # outside A's own range, but still clearly nearer A than B
    d1, d2 = guard.distances(typical, "A"), guard.distances(far, "A")
    assert d1["absolute"]["inside"] and d1["relative"]["within_limit"]
    assert not d2["absolute"]["inside"] and d2["relative"]["within_limit"]     # only the absolute one sees it
    assert d2["relative"]["nearest_other"] == "B" and set(d2["per_class"]) == {"A", "B"}
    c = guard.check(far, "A")                                                  # what decides is unchanged
    assert d2["relative"]["value"] == c["distance"] and d2["relative"]["limit"] == c["threshold"]


# ------------------------------------------------------------------ items 2 and 7: separate answers
def _r(found=True, **kw):
    return {"signal_found": found, "snr_db": 20.0 if found else None, "f_center_hz": 1e8, "obw_hz": 1e4, "notes": [], **kw}


Q = {"state": "good", "continuity": "continuous", "issues": [], "clipping": {"samples": 0, "intervals_ms": []}, "discontinuities": []}


def _mod(decision, status, reason=None, **kw):
    m = cl._result(decision, "basis", "ml", status, reason=reason, **kw)
    m["estimate"] = {k: m[k] for k in ("decision", "status", "basis", "evidence", "reason")}
    return m


def test_each_situation_has_its_own_outcome():
    def o(r, m, q=Q):
        x = outcome.build(r, m, q)
        return (x["processing"]["state"], x["presence"]["state"], x["classification"]["state"], x["uncertainty"]["state"],
                [c["code"] for c in x["uncertainty"]["reasons"]])
    assert o(_r(), _mod("OOK", "identified")) == ("complete", "present", "class", "resolved", [])
    assert o(_r(), _mod("Unknown", "unknown", "low_score")) == ("complete", "present", "none", "unresolved", ["low_score"])
    # a measured signal without a usable window: the old answer was "Noise"
    assert o(_r(), _mod("Noise", "no_signal", "no_usable_window")) == ("complete", "present", "none", "unresolved", ["no_usable_window"])
    assert o(_r(), _mod("Noise", "identified")) == ("complete", "present", "none", "unresolved", ["model_says_noise"])
    # a crash: the old answer was "Unknown"
    assert o(_r(), _mod("Unknown", "error")) == ("partial", "present", "failed", "not_applicable", ["classifier_error"])
    assert o(_r(), _mod("Unknown", "refused", "lo_in_channel")) == ("complete", "present", "not_attempted", "not_applicable", ["lo_in_channel"])
    assert o(_r(False), _mod(None, "no_signal", "not_present")) == ("complete", "not_detected", "not_attempted", "not_applicable", ["not_present"])
    e = outcome.ProcessingError("capture", RuntimeError("no samples")).outcome()
    assert e["presence"]["state"] == "undetermined" and e["processing"]["state"] == "failed" and str(e["processing"]["errors"][0]["message"]) == "no samples"


def test_verification_does_not_hide_the_models_answer():
    m = _mod("OOK", "identified", confidence=0.9)
    m.update(decision="GFSK", status="verified", verified=["GFSK"],
             checks=[{"check": "BLE decode", "result": "pass", "value": {}, "where": {}, "association": {"state": "same band, other time"}}])
    x = outcome.build(_r(), m, Q)
    assert x["classification"]["label"] == "GFSK" and x["classification"]["source"] == "verification"
    assert x["classification"]["model_label"] == "OOK"
    assert {"evidence_elsewhere", "check_outranks_model"} <= {c["code"] for c in x["uncertainty"]["cautions"]}


def test_every_reason_code_is_documented():
    import inspect as pyinspect
    import re
    used = re.findall(r'reason="(\w+)"', pyinspect.getsource(cl) + pyinspect.getsource(sl))
    used += re.findall(r'res\.reason = .*?"(\w+)"$', pyinspect.getsource(sl), re.M)
    assert len(used) >= 10 and set(used) <= set(outcome.REASONS)


@pytest.fixture()
def session(tmp_path):
    """2 MS/s, 2 s: on/off keyed carrier at +300 kHz, 20 clipped samples at 0.5 s."""
    fs, n = 2e6, 4_000_000
    rng = np.random.default_rng(0)
    x = _noise(rng, 2e-4, n)
    t = np.arange(n) / fs
    x += (0.1 * (np.floor(t / 1e-3) % 2) * np.exp(2j * np.pi * 300e3 * t)).astype(np.complex64)
    x[1_000_000:1_000_020] = 1.2
    write_recording(tmp_path / "rec" / "ook", x, ReceiverSettings(100e6, fs, hardware="test"))
    st = Store(tmp_path / "t.db")
    st.scan_folder(tmp_path / "rec")
    m = SessionManager(st, tmp_path)
    m.open_recording(st.recordings()[0]["id"])
    yield m
    m.close()
    st.close()


@pytest.mark.skipif(not HAVE_MODEL, reason="frozen model not in data/ml/models")
def test_inspection_carries_every_block_and_the_saved_file_keeps_quality(session):
    r = session.inspect(f_hz=100.3e6, bw_hz=20e3, seconds=2.0)
    o, mod = r["outcome"], r["modulation"]
    json.dumps(r)                                                               # goes through the API and the database
    assert o["schema"] == 2 and o["presence"]["state"] == "present" and o["processing"]["state"] == "complete"
    ml = o["evidence"]["ml"]
    assert ml["ran"] and len(ml["windows"]) == mod["n_windows"] and ml["probabilities"] == mod["mean_proba"]
    valid = [w for w in ml["windows"] if w["valid"]]
    mean = np.mean([w["proba"][mod["model_top"]] for w in valid])
    assert abs(mean - mod["confidence"]) < 1e-3                                 # the windows explain the score
    assert ml["windows_clipped"] >= 1 and any(w["t0_ms"] <= 500 <= w["t1_ms"] and w["clipped"] for w in ml["windows"])
    assert o["evidence"]["distance"]["relative"]["used_for_decision"] and not o["evidence"]["distance"]["absolute"]["used_for_decision"]
    assert r["acquisition"]["clipping"]["samples"] == 20 and r["acquisition"]["clipping"]["intervals_ms"] == [[500.0, 501.0]]
    assert r["preprocessing"]["inspector"]["id"] == "inspector-v1" and r["preprocessing"]["classifier"]["id"] == "classifier-v1"
    s = session.save_inspection(r["series_key"])
    b = SigMFRecording.open(s["iq_path"])
    from tayf.core.quality import measure_quality
    q = measure_quality(b.read(0, b.n_samples))
    assert q["inherited"] and q["clipping"]["samples"] == 20                    # a filtered file alone could not show it
    half = b.n_samples // 4 * 1
    assert measure_quality(b.read(half - 1000, 2000))["clipping"]["intervals_ms"][0][0] > 0


def test_failed_measurement_is_not_a_missing_signal(session, monkeypatch):
    import tayf.session.manager as mg
    monkeypatch.setattr(mg, "inspect_signal", lambda *a, **k: 1 / 0)
    with pytest.raises(outcome.ProcessingError) as e:
        session.inspect(f_hz=100.3e6, bw_hz=20e3, seconds=0.5)
    assert e.value.stage == "measurement" and e.value.outcome()["presence"]["state"] == "undetermined"


def test_api_error_keeps_detail_and_adds_the_outcome(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import tayf.session.manager as mg
    from tayf.api.app import create_app
    with TestClient(create_app(tmp_path / "data")) as c:
        rid = c.post("/api/recordings/synthetic").json()["id"]
        c.post("/api/session", json={"recording_id": rid})
        r = c.post("/api/session/inspect", json={"f_hz": 200e6, "bw_hz": 20e3, "seconds": 0.5})
        assert r.status_code == 409 and "tune to it first" in r.json()["detail"]                 # a refused request, as before
        monkeypatch.setattr(mg, "inspect_signal", lambda *a, **k: 1 / 0)
        r = c.post("/api/session/inspect", json={"f_hz": 100.65e6, "bw_hz": 20e3, "seconds": 0.5})
        assert r.status_code == 500 and "division" in r.json()["detail"]
        assert r.json()["outcome"]["processing"]["state"] == "failed"
        assert c.get("/api/session/detections/offline").json()["state"] in ("running", "done")
        c.delete("/api/session")
