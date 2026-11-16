"""Phase 4 step 6: labelling real recordings and cutting them into examples."""
import json

import numpy as np
import pytest

from tayf.ml.dataset import load
from tayf.ml.real import annotate, build_dataset, check, flat_channel
from tayf.ml.spec import SNIPPET_LEN
from tayf.synth import write_am


@pytest.fixture(scope="module")
def am_recording(tmp_path_factory):
    # synthetic AM recording: carrier 120.700 MHz, span centred 120.5 MHz at 2 MS/s (offset tuning)
    return write_am(tmp_path_factory.mktemp("rec") / "am", datatype="ci8")


def test_label_is_written_as_sigmf_annotation_with_session_and_evidence(am_recording, tmp_path):
    ann = annotate(am_recording, "AM", "14-11-2026-lab-whip-desk", 120.7e6, 10e3, source="synthetic AM", config="1 kHz 60 %",
                   labels_csv=tmp_path / "labels.csv")
    meta = json.loads(open(am_recording).read())
    assert meta["annotations"][0]["core:label"] == "AM" and meta["global"]["tayf:sessions"] == ["14-11-2026-lab-whip-desk"]
    assert ann["core:label"] == "AM" and ann["tayf:session"] == "14-11-2026-lab-whip-desk"
    assert ann["tayf:evidence"]["signal_found"] and abs(ann["tayf:evidence"]["f_center_hz"] - 120.7e6) < 1e3
    assert ann["tayf:evidence"]["lo_in_channel"] is False
    assert (tmp_path / "labels.csv").read_text().count("14-11-2026-lab-whip-desk") == 1
    with pytest.raises(ValueError):
        annotate(am_recording, "AM", "lab-1", 120.7e6, 10e3, labels_csv=None)        # bad session ID
    with pytest.raises(ValueError):
        annotate(am_recording, "AM", "31-02-2026-lab", 120.7e6, 10e3, labels_csv=None)   # not a real date
    with pytest.raises(ValueError):
        annotate(am_recording, "AM", "14-11-2026-lab-whip-desk", 120.7e6, 10e3, condition="empty band", labels_csv=None)


def test_lo_in_channel_and_empty_band_rules(am_recording):
    assert check(am_recording, 120.5e6 + 20e3, 30e3)["lo_in_channel"]            # next to the LO (120.5 MHz)
    ann = annotate(am_recording, "Noise", "14-11-2026-lab-whip-desk", 120.9e6, 10e3, condition="empty band", labels_csv=None)
    assert ann["tayf:quality"] == "good" and not ann["tayf:evidence"]["signal_found"]


def test_build_dataset_cuts_flat_channel_snippets_by_session(am_recording, tmp_path):
    info = build_dataset([am_recording], tmp_path / "real", progress=None)
    x, metas = load(tmp_path / "real")
    assert info["counts"]["AM"] >= 8 and x.shape[1] == SNIPPET_LEN
    am = [m for m in metas if m["label"] == "AM"]
    assert all(m["group"] == "14-11-2026-lab-whip-desk" and m["source"] == "real" for m in am)
    assert all(3.0 <= m["params"]["channel_ratio"] <= 8.0 and m["params"]["in_spec"] for m in am)


def test_flat_channel_keeps_a_flat_noise_floor():
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(400_000) + 1j * rng.standard_normal(400_000)).astype(np.complex64)
    y, fs = flat_channel(x, 2e6, 300e3, 100e3)
    p = np.abs(np.fft.fft(y)) ** 2
    edge, mid = p[len(p) // 2 - 200: len(p) // 2 + 200].mean(), p[:200].mean()   # Nyquist edge vs centre
    assert abs(10 * np.log10(edge / mid)) < 1.0 and abs(fs - 100e3) < 1e3


def test_session_id_is_date_place_and_optional_note():
    from datetime import date
    from tayf.store.layout import parse_session
    assert parse_session("16-11-2026-home-whip-window") == {"date": date(2026, 11, 16), "place": "home", "note": "whip window"}
    assert parse_session("18-11-2026-balcony")["note"] == ""
    for bad in ["S20261116-home", "2026-11-16-home", "16-11-2026", "16-11-2026-Home", "16-11-2026-home_whip", "16-13-2026-home"]:
        with pytest.raises(ValueError):
            parse_session(bad)
