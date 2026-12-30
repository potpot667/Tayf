"""One-off (2026-12-26): give the existing files their permanent IDs, and the observations saved before that date
what can be PROVEN about their raw samples and frequency edges. Dry run unless --apply. Headers and database only:
no sample file is opened for writing.

    python scripts/link_old_observations.py [--data data] [--checksums <backup>/raw_checksums.json] [--apply]

Raw samples: an observation can only have come from a raw file that was being recorded at that moment. Without
an overlap in time there is nothing to link, and the observation says so (raw_link = none).
Frequency edges: the saved channel is exactly what the Inspector's spectrum was computed on. The same computation is
repeated; its edges are accepted only if it also gives the stored centre and width again (within 1 Hz).
"""
import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import tayf                                                         # noqa: F401  (DLL path, before SciPy)
import numpy as np
import scipy.signal as sps

from tayf.core.sigmf_io import SigMFRecording, add_ids, write_json
from tayf.dsp import inspect as I
from tayf.store.db import Store, prediction_of
from tayf.store.layout import Layout

NOTE = ("Saved before raw samples were kept (26 Dec 2026): made live, and no recording of that moment exists. "
        "Only the filtered channel exists.")


def edges(cap: SigMFRecording, m: dict, s: dict):
    """(lower, upper) of the 99 % bandwidth from the saved channel, or None if the stored numbers do not come out again."""
    y, fsc, f0 = cap.read(0, cap.n_samples).samples, cap.settings.sample_rate_hz, cap.settings.center_freq_hz
    nfft = int(min(4096, max(256, 2 ** np.floor(np.log2(len(y) / 8)))))
    f, p = sps.welch(y, fsc, nperseg=nfft, return_onesided=False, scaling="density", detrend=False)
    f, p = np.fft.fftshift(f), np.fft.fftshift(p)
    ok = (np.abs(f + f0 - s["center_freq_hz"]) < I.SPAN_FRAC * s["sample_rate_hz"]) & (np.abs(f) < 0.4 * fsc)
    f, p = f[ok], p[ok]
    noise, clean = I.fcme(p, I.threshold_factor(1e-3, max(1.0, 0.95 * (2 * len(y) / nfft - 1))), 0.1)
    c, obw, _, _, lo, hi = I._bandwidths(f, p, noise, I.own_signal(f, ~clean, m["requested_bw_hz"]))
    return (round(f0 + lo, 1), round(f0 + hi, 1)) if abs(f0 + c - m["f_center_hz"]) < 1 and abs(obw - m["obw_hz"]) < 1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--checksums"); ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    lay = Layout(a.data)
    sums = {x["file"]: x["sha512"] for x in json.loads(Path(a.checksums).read_text())} if a.checksums else {}
    files = [*lay.all_meta_files(), *(p for d in lay.recording_folders() if d == lay.test_signals or d.name == "raw" for p in sorted(d.glob("*.sigmf-meta")))]
    new, ids = 0, {}
    for p in files:
        m = json.loads(p.read_text())
        changed = add_ids(m)
        h = sums.get(p.with_suffix(".sigmf-data").relative_to(lay.root).as_posix())
        if h and "core:sha512" not in m["global"]:
            m["global"]["core:sha512"] = h; changed = True
        ids[p.name.removesuffix(".sigmf-meta")] = m["global"]["tayf:recording_id"]
        if changed:
            new += 1
            if a.apply:
                write_json(p, m)
    for p in files:                                                 # source-off twins: by ID too
        m = json.loads(p.read_text())
        todo = [x for x in m.get("annotations", []) if x.get("tayf:twin") in ids and not x.get("tayf:twin_id")]
        for x in todo:
            x["tayf:twin_id"] = ids[x["tayf:twin"]]
        if todo and a.apply:
            write_json(p, m)
    print(f"{len(files)} files, {new} without a permanent ID or checksum")
    raw = [r for r in map(SigMFRecording.open, files) if r.raw_adc]
    import sqlite3
    db = sqlite3.connect(f"file:{(lay.root / 'tayf.db').as_posix()}?mode=ro", uri=True); db.row_factory = sqlite3.Row
    obs = [dict(o) for o in db.execute("SELECT * FROM observations ORDER BY id")]
    db.close()
    store = Store(lay.root / "tayf.db") if a.apply else None
    if store:
        for d in lay.recording_folders():
            store.scan_folder(d)
    n_edge = 0
    for o in obs:
        if o.get("raw_link"):
            continue
        m, s, cap = json.loads(o["measurements_json"]), json.loads(o["settings_json"]), SigMFRecording.open(o["iq_meta_path"])
        t = datetime.fromisoformat(o["time"])
        over = [r.name for r in raw if r.start_time < t + timedelta(seconds=cap.duration_s) and r.start_time + timedelta(seconds=r.duration_s) > t]
        if over:
            print(f"#{o['id']}: overlaps {over}: look at it by hand"); continue
        e = edges(cap, m, s)
        n_edge += e is not None
        print(f"#{o['id']}: no raw samples; edges " + (f"{e[0]:.1f} to {e[1]:.1f} Hz" if e else "not recoverable"))
        if store:
            pr = prediction_of(m)
            store.set_observation_source(o["id"], None, NOTE)
            store.update_observation(o["id"], freq_lower_hz=e and e[0], freq_upper_hz=e and e[1], edges_basis="measured again" if e else "not recoverable",
                                     predicted_label=pr["label"], predicted_score=pr["score"], predicted_status=pr["status"], predicted_model=pr["model"])
            h = json.loads(cap.meta_path.read_text())
            h["global"]["tayf:source"] = {"kind": "none", "note": NOTE}
            if e:
                h["global"].setdefault("tayf:measured", {}).update(f_lo_hz=e[0], f_hi_hz=e[1])
            write_json(cap.meta_path, h)
    print(f"{len(obs)} observations: {n_edge} edges recovered{'' if a.apply else '  (dry run)'}")


if __name__ == "__main__":
    main()
