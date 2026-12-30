"""Command line: python -m tayf <serve | synth | import-raw>."""
from __future__ import annotations

import argparse
from pathlib import Path

from .paths import DATA_DIR, ML_DIR
from .store.layout import Layout


def main() -> None:
    p = argparse.ArgumentParser(prog="tayf")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="Run the dashboard")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--data", default=str(DATA_DIR), help="Folder for the database and recordings (default: the project's data folder)")

    g = sub.add_parser("synth", help="Write a synthetic test recording")
    g.add_argument("--scene", default="default", choices=["default", "am", "wifi"],
                   help="default: tone + WBFM + OOK at 100 MHz; am: AM at 120.700 MHz (1 kHz, 60 %%); wifi: OFDM packets at 2447 MHz")
    g.add_argument("--out", help="Base path (default: data/recordings/synthetic_<scene>)")
    g.add_argument("--datatype", default="ci8", choices=["ci8", "ci16_le", "cf32_le"])

    d = sub.add_parser("ml-synth", help="Generate the synthetic modulation dataset (Phase 4)")
    d.add_argument("--out", default=str(ML_DIR / "synthetic_v1"))
    d.add_argument("--per-class", type=int, default=2000)
    d.add_argument("--seed", type=int, default=0)

    fe = sub.add_parser("ml-features", help="Extract modulation features for a dataset (Phase 4)")
    fe.add_argument("--data", default=str(ML_DIR / "synthetic_v1"))
    fe.add_argument("--workers", type=int, default=None)

    ck = sub.add_parser("ml-check", help="Quality check of a recording at a frequency (before labelling)")
    ck.add_argument("recording"); ck.add_argument("--f", type=float, required=True, help="signal centre, Hz")
    ck.add_argument("--bw", type=float, required=True, help="width to analyse, Hz")
    ck.add_argument("--t0", type=float, default=0.0); ck.add_argument("--t1", type=float)

    lb = sub.add_parser("ml-label", help="Label a span of a real recording (SigMF annotation + data/real/labels.csv)")
    lb.add_argument("recording"); lb.add_argument("--label", required=True)
    lb.add_argument("--session", help="dd-mm-yyyy-place[-note]; default: the session folder the file is in")
    lb.add_argument("--f", type=float, required=True); lb.add_argument("--bw", type=float, required=True)
    lb.add_argument("--condition", help="source on | source off | empty band | 50 ohm load (default: what you said when naming the recording, else source on)")
    lb.add_argument("--source", default=""); lb.add_argument("--config", default="")
    lb.add_argument("--twin", help="the source-off recording"); lb.add_argument("--distance", type=float)
    lb.add_argument("--family"); lb.add_argument("--notes", default="")
    lb.add_argument("--t0", type=float, default=0.0); lb.add_argument("--t1", type=float)
    lb.add_argument("--unverified", action="store_true", help="label not proven by a controlled source")

    ev = sub.add_parser("ml-inspector-eval", help="Evaluate the Inspector's modulation estimate (real + synthetic) -> data/ml/inspector_eval/<name>")
    ev.add_argument("--name", default="baseline")
    ev.add_argument("--no-real", action="store_true", help="Synthetic sets only (fast)")
    ev.add_argument("--compare", nargs=2, metavar=("A", "B"), help="Print two earlier runs side by side instead")
    ev.add_argument("--no-guard", action="store_true", help="Without the distance check + family level (step 3)")
    ev.add_argument("--no-checks", action="store_true", help="Without the independent checks (step 4)")

    sub.add_parser("ml-preprocess-eval", help="Compare preprocessing variants on the real signals with the frozen model")

    sub.add_parser("ml-ood-fit", help="Fit the distance check (OOD guard) of the frozen model from synthetic train")

    og = sub.add_parser("data-organize", help="Move old flat-layout files into data/sessions/... (dry run unless --apply)")
    og.add_argument("--apply", action="store_true")

    rb = sub.add_parser("ml-real-build", help="Cut all labelled real recordings into examples + features")
    rb.add_argument("--out", default=str(ML_DIR / "real_v1"))
    rb.add_argument("--good-only", action="store_true")

    r = sub.add_parser("import-raw", help="Add SigMF metadata to a raw I/Q file (e.g. hackrf_transfer)")
    r.add_argument("path")
    r.add_argument("--fc", type=float, required=True, help="Center frequency in Hz")
    r.add_argument("--fs", type=float, required=True, help="Sample rate in Hz")
    r.add_argument("--datatype", default="ci8")
    r.add_argument("--antenna")
    r.add_argument("--amp", type=int, choices=[0, 1])
    r.add_argument("--lna", type=float, help="HackRF LNA (IF) gain, dB")
    r.add_argument("--vga", type=float, help="HackRF VGA (baseband) gain, dB")
    r.add_argument("--description", default="")

    dt = sub.add_parser("detect", help="Find the signals in a whole recording (every sample) and print them")
    dt.add_argument("recording"); dt.add_argument("--min-snr", type=float, default=6.0, help="dB over the local floor")
    dt.add_argument("--nfft", type=int, default=2048); dt.add_argument("--json", help="also write the full result here")
    ob = sub.add_parser("observations", help="Every saved observation: where its raw samples are, checked against their hash")
    ob.add_argument("--data", default=str(DATA_DIR))

    a = p.parse_args()
    if a.cmd == "serve":
        import uvicorn
        from .api.app import create_app
        print(f"Tayf data folder (database, recordings, observations): {Path(a.data).resolve()}")
        uvicorn.run(create_app(a.data), host=a.host, port=a.port)
    elif a.cmd == "observations":
        from .store import source
        from .store.db import Store
        from .store.layout import Layout
        store, lay = Store(Path(a.data) / "tayf.db"), Layout(a.data)
        for o in store.observations():
            s = source.status(store, lay, o["id"])
            edges = "edges not known" if s["freq_lower_hz"] is None else f"{s['freq_lower_hz'] / 1e6:.6f} to {s['freq_upper_hz'] / 1e6:.6f} MHz"
            print(f"#{o['id']:<4d} {edges:32s} " + (f"samples {s['sample_start']} to {s['sample_end']} of {Path(s['file']).name.removesuffix('.sigmf-meta')}: same samples"
                  if s["available"] else f"no raw samples: {s['reason']}")
                  + (f"; also in the recording {Path(s['full_recording']['file']).name.removesuffix('.sigmf-meta')} from sample {s['full_recording']['sample_start']}"
                     if s["kind"] == "live capture" and s["full_recording"]["available"] else ""))
    elif a.cmd == "detect":
        import json as _json
        from .core.sigmf_io import SigMFRecording
        from .dsp.detect import DetectorConfig
        from .dsp.engine import detect_recording
        from .receiver.profile import load_profile
        r = detect_recording(SigMFRecording.open(a.recording), DetectorConfig(min_snr_db=a.min_snr, edge_snr_db=min(3.0, a.min_snr / 2)),
                             a.nfft, load_profile(DATA_DIR / "receiver"))
        c = r["coverage"]
        print(f"{r['name']}: {r['duration_s']:.2f} s, {c['examined_pct']:g} % of the samples examined, "
              f"{100 * c['clipped_out'] / max(1, c['received']):.2f} % in clipped blocks, {len(r['breaks'])} breaks, {r['cost_s']} s")
        for t in r["tracks"]:
            print(f"  {t['f_center_hz'] / 1e6:11.4f} MHz  {t['bandwidth_hz'] / 1e3:8.1f} kHz  {t['max_snr_db']:5.1f} dB  "
                  f"{'spur ' if t['spur'] else ''}present {t['n_present']}x, first {t['present_s'][0][0] if t['present_s'] else '-'} s")
        if a.json:
            Path(a.json).write_text(_json.dumps(r, indent=1))
    elif a.cmd == "synth":
        from .synth import write_am, write_scene, write_wifi
        if a.scene == "wifi":
            print(write_wifi(Path(a.out or DATA_DIR / "test-signals" / "synthetic_wifi"), datatype=a.datatype))
        elif a.scene == "am":
            print(write_am(Path(a.out or DATA_DIR / "test-signals" / "synthetic_am"), datatype=a.datatype))
        else:
            print(write_scene(Path(a.out or DATA_DIR / "test-signals" / "synthetic_scene"), datatype=a.datatype))
    elif a.cmd == "ml-synth":
        from .ml.dataset import generate_synthetic
        print(generate_synthetic(a.out, a.per_class, a.seed))
    elif a.cmd == "ml-features":
        from .ml.dataset import extract_features
        extract_features(a.data, a.workers)
    elif a.cmd == "ml-check":
        import json as _json
        from .ml.real import check
        print(_json.dumps(check(a.recording, a.f, a.bw, a.t0, a.t1), indent=1))
    elif a.cmd == "ml-label":
        from .ml.real import annotate
        ann = annotate(a.recording, a.label, a.session, a.f, a.bw, a.condition, a.source, a.config, a.t0, a.t1,
                       a.twin, a.distance, a.family, a.notes, verified=not a.unverified)
        print(f"{ann['core:label']} ({ann['tayf:condition']}) in {a.session}: quality {ann['tayf:quality']}")
        for r in ann["tayf:quality_reasons"]:
            print("  -", r)
    elif a.cmd == "ml-inspector-eval":
        from .ml import inspector_eval as ie
        if a.compare:
            print(ie.compare(*a.compare))
        else:
            if a.no_guard:
                from .ml import classify
                classify.USE_GUARD = False
            if a.no_checks:
                from .ml import classify
                classify.USE_CHECKS = False
            ie.run(a.name, real=not a.no_real, guard=not a.no_guard)
    elif a.cmd == "ml-preprocess-eval":
        from .ml.preprocess_eval import main as preprocess_main
        preprocess_main()
    elif a.cmd == "ml-ood-fit":
        from .ml import ood
        from .ml.classify import MODEL_NAME, load_model
        g = ood.build(MODEL_NAME, list(map(str, load_model().classes_)))
        print(f"{ood.path_for(MODEL_NAME)}: thresholds", {c: round(float(t), 2) for c, t in zip(g.classes, g.thr)})
    elif a.cmd == "data-organize":
        from .store.organize import apply as do_apply, plan
        steps = plan(DATA_DIR)
        for st in steps:
            dst = st["dst"].relative_to(DATA_DIR) if st["dst"] is not None else "-"
            print(f"{st['kind']:12s} {Path(st['src_meta']).name:48s} -> {dst}")
        if a.apply:
            do_apply(DATA_DIR, steps)
        else:
            print(f"\n{len(steps)} files. Dry run: nothing changed. Run again with --apply to do it.")
    elif a.cmd == "ml-real-build":
        from .ml.dataset import extract_features
        from .ml.real import build_dataset
        paths = Layout(DATA_DIR).all_meta_files()
        print(build_dataset(paths, a.out, include_check=not a.good_only))
        extract_features(a.out, workers=1)
    elif a.cmd == "import-raw":
        from .core.models import ReceiverSettings
        from .core.sigmf_io import import_raw
        settings = ReceiverSettings(a.fc, a.fs, None if a.amp is None else bool(a.amp),
                                    a.lna, a.vga, a.antenna, hardware="HackRF One")
        print(import_raw(a.path, settings, a.datatype, description=a.description))


if __name__ == "__main__":
    main()
