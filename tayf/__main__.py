"""Command line: python -m tayf <serve | synth | import-raw>."""
from __future__ import annotations

import argparse
from pathlib import Path

from .paths import DATA_DIR, ML_DIR, OBSERVATIONS_DIR, RECORDINGS_DIR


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
    lb.add_argument("--session", required=True, help="dd-mm-yyyy-place[-note], e.g. 16-11-2026-home-whip-window")
    lb.add_argument("--f", type=float, required=True); lb.add_argument("--bw", type=float, required=True)
    lb.add_argument("--condition", default="source on", help="source on | source off | empty band | 50 ohm load")
    lb.add_argument("--source", default=""); lb.add_argument("--config", default="")
    lb.add_argument("--twin", help="the source-off recording"); lb.add_argument("--distance", type=float)
    lb.add_argument("--family"); lb.add_argument("--notes", default="")
    lb.add_argument("--t0", type=float, default=0.0); lb.add_argument("--t1", type=float)
    lb.add_argument("--unverified", action="store_true", help="label not proven by a controlled source")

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

    a = p.parse_args()
    if a.cmd == "serve":
        import uvicorn
        from .api.app import create_app
        print(f"Tayf data folder (database, recordings, observations): {Path(a.data).resolve()}")
        uvicorn.run(create_app(a.data), host=a.host, port=a.port)
    elif a.cmd == "synth":
        from .synth import write_am, write_scene, write_wifi
        if a.scene == "wifi":
            print(write_wifi(Path(a.out or RECORDINGS_DIR / "synthetic_wifi"), datatype=a.datatype))
        elif a.scene == "am":
            print(write_am(Path(a.out or RECORDINGS_DIR / "synthetic_am"), datatype=a.datatype))
        else:
            print(write_scene(Path(a.out or RECORDINGS_DIR / "synthetic_scene"), datatype=a.datatype))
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
    elif a.cmd == "ml-real-build":
        from glob import glob
        from .ml.dataset import extract_features
        from .ml.real import build_dataset
        paths = glob(str(RECORDINGS_DIR / "*.sigmf-meta")) + glob(str(OBSERVATIONS_DIR / "*.sigmf-meta"))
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
