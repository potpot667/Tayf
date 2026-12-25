"""How much do the preprocessing differences matter? Every in-spec real signal goes through the same
frozen model with ONE preprocessing step changed at a time, against classifier-v1 (what the Inspector
uses). Diagnostic only: nothing here is used by the app, and no variant is adopted by running it.

  classifier-v1     the reference
  dataset-v1        the channel cut used to build real_v1 (whole capture, double precision, no line
                    replacement, DC left in)
  no-line-replace   classifier-v1 without replacing receiver lines
  no-dc-removal     classifier-v1 on the raw capture
  float16-unit-rms  windows scaled to unit rms and rounded to float16, as the dataset stores them
  requested-width   channel sized by the selected width instead of the measured bandwidth
  inspector-v1      the tapered measuring channel fed to the model (the combination to avoid)

    python -m tayf ml-preprocess-eval      -> data/ml/preprocess_eval/{signals,summary}.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..dsp import preprocess as pp
from ..dsp.dc import remove_dc
from ..dsp.inspect import inspect
from ..paths import DATA_DIR, ML_DIR
from ..receiver.profile import load_profile
from . import ood as ood_mod
from . import signal_level as sl
from .classify import MAX_CAPTURE_S, MAX_WINDOWS, MODEL_NAME, load_model
from .features import FEATURE_NAMES
from .train import CLASSIFIER_FEATURES

OUT = ML_DIR / "preprocess_eval"
REF = "classifier-v1"


def variants(raw: np.ndarray, fs: float, off: float, obw: float, width: float, lines) -> dict:
    """{name: (channel, rate, store_as_float16)}; raw = the capture before DC removal."""
    x = remove_dc(raw)
    notch = {"notch_offsets": lines, "notch_half_hz": sl.NOTCH_HALF_HZ}
    out4, wide4 = min(4 * obw, fs), min(4 * width, fs)
    v1 = pp.cut(x, fs, off, pp.CLASSIFIER_V1, fs_out=out4, **notch)
    return {REF: (*v1, False),
            "dataset-v1": (*pp.cut(raw, fs, off, pp.DATASET_V1, fs_out=out4), False),
            "no-line-replace": (*pp.cut(x, fs, off, pp.CLASSIFIER_V1, fs_out=out4), False),
            "no-dc-removal": (*pp.cut(raw, fs, off, pp.CLASSIFIER_V1, fs_out=out4, **notch), False),
            "float16-unit-rms": (*v1, True),
            "requested-width": (*pp.cut(x, fs, off, pp.CLASSIFIER_V1, fs_out=wide4, **notch), False),
            "inspector-v1": (*pp.cut(x, fs, off, pp.INSPECTOR_V1, width_hz=width), False)}


def features_of(y: np.ndarray, fs: float, f16: bool) -> np.ndarray:
    w, _, _ = sl.select_windows(y, fs, "burst", MAX_WINDOWS)
    if f16 and len(w):
        w = np.stack([z / np.sqrt(np.mean(np.abs(z) ** 2)) for z in np.asarray(w)])
        w = (w.real.astype(np.float16).astype(np.float32) + 1j * w.imag.astype(np.float16).astype(np.float32)).astype(np.complex64)
    return sl.window_features(w, fs)


def run(progress=print) -> pd.DataFrame:
    from .real import _open
    from .signal_eval import signals
    model, guard = load_model(), ood_mod.load(MODEL_NAME)
    prof = load_profile(DATA_DIR / "receiver") or {}
    cols = [FEATURE_NAMES.index(f) for f in CLASSIFIER_FEATURES]
    rows = []
    for g in signals():
        rec = _open(g["meta"])
        fs = rec.settings.sample_rate_hz
        f0, width = (g["lo"] + g["hi"]) / 2, g["hi"] - g["lo"]
        if fs / width < sl.MIN_OVERSAMPLING:
            continue                                            # Wi-Fi at 20 MS/s: the model refuses it anyway
        a = min(g["starts"])
        blk = rec.read(a, int(min(max(g["ends"]) - a, 4 * fs)))
        off = f0 - blk.center_freq_hz
        ins = inspect(remove_dc(blk.samples[:int(2 * fs)]), fs, off, width)
        if not ins.signal_found:
            continue
        obw, fc = min(ins.obw_hz, width), blk.center_freq_hz + ins.f_center_hz
        n = int(fs * max(MAX_CAPTURE_S, MAX_WINDOWS * sl.SNIPPET_LEN / (4 * obw)))
        lines = [l - fc for l in sl.receiver_lines(fc - 2 * obw, fc + 2 * obw, prof)]
        ref = None
        for name, (y, fsc, f16) in variants(blk.samples[:n], fs, fc - blk.center_freq_hz, obw, width, lines).items():
            F = features_of(y, fsc, f16)
            r = sl.decide(model, F, ood=guard)
            p = np.array([r.mean_proba.get(str(c), 0.0) for c in model.classes_])
            ref = p if name == REF else ref
            rows.append({"variant": name, "label": g["label"], "file": g["file"], "f_MHz": round(f0 / 1e6, 4),
                         "decision": r.decision, "score": r.confidence, "n_valid": r.n_valid, "n_windows": r.n_windows,
                         "snr_est_db": float(np.median(F[:, FEATURE_NAMES.index("snr_est_db")])) if len(F) else None,
                         "distance": (r.ood or {}).get("distance"), "correct": r.decision == g["label"],
                         "max_dp": float(np.abs(p - ref).max()),
                         **{f"F_{c}": float(np.median(F[:, k])) for c, k in zip(CLASSIFIER_FEATURES, cols) if len(F)}})
        progress(f"{g['label']:5s} {g['file'][:40]:40s} " + "  ".join(f"{r['variant'][:9]}:{r['decision']}" for r in rows[-7:]))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Per variant: answers that changed, right answers, probability and window-SNR shift, against REF."""
    key = ["file", "f_MHz"]
    ref = df[df["variant"] == REF].set_index(key)
    out = []
    for v, d in df.groupby("variant", sort=False):
        d = d.set_index(key).loc[ref.index]
        out.append({"variant": v, "signals": len(d), "right": int(d["correct"].sum()),
                    "decision_changed": int((d["decision"] != ref["decision"]).sum()),
                    "median_max_dp": round(float(d["max_dp"].median()), 5), "worst_max_dp": round(float(d["max_dp"].max()), 4),
                    "median_window_snr_shift_db": round(float((d["snr_est_db"] - ref["snr_est_db"]).median()), 3)})
    return pd.DataFrame(out)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = run()
    df.to_csv(OUT / "signals.csv", index=False)
    s = summarize(df)
    s.to_csv(OUT / "summary.csv", index=False)
    print(s.to_string(index=False))
