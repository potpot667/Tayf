"""Zero-shot check of a pretrained classifier (CVNet-RF, RadioML 2018.01A) on Tayf's windows.

No training. Two halves, because the model needs PyTorch and the tayf env has none:
  1. export()   (tayf env): the real signals' burst-aligned windows (exactly as signal_eval with
     SELECTION='burst', spur notch on) + a synthetic val sanity set (SNR >= 10 dB) -> windows.npz
  2. scripts/cvnet_rf_infer.py (PyTorch env) -> probs.npz
  3. score()    (tayf env): the same signal-level vote / Unknown rules as our models, with a class
     mapping between the two label sets; XGBoost (frozen) on the same signals for comparison.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..paths import ML_DIR
from . import signal_eval as se
from . import signal_level as sl
from .real import CHANNEL_RATIO, _open, flat_channel, read_span

OUT = ML_DIR / "pretrained_eval_v1"
# CVNet-RF class -> the Tayf labels it counts as correct for
CVNET_TO_TAYF = {"OOK": {"OOK"}, "FM": {"WBFM", "NBFM"}, "GMSK": {"GMSK", "GFSK"}, "AM-DSB-WC": {"AM"},
                 "BPSK": {"BPSK"}, "QPSK": {"QPSK"}, "16QAM": {"16QAM"}}
NO_COUNTERPART = {"Noise", "2FSK", "OFDM"}          # a correct model abstains (Unknown) on these
SYN_PER_CLASS = 100


def export(seed: int = 0) -> dict:
    """windows.npz: win_real (n, 4096) + sid/valid per window; win_syn + label/snr."""
    from .dataset import load
    OUT.mkdir(parents=True, exist_ok=True)
    prof = se._profile()
    W, sid, valid, rows = [], [], [], []
    for i, g in enumerate(se.signals()):
        rec = _open(g["meta"]); fs0 = rec.settings.sample_rate_hz
        x, fs, fc = read_span(g["meta"], min(g["starts"]) / fs0, max(g["ends"]) / fs0)
        y, fsc = flat_channel(x, fs, g["f0"] - fc, CHANNEL_RATIO * g["width"])
        y = sl.notch_lines(y, fsc, [l - g["f0"] for l in sl.receiver_lines(g["f0"] - fsc / 2, g["f0"] + fsc / 2, prof)])
        w, _, info = sl.burst_windows(y, fsc)
        v = sl.valid_windows(sl.window_features(w, fsc)) if len(w) else np.zeros(0, bool)
        W.append(w); sid += [f"S{i:03d}"] * len(w); valid.append(v)
        rows.append({"sid": f"S{i:03d}", "label": g["label"], "session": g["session"], "file": rec.name,
                     "ratio": fsc / g["width"], "in_spec": fsc / g["width"] >= sl.MIN_OVERSAMPLING,
                     "held_out": g["label"] in ("DSSS", "OQPSK-HS", "4FSK-dPMR"), "mode": info["mode"]})
    X, meta = load(ML_DIR / "synthetic_v1")
    rng = np.random.default_rng(seed)
    pick = []
    for lab in sorted({m["label"] for m in meta}):
        idx = [k for k, m in enumerate(meta) if m["label"] == lab and m["split"] == "val"
               and (m["snr_db"] is None or m["snr_db"] >= 10)]
        pick += list(rng.choice(idx, min(SYN_PER_CLASS, len(idx)), replace=False))
    np.savez(OUT / "windows.npz", win_real=np.concatenate(W).astype(np.complex64), sid=np.array(sid),
             valid=np.concatenate(valid), win_syn=X[pick].astype(np.complex64),
             syn_label=np.array([meta[k]["label"] for k in pick]),
             syn_snr=np.array([meta[k]["snr_db"] if meta[k]["snr_db"] is not None else np.nan for k in pick], float))
    pd.DataFrame(rows).to_csv(OUT / "signals.csv", index=False)
    return {"real_windows": int(sum(len(w) for w in W)), "syn_windows": len(pick)}


def _right(pred: str, label: str) -> bool:
    return label in CVNET_TO_TAYF.get(pred, set())


def score(unknown_conf: float = sl.UNKNOWN_CONF) -> dict:
    d = np.load(OUT / "windows.npz"); p = np.load(OUT / "probs.npz")
    S = pd.read_csv(OUT / "signals.csv")
    classes = p["classes"]
    out = {}
    # --- synthetic sanity (per window, no vote)
    syn = []
    for kind in ("complex", "real"):
        P = p[f"{kind}_syn"]; top = classes[P.argmax(1)]; conf = P.max(1)
        for lab in np.unique(d["syn_label"]):
            m = d["syn_label"] == lab
            syn.append({"model": f"CVNet-RF {kind}", "label": lab, "n": int(m.sum()),
                        "right": float(np.mean([_right(t, lab) for t in top[m]])) if lab not in NO_COUNTERPART else np.nan,
                        "conf_median": float(np.median(conf[m])),
                        "top": ", ".join(f"{k} {v}" for k, v in pd.Series(top[m]).value_counts().head(3).items())})
    out["synthetic"] = pd.DataFrame(syn)
    # --- real, signal level (same vote and Unknown rules as ours)
    rows = []
    for kind in ("complex", "real"):
        P = p[f"{kind}_real"]
        for _, s in S.iterrows():
            m = d["sid"] == s.sid
            r = sl.aggregate(P[m], classes, d["valid"][m], unknown_conf=unknown_conf)
            if r.decision == sl.NOISE:
                outcome = "right" if s.label == "Noise" else "wrong"
            elif r.decision == sl.UNKNOWN:
                outcome = "Unknown"
            elif s.label in NO_COUNTERPART or s.held_out:
                outcome = "wrong"
            else:
                outcome = "right" if _right(r.decision, s.label) else "wrong"
            rows.append({"model": f"CVNet-RF {kind}", "sid": s.sid, "label": s.label, "session": s.session,
                         "in_spec": s.in_spec, "held_out": s.held_out, "decision": r.decision, "top": r.model_top,
                         "conf": r.confidence, "agreement": r.agreement, "outcome": outcome,
                         "votes": json.dumps({k: round(v, 2) for k, v in list(r.votes.items())[:3]})})
    R = pd.DataFrame(rows)
    # XGBoost (frozen) on the same signals, burst windows, all valid windows
    X = pd.read_csv(ML_DIR / "signal_eval_v2_burst" / "results_per_signal.csv", dtype={"N": str})
    X = X[(X.N == "all") & (X.model == "XGBoost")].merge(S[["sid", "in_spec", "held_out"]], on="sid")
    X["outcome"] = np.where(X.unknown > 0.5, "Unknown", np.where(X.right > 0.5, "right", "wrong"))
    X = X.assign(model="XGBoost (Tayf)", decision=X.top)
    R = pd.concat([R, X[["model", "sid", "label", "session", "in_spec", "held_out", "decision", "top", "conf", "agreement", "outcome"]]])
    out["real"] = R
    R.to_csv(OUT / "results_per_signal.csv", index=False)
    out["synthetic"].to_csv(OUT / "synthetic_sanity.csv", index=False)
    lat = {k: float(p[k]) for k in p.files if k.endswith("latency_ms_one_window") or k.endswith("_params")}
    out["latency"] = lat
    return out


FACTORS = (1.25, 1.5, 1.75, 2.0)


def export_resampled(factors=FACTORS) -> None:
    """The same real windows upsampled by each factor (CVNet-RF expects ~8 samples/symbol, RadioML
    2018; our windows are ~4-5.4): resample_poly, then the first 4096 samples (a complete slice,
    no padding). windows_resampled.npz: win_r125 ... + the same sid/valid order."""
    from fractions import Fraction

    from scipy.signal import resample_poly
    d = np.load(OUT / "windows.npz")
    out = {"sid": d["sid"], "valid": d["valid"]}
    for f in factors:
        fr = Fraction(f).limit_denominator(8)
        up = resample_poly(d["win_real"], fr.numerator, fr.denominator, axis=1)
        out[f"win_r{int(round(f * 100))}"] = up[:, :4096].astype(np.complex64)
    np.savez(OUT / "windows_resampled.npz", **out)


def score_resampled(factors=FACTORS) -> pd.DataFrame:
    """Signal-level outcome per factor (same vote/Unknown rules); 'best' = the most right per class,
    chosen with hindsight (an upper bound for CVNet-RF, not a fair operating point)."""
    d = np.load(OUT / "windows_resampled.npz"); p = np.load(OUT / "probs_resampled.npz")
    S = pd.read_csv(OUT / "signals.csv")
    classes = p["classes"]
    rows = []
    for kind in ("complex", "real"):
        for f in factors:
            P = p[f"{kind}_r{int(round(f * 100))}"]
            for _, s in S[S.in_spec & ~S.held_out].iterrows():
                m = d["sid"] == s.sid
                r = sl.aggregate(P[m], classes, d["valid"][m])
                if r.decision == sl.NOISE:
                    o = "right" if s.label == "Noise" else "wrong"
                elif r.decision == sl.UNKNOWN:
                    o = "Unknown"
                else:
                    o = "right" if _right(r.decision, s.label) else "wrong"
                rows.append({"model": f"CVNet-RF {kind}", "factor": f, "sid": s.sid, "label": s.label, "outcome": o,
                             "top": r.model_top, "conf": r.confidence})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "results_resampled.csv", index=False)
    return R
