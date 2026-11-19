"""Evaluation of signal-level classification on the labelled real recordings (Phase 4).

    python -c "import tayf.ml.signal_eval as e; e.run()"

Steps:
  1. frozen models: the configurations chosen on synthetic val (notebook 07) fitted once on the
     synthetic train split and saved in data/ml/models/ (no real data, no tuning; later runs load them);
  2. signals: every labelled span of a verified label, grouped per (file, label, band) - the BLE
     per-packet labels of one recording form ONE signal, as an Inspector capture would;
     the span is cut LABEL-BLIND (tayf.ml.signal_level), features of every window cached;
  3. single window (one random valid window, conf >= 0.6) vs multi-window (N random valid
     windows, N = 3, 5, 10, all) for both models; outcomes right / Unknown / wrong are averaged
     over random draws per signal, then every signal counts once;
  4. latency of the whole signal-level step.
Everything is reported per session as well: classes from one session are not generalization evidence.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import DATA_DIR, ML_DIR
from ..store.layout import Layout
from . import signal_level as sl
from .features import FEATURE_NAMES
from .labels import MOD_CLASSES
from .real import CHANNEL_RATIO, HELD_OUT, _open, flat_channel, labelled, read_span
from .spec import CHANNEL_OVERSAMPLE
from .train import CLASSIFIER_FEATURES

OUT = ML_DIR / "signal_eval_v1"          # NOTCH=False runs go to signal_eval_v1_nonotch
MODELS_DIR = ML_DIR / "models"
FROZEN = {"Random Forest": ("rf_synthetic_v1", {"max_features": "sqrt", "min_samples_leaf": 1}),
          "XGBoost": ("xgb_synthetic_v1", {"max_depth": 4, "learning_rate": 0.05})}
NS = (1, 3, 5, 10, "all")
DRAWS = 200
NOTCH = True          # notch known / suspected HackRF lines in the channel before windowing (False = as cut before)
SELECTION = "grid"    # "grid" (even windows; the v1 reports) or "burst" (sl.burst_windows; reports in signal_eval_v2_burst)


def _profile() -> dict:
    p = DATA_DIR / "receiver" / "profile.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _out() -> Path:
    if SELECTION == "burst":
        return OUT.with_name("signal_eval_v2_burst")
    return OUT if NOTCH else OUT.with_name(OUT.name + "_nonotch")


def frozen_models(syn_dir: Path = ML_DIR / "synthetic_v1") -> dict:
    """{name: model}; fitted once on synthetic train with the fixed configuration, then loaded."""
    import joblib
    from . import benchmark as bm
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, (stem, params) in FROZEN.items():
        p = MODELS_DIR / f"{stem}.joblib"
        if not p.exists():
            syn = pd.read_csv(syn_dir / "features.csv")
            Xtr, ytr, _ = bm.split(syn, "train")
            m = bm.CANDIDATES[name][0](params).fit(Xtr, ytr)
            joblib.dump(m, p)
            (MODELS_DIR / f"{stem}.json").write_text(json.dumps({
                "model": name, "params": params, "features": CLASSIFIER_FEATURES, "classes": list(m.classes_),
                "trained_on": str(syn_dir), "split": "train", "n_train": int(len(ytr)),
                "created": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
        m = joblib.load(p)
        if hasattr(m.est, "n_jobs"):
            m.est.set_params(n_jobs=1)          # one signal = a few dozen rows: threads cost more than they save
        out[name] = m
    return out


def signals(paths=None) -> list[dict]:
    """Verified labelled spans grouped into signals (file, label, band)."""
    paths = paths if paths is not None else Layout(DATA_DIR).all_meta_files()
    groups: dict[tuple, dict] = {}
    for meta_path, ann in labelled(paths):
        if not ann.get("tayf:label_verified", True):
            continue
        key = (str(meta_path), ann["core:label"], ann["core:freq_lower_edge"], ann["core:freq_upper_edge"])
        g = groups.setdefault(key, {"meta": str(meta_path), "label": ann["core:label"], "session": ann["tayf:session"],
                                    "lo": ann["core:freq_lower_edge"], "hi": ann["core:freq_upper_edge"],
                                    "starts": [], "ends": [], "f": [], "obw": [], "quality": [], "snr": [],
                                    "condition": ann.get("tayf:condition"), "source": ann.get("tayf:source_device")})
        ev = ann.get("tayf:evidence", {})
        g["starts"].append(int(ann["core:sample_start"]))
        g["ends"].append(int(ann["core:sample_start"]) + int(ann["core:sample_count"]))
        g["f"].append(ev.get("f_center_hz") or (g["lo"] + g["hi"]) / 2)
        g["obw"].append(ev.get("obw_hz") or (g["hi"] - g["lo"]))
        g["quality"].append(ann.get("tayf:quality", "check"))
        g["snr"].append(ev.get("snr_db"))
    out = []
    for g in groups.values():
        rec = _open(g["meta"])
        g.update(file=rec.name, n_labels=len(g["starts"]), f0=float(np.median(g["f"])), width=float(np.median(g["obw"])),
                 quality="good" if all(q == "good" for q in g["quality"]) else
                 ("mixed" if any(q == "good" for q in g["quality"]) else "check"),
                 inspector_snr_db=float(np.median(sn)) if (sn := [s for s in g["snr"] if s is not None]) else np.nan)
        out.append(g)
    return out


def cut_signal(g: dict) -> dict:
    """Read the signal's span (the labelled time range, at most 2 s), make its flat channel at
    CHANNEL_RATIO x OBW and cut the windows; features of every window."""
    rec = _open(g["meta"])
    fs0 = rec.settings.sample_rate_hz
    a, b = min(g["starts"]), max(g["ends"])
    t0 = time.perf_counter()
    x, fs, fc = read_span(g["meta"], a / fs0, b / fs0)
    raw = rec.datatype in ("ci8", "cu8", "ci16_le")
    y, fsc = flat_channel(x, fs, g["f0"] - fc, CHANNEL_RATIO * g["width"])
    lines = sl.receiver_lines(g["f0"] - fsc / 2, g["f0"] + fsc / 2, _profile()) if NOTCH else []
    y = sl.notch_lines(y, fsc, [l - g["f0"] for l in lines])
    t_chan = time.perf_counter() - t0
    t_sel = time.perf_counter()
    w, starts, info = sl.select_windows(y, fsc, SELECTION)
    t1 = time.perf_counter()
    F = sl.window_features(w, fsc)
    t_feat = (time.perf_counter() - t1) / max(len(w), 1)
    return {"F": F, "fs_ch": fsc, "span_s": len(x) / fs, "ratio": fsc / g["width"],
            "lo_in_channel": bool(raw and abs(g["f0"] - fc) < fsc / 2 + 0.002 * fs),
            "clip_pct": float(np.mean(np.maximum(np.abs(x.real), np.abs(x.imag)) >= 127 / 128 - 1e-6) * 100) if raw else None,
            "mode": info["mode"], "bursts": info.get("bursts"), "dominant_bursts": info.get("dominant_bursts"),
            "active_frac": info.get("active_frac"), "select_ms": (t1 - t_sel) * 1e3,
            "lines_notched_mhz": " ".join(f"{l / 1e6:.3f}" for l in lines), "channel_ms": t_chan * 1e3, "feat_ms_per_window": t_feat * 1e3, "n_windows": len(w)}


def build(force: bool = False, progress=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(signals table, windows table with features), cached in OUT."""
    out = _out(); out.mkdir(parents=True, exist_ok=True)
    sp, wp = out / "signals.csv", out / "windows.csv"
    if sp.exists() and wp.exists() and not force:
        return pd.read_csv(sp), pd.read_csv(wp)
    srows, wrows = [], []
    for i, g in enumerate(signals()):
        c = cut_signal(g)
        sid = f"S{i:03d}"
        srows.append({"sid": sid, "label": g["label"], "session": g["session"], "file": g["file"],
                      "f0_hz": g["f0"], "width_hz": g["width"], "n_labels": g["n_labels"], "quality": g["quality"],
                      "condition": g["condition"], "inspector_snr_db": g["inspector_snr_db"],
                      "span_s": round(c["span_s"], 4), "fs_ch": c["fs_ch"], "ratio": round(c["ratio"], 2),
                      "in_spec": bool(c["ratio"] >= CHANNEL_OVERSAMPLE[0]), "lo_in_channel": c["lo_in_channel"],
                      "clip_pct": c["clip_pct"], "lines_notched_mhz": c["lines_notched_mhz"], "mode": c["mode"],
                      "bursts": c["bursts"], "dominant_bursts": c["dominant_bursts"], "active_frac": c["active_frac"],
                      "select_ms": c["select_ms"], "held_out": g["label"] in HELD_OUT,
                      "n_windows": c["n_windows"], "channel_ms": c["channel_ms"], "feat_ms_per_window": c["feat_ms_per_window"]})
        for k, f in enumerate(c["F"]):
            wrows.append({"sid": sid, "k": k, **dict(zip(FEATURE_NAMES, map(float, f)))})
        if progress:
            progress(f"  {sid} {g['label']:5s} {g['file'][:44]:44s} {c['n_windows']:3d} windows, "
                     f"ratio {c['ratio']:.1f}, {c['span_s']:.2f} s")
    S, Wd = pd.DataFrame(srows), pd.DataFrame(wrows)
    Wd["valid"] = sl.valid_windows(Wd[FEATURE_NAMES].to_numpy(np.float32))
    S = S.merge(Wd.groupby("sid")["valid"].sum().rename("n_valid").reset_index(), on="sid", how="left")
    S["n_valid"] = S["n_valid"].fillna(0).astype(int)
    S.to_csv(sp, index=False); Wd.to_csv(wp, index=False)
    return S, Wd


def _outcome(decision: str, label: str) -> str:
    if decision == sl.UNKNOWN:
        return "Unknown"
    return "right" if decision == label else "wrong"


def evaluate(S: pd.DataFrame, Wd: pd.DataFrame, models: dict, seed: int = 0) -> pd.DataFrame:
    """One row per (model, N, signal): expected share of right / Unknown / wrong over random
    draws of N valid windows (N = 'all': every valid window, one draw)."""
    rng = np.random.default_rng(seed)
    rows = []
    for name, m in models.items():
        P_all = m.predict_proba(Wd[CLASSIFIER_FEATURES].to_numpy(np.float32))
        for _, s in S.iterrows():
            sel = (Wd["sid"] == s.sid).to_numpy()
            P, valid = P_all[sel], Wd.loc[sel, "valid"].to_numpy(bool)
            vi = np.flatnonzero(valid)
            for N in NS:
                if N == "all" or len(vi) == 0 or len(vi) <= (N if N != "all" else 0):
                    draws = [vi]
                else:
                    draws = [rng.choice(vi, N, replace=False) for _ in range(DRAWS)]
                outs, tops, confs, agrees = [], [], [], []
                for d in draws:
                    v = np.zeros(len(valid), bool); v[d] = True
                    if len(vi) == 0:
                        v = valid                                  # no valid window: the "no signal" rule
                    r = sl.aggregate(P, m.classes_, v, min_valid=1 if N == 1 else sl.MIN_VALID)
                    outs.append(_outcome(r.decision, s.label)); tops.append(r.decision if r.decision != sl.UNKNOWN else r.model_top)
                    confs.append(r.confidence if r.confidence is not None else np.nan)
                    agrees.append(r.agreement if r.agreement is not None else np.nan)
                o = pd.Series(outs)
                rows.append({"model": name, "N": str(N), "sid": s.sid, "label": s.label, "session": s.session,
                             "right": float((o == "right").mean()), "unknown": float((o == "Unknown").mean()),
                             "wrong": float((o == "wrong").mean()), "n_draws": len(draws),
                             "top": pd.Series(tops).mode().iloc[0] if any(t is not None for t in tops) else None,
                             "conf": float(np.nanmean(confs)) if not np.all(np.isnan(confs)) else np.nan,
                             "agreement": float(np.nanmean(agrees)) if not np.all(np.isnan(agrees)) else np.nan})
    return pd.DataFrame(rows)


def latency(S: pd.DataFrame, models: dict, ns=(1, 5, 10, 20, 64), repeats: int = 5) -> pd.DataFrame:
    """Time of the whole signal-level step (cut + features + model + vote) on one real channel
    per class, for N windows; channelization (one FFT of the capture) reported separately."""
    rows = []
    for label in ("WBFM", "OOK", "GFSK"):
        g = next((x for x in signals() if x["label"] == label), None)
        if g is None:
            continue
        rec = _open(g["meta"]); fs0 = rec.settings.sample_rate_hz
        x, fs, fc = read_span(g["meta"], min(g["starts"]) / fs0, max(g["ends"]) / fs0)
        t0 = time.perf_counter()
        y, fsc = flat_channel(x, fs, g["f0"] - fc, CHANNEL_RATIO * g["width"])
        lines = sl.receiver_lines(g["f0"] - fsc / 2, g["f0"] + fsc / 2, _profile()) if NOTCH else []
        y = sl.notch_lines(y, fsc, [l - g["f0"] for l in lines])
        chan_ms = (time.perf_counter() - t0) * 1e3
        for name, m in models.items():
            for n in ns:
                if len(y) // sl.SNIPPET_LEN < n:
                    continue
                ts = [sl.classify_channel(m, y, fsc, max_windows=n, selection=SELECTION)[1] for _ in range(repeats)]
                t = pd.DataFrame(ts).median()
                rows.append({"label": label, "model": name, "N": n, "capture_s": round(len(x) / fs, 3),
                             "channel_ms": round(chan_ms, 1), **{k: round(v, 1) for k, v in t.items()}})
    return pd.DataFrame(rows)


def summarize(R: pd.DataFrame, S: pd.DataFrame) -> pd.DataFrame:
    """Signal-weighted totals per (model, N) for the headline set (in spec, known class, no LO) and
    the held-out / out-of-spec sets."""
    S = S.set_index("sid")
    R = R.join(S[["in_spec", "held_out", "lo_in_channel"]], on="sid")
    sets = {"in-spec known": R[R.in_spec & ~R.held_out & ~R.lo_in_channel],
            "out-of-spec (Wi-Fi OFDM)": R[~R.in_spec & ~R.held_out],
            "held-out (DSSS)": R[R.held_out]}
    rows = []
    for nm, d in sets.items():
        for (model, N), x in d.groupby(["model", "N"], sort=False):
            rows.append({"set": nm, "model": model, "N": N, "signals": len(x), "sessions": x.session.nunique(),
                         "classes": x.label.nunique(), "coverage": 1 - x.unknown.mean(),
                         "right": x.right.mean(), "unknown": x.unknown.mean(), "wrong (answered)": x.wrong.mean(),
                         "acc when answered": x.right.sum() / max(x.right.sum() + x.wrong.sum(), 1e-9),
                         "class-balanced right": x.groupby("label").right.mean().mean()})
    return pd.DataFrame(rows)


def run(force: bool = False) -> dict:
    import tayf  # noqa: F401
    models = frozen_models()
    S, Wd = build(force)
    R = evaluate(S, Wd, models)
    T = summarize(R, S)
    L = latency(S, models)
    R.to_csv(_out() / "results_per_signal.csv", index=False)
    T.to_csv(_out() / "summary.csv", index=False)
    L.to_csv(_out() / "latency.csv", index=False)
    return {"signals": S, "windows": Wd, "results": R, "summary": T, "latency": L, "classes": list(MOD_CLASSES)}
