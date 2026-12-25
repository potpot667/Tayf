"""Evaluation harness for the Inspector's modulation estimate (refined roadmap, step 1).

Every later change to the decision (one activity map, OOD distance, family level, DSP checks)
is accepted only if it beats the numbers this harness writes for the current baseline. Three sets:

  A. REAL    every verified labelled signal (signal_eval.signals: file x label x band) through the
             session manager's inspect path, exactly as the dashboard runs it (recording opened,
             seek to the label's start, inspect at the label's band, classify_capture). Uses a
             temporary database; reads the recordings in place; saves nothing.
  B. SYNTH   synthetic val groups as pseudo-signals: a group is 20 windows of one class sharing
             receiver conditions (a stand-in session), decided with signal_level.decide() and the
             frozen model. Windows of a group differ in parameters (symbol rate, deviation, SNR),
             so this is harder than one real signal: use it to COMPARE versions, not as an accuracy.
  C. UNSEEN  the same groups decided by a diagnostic model refit without GMSK, 16QAM, NBFM (each
             has a close sibling: GFSK, QPSK, WBFM); a held-out group must NOT get a class name.

Outcomes per signal: correct (the right class), wrong (a different class or a family the class is not
in), family (a modulation family that contains the true class, e.g. "FSK family" for GMSK; or the rule's
"Noise-like wideband" for OFDM/DSSS), abstain (Unknown, refused, no signal).
Step 3 (distance check + family level, tayf.ml.ood / signal_level.guard) runs with guard=True: each
model gets its own guard fitted on its own training classes (the open-set model's guard never saw
the held-out classes).
Main metrics: wrong-name rate on known signals (must stay 0 on real data), coverage, wrong-name
rate on unseen classes, latency. Results: data/ml/inspector_eval/<name>/ (real.csv, synthetic.csv,
summary.json, report.md); compare two runs with compare(a, b).

Decision logic added later must live in signal_level.decide() / classify.classify_capture so both
the Inspector and this harness use it.
"""
from __future__ import annotations

import csv
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import DATA_DIR, ML_DIR
from . import ood as ood_mod
from . import signal_level as sl
from .features import FEATURE_NAMES
from .labels import MOD_FAMILIES

OUT_DIR = ML_DIR / "inspector_eval"
SYN_DIR = ML_DIR / "synthetic_v1"
HELD_OUT = ["GMSK", "16QAM", "NBFM"]                       # as benchmark.HELD_OUT_CLASSES
SIBLING = {"GMSK": "GFSK", "16QAM": "QPSK", "NBFM": "WBFM"}
OPEN_MODEL = "xgb_synthetic_v1_open3"                       # diagnostic only, never used by the Inspector
UNSUPPORTED_REAL = {"OFDM", "DSSS"}                         # out of spec on a 20 MS/s HackRF: no exact class expected
FAMILY_ANSWERS = {"Noise-like wideband"}                    # answers that name a family, not a class
MAX_SECONDS = (4.0, 2.0)                                    # inspected span: narrow-rate / >= 10 MS/s recordings


# ------------------------------------------------------------------ outcomes
def outcome(label: str, status: str | None, decision: str | None) -> str:
    """correct / wrong / family / abstain for one signal (label = ground truth)."""
    if label == "Noise":
        return "correct" if status in ("no_signal", None) or decision == "Noise" else \
            ("abstain" if status in ("unknown", "refused", "unavailable", "error", "off") else "wrong")
    if status == "verified":                         # an independent check proved it (step 4)
        names = {n.strip().split(" ")[0] for n in (decision or "").split("+")}
        return "correct" if label in names else "wrong"
    if status == "identified":
        return "correct" if decision == label else "wrong"
    if status == "family":
        fam = (decision or "").removesuffix(" family")
        return "family" if label in MOD_FAMILIES.get(fam, ()) else "wrong"
    if status == "rule" or decision in FAMILY_ANSWERS:
        return "family" if label in UNSUPPORTED_REAL else "wrong"
    return "abstain"


def _rates(df: pd.DataFrame) -> dict:
    n = len(df)
    c = df["outcome"].value_counts()
    return {"n": n, **{k: int(c.get(k, 0)) for k in ("correct", "wrong", "family", "abstain")},
            "coverage": float(c.get("correct", 0) / n) if n else None,
            "family_rate": float(c.get("family", 0) / n) if n else None,
            "verified": int((df["status"] == "verified").sum()) if "status" in df else 0,
            "wrong_rate": float(c.get("wrong", 0) / n) if n else None}


# ------------------------------------------------------------------ A. real recordings
def run_real(progress=print) -> pd.DataFrame:
    from ..session.manager import SessionManager
    from ..store.db import Store
    from .signal_eval import signals
    tmp = Path(tempfile.mkdtemp(prefix="tayf_eval_"))
    (tmp / "receiver").mkdir()
    prof = DATA_DIR / "receiver" / "profile.json"
    if prof.exists():
        shutil.copy(prof, tmp / "receiver" / "profile.json")
    store = Store(tmp / "tayf.db")
    m = SessionManager(store, tmp)
    rows = []
    try:
        sigs = signals()
        for folder in sorted({str(Path(g["meta"]).parent) for g in sigs}):
            store.scan_folder(folder)
        ids = {r["meta_path"]: r["id"] for r in store.recordings()}
        for i, g in enumerate(sigs):
            a = m.open_recording(ids[str(Path(g["meta"]).resolve())])
            fs = a.source.settings.sample_rate_hz
            t0 = min(g["starts"]) / fs
            span = (max(g["ends"]) - min(g["starts"])) / fs
            secs = max(0.05, min(span, MAX_SECONDS[fs >= 10e6], a.source.duration_s - t0))
            a.source.seek(t0)
            f, bw = (g["lo"] + g["hi"]) / 2, g["hi"] - g["lo"]
            t = time.perf_counter()
            try:
                r = m.inspect(f_hz=f, bw_hz=bw, seconds=secs)
                mod, err = r.get("modulation") or {}, ""
            except Exception as e:                   # the inspection itself failed (not the classifier)
                r, mod, err = {}, {}, f"inspection failed: {e}"
            wall = time.perf_counter() - t
            row = {"label": g["label"], "session": g["session"], "file": g["file"], "fs_MSps": fs / 1e6,
                   "f_MHz": round(f / 1e6, 4), "bw_kHz": round(bw / 1e3, 1), "seconds": round(secs, 3),
                   "found": r.get("signal_found"), "status": mod.get("status", "error" if err else None),
                   "decision": mod.get("decision"), "score": mod.get("confidence"), "agreement": mod.get("agreement"),
                   "n_valid": mod.get("n_valid"), "n_windows": mod.get("n_windows"), "window_mode": mod.get("window_mode"),
                   "runner_up": mod.get("runner_up"), "families": "; ".join(mod.get("families") or []),
                   "model_top": mod.get("model_top"), "mod_family": mod.get("mod_family"),
                   "family_conf": mod.get("family_conf"),
                   "ood_distance": (mod.get("ood") or {}).get("distance"), "ood_threshold": (mod.get("ood") or {}).get("threshold"),
                   "ood_ok": (mod.get("ood") or {}).get("ok"),
                   "checks": "; ".join(f"{c['check']}: {c['result']}" for c in mod.get("checks") or []),
                   "checks_s": (mod.get("ms") or {}).get("checks_ms", 0) / 1e3,
                   "basis": mod.get("basis") or err, "classify_s": (mod.get("ms") or {}).get("all_ms", 0) / 1e3,
                   "inspect_s": wall}
            o = r.get("outcome") or {}                   # schema 2: the separate answers, beside the old ones
            d, ver = ((o.get("evidence") or {}).get("distance") or {}), ((o.get("evidence") or {}).get("verification") or [])
            row.update({"o_processing": (o.get("processing") or {}).get("state", "failed"), "o_acquisition": (o.get("acquisition") or {}).get("state"),
                        "o_presence": (o.get("presence") or {}).get("state", "undetermined"),
                        "o_class_state": (o.get("classification") or {}).get("state"), "o_label": (o.get("classification") or {}).get("label"),
                        "o_model_label": (o.get("classification") or {}).get("model_label"),
                        "o_reasons": "; ".join(c["code"] for c in (o.get("uncertainty") or {}).get("reasons", [])),
                        "o_cautions": "; ".join(c["code"] for c in (o.get("uncertainty") or {}).get("cautions", [])),
                        "abs_distance": (d.get("absolute") or {}).get("value"), "rel_distance": (d.get("relative") or {}).get("value"),
                        "nearest_other": (d.get("relative") or {}).get("nearest_other"),
                        "association": "; ".join(f"{c['check']}: {c['association']['state']}, offset {c['association']['f_offset_hz'] / 1e3:+.1f} kHz, "
                                                 f"covers {c['association']['signal_time_covered_pct']} %, inside {c['association']['evidence_in_signal_pct']} %"
                                                 for c in ver if c.get("association")),
                        "clip_pct": ((r.get("acquisition") or {}).get("clipping") or {}).get("pct")})
            row["outcome"] = outcome(row["label"], row["status"], row["decision"])
            rows.append(row)
            progress(f"[{i + 1}/{len(sigs)}] {row['label']:6s} {row['session']:28s} -> {row['status']} "
                     f"{row['decision']} ({row['outcome']}, {row['classify_s']:.2f} s)")
            m.close()
    finally:
        m.close()
        store.close()
        shutil.rmtree(tmp, ignore_errors=True)
    return pd.DataFrame(rows)


def summarize_real(df: pd.DataFrame, known_classes) -> dict:
    known = df[df["label"].isin(known_classes) & ~df["label"].isin(UNSUPPORTED_REAL | {"Noise"})]
    unsup = df[df["label"].isin(UNSUPPORTED_REAL)]
    noise = df[df["label"] == "Noise"]
    lat = {}
    for fs, d in df.groupby("fs_MSps"):
        c = d.loc[d["classify_s"] > 0, "classify_s"]
        lat[f"{fs:g} MS/s"] = {"n": int(len(d)), "classify_median_s": float(c.median()) if len(c) else None,
                               "classify_p95_s": float(c.quantile(0.95)) if len(c) else None,
                               "inspect_median_s": float(d["inspect_s"].median())}
    return {"signals": int(len(df)), "sessions": int(df["session"].nunique()),
            "known": {**_rates(known), "sessions": int(known["session"].nunique()),
                      "per_class": {c: _rates(d) for c, d in known.groupby("label")},
                      "class_balanced_coverage": float(np.mean([_rates(d)["coverage"] for _, d in known.groupby("label")]))
                      if len(known) else None},
            "unsupported": {**_rates(unsup), "named_a_class": int((unsup["status"] == "identified").sum())},
            "noise": {**_rates(noise)},
            "latency": lat}


# ------------------------------------------------------------------ B/C. synthetic pseudo-signals
def _features(df: pd.DataFrame) -> np.ndarray:
    """Feature rows in FEATURE_NAMES order (features.csv keeps the metadata 'airtime' too: the
    feature column is 'airtime.1')."""
    cols = [("airtime.1" if c == "airtime" and "airtime.1" in df.columns else c) for c in FEATURE_NAMES]
    return df[cols].to_numpy(np.float32)


def open_model(syn_dir: Path = SYN_DIR):
    """XGBoost with the frozen configuration, fitted once on synthetic train WITHOUT the held-out
    classes (diagnostic for open-set behaviour; the Inspector never loads it)."""
    import joblib
    from . import benchmark as bm
    from .signal_eval import FROZEN, MODELS_DIR
    p = MODELS_DIR / f"{OPEN_MODEL}.joblib"
    if not p.exists():
        syn = pd.read_csv(syn_dir / "features.csv")
        known = sorted(c for c in set(syn["label"].astype(str)) if c not in HELD_OUT)
        X, y, _ = bm.split(syn, "train", classes=known)
        params = FROZEN["XGBoost"][1]
        m = bm.CANDIDATES["XGBoost"][0](params).fit(X, y)
        joblib.dump(m, p)
        (MODELS_DIR / f"{OPEN_MODEL}.json").write_text(json.dumps({
            "model": "XGBoost", "params": params, "classes": list(m.classes_), "held_out": HELD_OUT,
            "trained_on": str(syn_dir), "split": "train", "n_train": int(len(y)), "purpose": "open-set diagnostic",
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    m = joblib.load(p)
    if hasattr(m, "est") and hasattr(m.est, "n_jobs"):
        m.est.set_params(n_jobs=1)
    return m


def guards(model, open_m) -> tuple:
    """(guard of the frozen model, guard of the open-set model): fitted on each model's own training
    classes from the synthetic train split, built once and saved next to the model."""
    from .classify import MODEL_NAME
    out = []
    for name, m in ((MODEL_NAME, model), (OPEN_MODEL, open_m)):
        g = ood_mod.load(name)
        if g is None or set(g.classes) != set(map(str, m.classes_)):
            g = ood_mod.build(name, list(map(str, m.classes_)))
        out.append(g)
    return tuple(out)


def run_synthetic(model, open_m, syn_dir: Path = SYN_DIR, min_snr: float | None = None,
                  ood=(None, None), guarded: bool | None = None) -> pd.DataFrame:
    """One row per val group (pseudo-signal) and model ("frozen" on all classes, "open" for set C).
    min_snr: keep only windows with generated SNR >= min_snr (groups with < MIN_VALID left are skipped).
    guarded: step 3 on/off (default: on when guards are given)."""
    guarded = any(g is not None for g in ood) if guarded is None else guarded
    syn = pd.read_csv(syn_dir / "features.csv")
    val = syn[syn["split"] == "val"]
    rows = []
    for g, d in val.groupby("group"):
        if min_snr is not None:
            d = d[d["snr_db"].fillna(99) >= min_snr]
        if len(d) < sl.MIN_VALID:
            continue
        F = _features(d)
        label = str(d["label"].iloc[0])
        for (name, m), gd in zip((("frozen", model), ("open", open_m)), ood):
            r = sl.decide(m, F, ood=gd, guarded=guarded)
            status = sl.status_of(r)
            rows.append({"model": name, "group": str(g), "label": label, "held_out": label in HELD_OUT,
                         "n": int(len(d)), "snr_median_db": float(d["snr_db"].median()), "status": status,
                         "decision": r.decision, "model_top": r.model_top, "score": r.confidence,
                         "agreement": r.agreement, "n_valid": r.n_valid, "basis": r.basis,
                         "mod_family": r.family, "family_conf": r.family_conf,
                         "ood_distance": (r.ood or {}).get("distance"), "ood_threshold": (r.ood or {}).get("threshold"),
                         "outcome": outcome(label, status, r.decision)})
    return pd.DataFrame(rows)


def summarize_synthetic(df: pd.DataFrame) -> dict:
    fz, op = df[df["model"] == "frozen"], df[df["model"] == "open"]
    held = op[op["held_out"]]
    named = held[held["status"] == "identified"]
    return {"groups": int(fz["group"].nunique()),
            "frozen_all_classes": {**_rates(fz), "per_class": {c: _rates(d) for c, d in fz.groupby("label")}},
            "open_known": _rates(op[~op["held_out"]]),
            "open_unseen": {"n": int(len(held)), "named_a_class": int(len(named)),
                            "family_right": int((held["outcome"] == "family").sum()),
                            "family_wrong": int(((held["status"] == "family") & (held["outcome"] == "wrong")).sum()),
                            "wrong_name_rate": float(len(named) / len(held)) if len(held) else None,
                            "family_right_rate": float((held["outcome"] == "family").mean()) if len(held) else None,
                            "family_wrong_rate": float(((held["status"] == "family") & (held["outcome"] == "wrong")).mean())
                            if len(held) else None,
                            "named_as_sibling": int(sum(SIBLING[l] == dcs for l, dcs in zip(named["label"], named["decision"]))),
                            "per_class": {c: {"n": int(len(d)), "named": int((d["status"] == "identified").sum()),
                                              "called": d.loc[d["status"] == "identified", "decision"].value_counts().to_dict()}
                                          for c, d in held.groupby("label")}}}


# ------------------------------------------------------------------ run + report
def run(name: str = "baseline", real: bool = True, guard: bool = True, progress=print) -> dict:
    from .classify import MODEL_NAME, load_model
    out = OUT_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    model = load_model()
    if model is None:
        raise FileNotFoundError(f"model {MODEL_NAME} missing: run signal_eval.frozen_models() first")
    t = time.perf_counter()
    summary = {"name": name, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "model": MODEL_NAME,
               "thresholds": {"unknown_score": sl.UNKNOWN_CONF, "min_agreement": sl.MIN_AGREEMENT,
                              "min_valid": sl.MIN_VALID, "valid_snr_db": sl.VALID_SNR_DB}}
    progress("synthetic pseudo-signals (frozen + open-set model)...")
    om = open_model()
    g = guards(model, om) if guard else (None, None)
    summary["guard"] = bool(guard)
    from . import classify as _cl
    summary["checks"] = bool(_cl.USE_CHECKS)
    syn_all = run_synthetic(model, om, ood=g)
    syn_hi = run_synthetic(model, om, min_snr=10.0, ood=g)
    syn_all.assign(subset="all").pipe(lambda d: pd.concat([d, syn_hi.assign(subset="snr>=10")])) \
        .to_csv(out / "synthetic.csv", index=False)
    summary["synthetic"] = {"all": summarize_synthetic(syn_all), "snr>=10": summarize_synthetic(syn_hi)}
    if real:
        progress("real recordings through the Inspector...")
        rdf = run_real(progress)
        rdf.to_csv(out / "real.csv", index=False, quoting=csv.QUOTE_MINIMAL)
        summary["real"] = summarize_real(rdf, list(model.classes_))
    summary["run_s"] = round(time.perf_counter() - t, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    (out / "report.md").write_text(report(summary), encoding="utf-8")
    progress(f"-> {out}")
    return summary


def _pct(v) -> str:
    return "–" if v is None else f"{100 * v:.1f} %"


def report(s: dict) -> str:
    L = [f"# Inspector modulation estimate: evaluation `{s['name']}`", "",
         f"{s['created']} · model `{s['model']}` · thresholds {s['thresholds']} · "
         f"distance check + family level: {'on' if s.get('guard') else 'off'} · "
         f"independent checks: {'on' if s.get('checks') else 'off'}", ""]
    if "real" in s:
        r = s["real"]
        k, u, n = r["known"], r["unsupported"], r["noise"]
        L += [f"## A. Real recordings ({r['signals']} signals, {r['sessions']} sessions)", "",
              "| Set | n | correct | wrong | family | abstain | coverage | wrong rate |", "|---|---|---|---|---|---|---|---|",
              f"| known classes ({k['sessions']} sessions) | {k['n']} | {k['correct']} | {k['wrong']} | {k['family']} | {k['abstain']} | {_pct(k['coverage'])} | {_pct(k['wrong_rate'])} |",
              f"| unsupported by the model (OFDM/DSSS at 20 MS/s) | {u['n']} | {u['correct']} | {u['wrong']} | {u['family']} | {u['abstain']} | {_pct(u['coverage'])} | {_pct(u['wrong_rate'])} |", "",
              f"Verified by an independent check: known {k.get('verified', 0)}/{k['n']}, unsupported {u.get('verified', 0)}/{u['n']}, "
              f"noise {n.get('verified', 0)}/{n['n']} (must be 0).",
              f"| noise | {n['n']} | {n['correct']} | {n['wrong']} | – | {n['abstain']} | {_pct(n['coverage'])} | {_pct(n['wrong_rate'])} |", "",
              f"Class-balanced coverage (known): {_pct(k['class_balanced_coverage'])}", "",
              "| Known class | n | correct | wrong | abstain |", "|---|---|---|---|---|"]
        L += [f"| {c} | {v['n']} | {v['correct']} | {v['wrong']} | {v['abstain']} |" for c, v in k["per_class"].items()]
        L += ["", "| Sample rate | signals | classify median | classify p95 | inspect median |", "|---|---|---|---|---|"]
        L += [f"| {fs} | {v['n']} | {v['classify_median_s'] or 0:.2f} s | {v['classify_p95_s'] or 0:.2f} s | {v['inspect_median_s']:.1f} s |"
              for fs, v in r["latency"].items()]
        L += [""]
    for sub, y in s["synthetic"].items():
        fz, ok, un = y["frozen_all_classes"], y["open_known"], y["open_unseen"]
        L += [f"## B/C. Synthetic pseudo-signals, windows {sub} ({y['groups']} val groups)", "",
              "| Set | n | correct | wrong | family | abstain | coverage | wrong rate |", "|---|---|---|---|---|---|---|---|",
              f"| B. frozen model, all 12 classes | {fz['n']} | {fz['correct']} | {fz['wrong']} | {fz['family']} | {fz['abstain']} | {_pct(fz['coverage'])} | {_pct(fz['wrong_rate'])} |",
              f"| C. open-set model, known classes | {ok['n']} | {ok['correct']} | {ok['wrong']} | {ok['family']} | {ok['abstain']} | {_pct(ok['coverage'])} | {_pct(ok['wrong_rate'])} |", "",
              f"**C. Unseen classes (GMSK, 16QAM, NBFM): {un['named_a_class']} of {un['n']} named a class "
              f"({_pct(un['wrong_name_rate'])}), {un['named_as_sibling']} as their sibling; "
              f"{un.get('family_right', 0)} answered with their family (right level), {un.get('family_wrong', 0)} with a wrong family.**", ""]
        L += [f"- {c}: {v['named']}/{v['n']} named ({', '.join(f'{k2} {v2}' for k2, v2 in v['called'].items()) or 'none'})"
              for c, v in un["per_class"].items()]
        L += ["", "| B. class | n | correct | wrong | abstain |", "|---|---|---|---|---|"]
        L += [f"| {c} | {v['n']} | {v['correct']} | {v['wrong']} | {v['abstain']} |" for c, v in fz["per_class"].items()]
        L += [""]
    L += ["Pseudo-signals mix windows with different parameters and SNRs: compare runs with them, do not "
          "read them as field accuracy. Real data: few sessions per class (see the session counts)."]
    return "\n".join(L) + "\n"


def compare(a: str, b: str) -> str:
    """Key metrics of two runs side by side (b - a)."""
    A, B = (json.loads((OUT_DIR / n / "summary.json").read_text()) for n in (a, b))

    def get(s, path):
        for k in path:
            s = (s or {}).get(k)
        return s
    keys = [("real known coverage", ("real", "known", "coverage")),
            ("real unsupported coverage (verified)", ("real", "unsupported", "coverage")),
            ("real known family answers", ("real", "known", "family_rate")), ("real known wrong rate", ("real", "known", "wrong_rate")),
            ("real unsupported wrong rate", ("real", "unsupported", "wrong_rate")), ("real noise wrong rate", ("real", "noise", "wrong_rate")),
            ("synth B coverage (all)", ("synthetic", "all", "frozen_all_classes", "coverage")),
            ("synth B wrong rate (all)", ("synthetic", "all", "frozen_all_classes", "wrong_rate")),
            ("synth C known coverage (snr>=10)", ("synthetic", "snr>=10", "open_known", "coverage")),
            ("synth C unseen named (all)", ("synthetic", "all", "open_unseen", "wrong_name_rate")),
            ("synth C unseen named (snr>=10)", ("synthetic", "snr>=10", "open_unseen", "wrong_name_rate")),
            ("synth C unseen right family (all)", ("synthetic", "all", "open_unseen", "family_right_rate")),
            ("synth C unseen wrong family (all)", ("synthetic", "all", "open_unseen", "family_wrong_rate"))]
    out = [f"{'metric':36s} {a:>12s} {b:>12s}"]
    for label, path in keys:
        va, vb = get(A, path), get(B, path)
        out.append(f"{label:36s} {_pct(va):>12s} {_pct(vb):>12s}")
    return "\n".join(out)
