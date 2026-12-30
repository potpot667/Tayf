"""Experiments of notebook 07 (XGBoost decision validation). Test code only: production never imports it.

Replays the 98 real signals of notebook 06 through the production decision code (signal_level, ood, classify) with the FROZEN
model, and takes every decision apart afterwards. Nothing is fitted, no threshold is changed, no production file is written.
Tables go to data/ml/decision_eval/ (git-ignored); force=True repeats them."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import DATA_DIR, ML_DIR
from . import classify, feature_eval as fe, ood
from . import signal_level as sl
from .features import FEATURE_NAMES
from .labels import MOD_FAMILIES, mod_family
from .train import CLASSIFIER_FEATURES

OUT = ML_DIR / "decision_eval"
MODEL = classify.MODEL_NAME
CHECKS = ("too few windows", "score below 0.6", "windows disagree", "distance check")       # in the order the code applies them


def model():
    return classify.load_model()


def guard(name: str = MODEL):
    return ood.load(name)


def cached(name: str, make, force: bool = False) -> pd.DataFrame:
    p = OUT / f"{name}.csv"
    if p.exists() and not force:
        return pd.read_csv(p, keep_default_na=False, na_values=["", "nan"])
    OUT.mkdir(parents=True, exist_ok=True)
    make().to_csv(p, index=False)
    return cached(name, make)


# ------------------------------------------------------------------ the 98 cases
def capture_of(y: np.ndarray, fs: float) -> tuple[int, np.ndarray]:
    """The part of a saved channel an inspection would classify: 1 s, or what 32 windows need (classify._estimate). The three
    10 s key-fob recordings start 50 ms before the first press, as Wait for burst would."""
    n = int(fs * max(classify.MAX_CAPTURE_S, classify.MAX_WINDOWS * sl.SNIPPET_LEN / fs))
    a = 0
    if len(y) > 5 * fs:
        runs = sl._runs(sl.activity(y, fs)[0])
        a = max(0, int(runs[0][0] - 0.05 * fs)) if runs else 0
    return a, y[a:a + n]


def _window_job(j):
    sid, fs = j
    a, y = capture_of(fe.channel(sid), fs)
    w, st, info = sl.select_windows(y, fs, "burst", classify.MAX_WINDOWS)
    return [[sid, k, int(a + s), info["mode"], info["active_frac"], *f] for k, (s, f) in enumerate(zip(st, sl.window_features(w, fs)))]


def windows(force: bool = False) -> pd.DataFrame:
    """The production windows of every case (burst-aligned, at most 32) and their features."""
    def make():
        r = sum(fe.pmap(_window_job, [(s.sid, s.fs) for s in fe.real_signals().itertuples()]), [])
        return pd.DataFrame(r, columns=["sid", "k", "start", "mode", "active", *FEATURE_NAMES])
    return cached("windows", make, force)


def scores(W: pd.DataFrame, m=None) -> np.ndarray:
    """Class scores of every window row (valid or not)."""
    m = m or model()
    return m.predict_proba(W[CLASSIFIER_FEATURES].to_numpy(np.float32))


# ------------------------------------------------------------------ one decision, taken apart
def trace(F: np.ndarray, m, g, true: str | None = None) -> dict:
    """The production decision for the windows F, plus every quantity a check looked at and where it stopped.
    `final` comes from signal_level.decide itself; the rest explains it."""
    r = sl.decide(m, F, ood=g)
    v = sl.decide(m, F, guarded=False)                               # the vote alone
    out = {"n_windows": r.n_windows, "n_valid": r.n_valid, "top": r.model_top, "score": r.confidence, "agreement": r.agreement,
           "runner_up": r.runner_up, "runner_up_score": r.runner_up_conf, "vote": v.decision, "final": r.decision, "status": sl.status_of(r),
           "family": r.family, "family_score": r.family_conf, "family_agreement": r.family_agreement,
           "distance": None, "limit": None, "absolute": None, "nearest_other": None}
    if r.distances and r.distances.get("available"):
        out.update(distance=r.distances["relative"]["value"], limit=r.distances["relative"]["limit"],
                   absolute=r.distances["absolute"]["value"], nearest_other=r.distances["relative"]["nearest_other"])
    out["fails"] = "|".join(fails(out))
    out["stopped_by"] = "no usable window" if r.n_valid == 0 else (out["fails"].split("|")[0] or "nothing")
    if true is not None:
        out["true"] = true
        out["top_right"] = r.model_top == true
        out["outcome"] = outcome(r.decision, sl.status_of(r), true)
    return out


def fails(t: dict) -> list[str]:
    """Every check this signal fails, each judged on its own."""
    if not t["n_valid"]:
        return []
    f = [t["n_valid"] < sl.MIN_VALID, t["score"] < sl.UNKNOWN_CONF, t["agreement"] < sl.MIN_AGREEMENT,
         t["distance"] is not None and t["top"] != sl.NOISE and t["distance"] > t["limit"]]
    return [c for c, x in zip(CHECKS, f) if x]


def outcome(final: str, status: str, true: str) -> str:
    if status == "family":
        return "right family" if final == f"{mod_family(true)} family" else "wrong family"
    if final == true:                                                # Noise: also when no window holds a signal
        return "right"
    return "unknown" if final == sl.UNKNOWN else "wrong"


def replay(force: bool = False) -> pd.DataFrame:
    """All 98 cases, one row each."""
    def make():
        S, W, m, g = fe.real_signals().set_index("sid"), windows(), model(), guard()
        T = fe.fm_truth().set_index("sid")
        rows = []
        for sid, w in W.groupby("sid", sort=True):
            s = S.loc[sid]
            ok = w.snr_est_db >= sl.VALID_SNR_DB
            rows.append({"sid": sid, "session": s.session, "f_mhz": s.f / 1e6, "obw_khz": s.obw / 1e3, "mode": w["mode"].iloc[0],
                         "snr_db": w.snr_est_db[ok].median(), "proof": T.proof.get(sid, s.source), **trace(w[FEATURE_NAMES].to_numpy(np.float32), m, g, s.label)})
        return pd.DataFrame(rows)
    return cached("replay", make, force)


def _next_second_job(j):
    sid, fs = j
    y = fe.channel(sid)[int(fs):]
    w, st, info = sl.select_windows(y, fs, "burst", classify.MAX_WINDOWS)
    return [[sid, k, int(fs + s), info["mode"], info["active_frac"], *f] for k, (s, f) in enumerate(zip(st, sl.window_features(w, fs)))]


def next_second(force: bool = False) -> pd.DataFrame:
    """The FM signals again, on the second after the one that was classified: would a new inspection say the same?"""
    def make():
        S, R, m, g = fe.real_signals().set_index("sid"), replay().set_index("sid"), model(), guard()
        sids = [s for s in R.index[R.true == "WBFM"] if S.n[s] >= 1.5 * S.fs[s]]
        W = pd.DataFrame(sum(fe.pmap(_next_second_job, [(s, S.fs[s]) for s in sids]), []), columns=["sid", "k", "start", "mode", "active", *FEATURE_NAMES])
        return pd.DataFrame([{"sid": s, **{f"{k}_1": R.loc[s, k] for k in ("top", "score", "final", "outcome")},
                              **{f"{k}_2": v for k, v in trace(w[FEATURE_NAMES].to_numpy(np.float32), m, g, "WBFM").items() if k in ("top", "score", "final", "outcome")}}
                             for s, w in W.groupby("sid", sort=True)])
    return cached("next_second", make, force)


# ------------------------------------------------------------------ cross-check: the app's own entry point on the raw files
def case_files() -> dict[str, str]:
    """sid -> SigMF file, rebuilt in the order feature_eval.real_signals numbered them."""
    from ..dsp.detector_eval import find_recording
    from .signal_eval import signals
    p = [g["meta"] for g in signals() if g["label"] in ("OOK", "GFSK", "Noise")]
    p += [find_recording(a.rec).meta_path for a in fe.pilots().itertuples()]
    p += [find_recording(k).meta_path for k in ("11-50-56", "11-51-48", "11-52-12", "12-18-12", "12-20-32")]
    p += [find_recording(k).meta_path for k in ("11-32-30", "11-33-27", "11-35-55", "11-31-40") for _ in range(2)]
    return {f"R{i:03d}": str(x) for i, x in enumerate(p)}


def _app_job(j):
    from ..core.sigmf_io import SigMFRecording
    from ..dsp.dc import remove_dc
    r = SigMFRecording.open(j["path"])
    fs, fc = r.settings.sample_rate_hz, r.settings.center_freq_hz
    a, y = capture_of(fe.channel(j["sid"]), j["fs"])
    x = r.read(int((j["t0"] + a / j["fs"]) * fs), int(len(y) / j["fs"] * fs)).samples.astype(np.complex64)
    raw = r.datatype == "ci8"
    x = remove_dc(x) if raw else x
    q = classify.classify_capture(x, fs, fc, j["f"], j["obw"], raw_lo=raw, profile=json.loads((DATA_DIR / "receiver" / "profile.json").read_text()))
    e = q["estimate"]
    return {"sid": j["sid"], "app_estimate": e["decision"], "app_status": e["status"], "app_score": q["confidence"], "app_windows": q["n_valid"],
            "app_final": q["decision"], "app_final_status": q["status"], "app_checks": "|".join(q["verified"])}


def app_replay(force: bool = False) -> pd.DataFrame:
    """classify.classify_capture on the raw samples of every case, independent checks included."""
    def make():
        files = case_files()
        jobs = [{"sid": s.sid, "path": files[s.sid], "f": s.f, "obw": s.obw, "t0": s.t0, "fs": s.fs} for s in fe.real_signals().itertuples()]
        return pd.DataFrame(fe.pmap(_app_job, jobs, 5))
    return cached("app", make, force)


# ------------------------------------------------------------------ what each check does
def check_table(R: pd.DataFrame, by: str = "true") -> pd.DataFrame:
    """Per check: right and wrong top classes it stops.
      first    it is the first check to stop the signal (the code's order; adds up to all rejections)
      alone    signals it would stop if it were the only check
      only     signals no other check would stop: what changes if it is removed"""
    d = R[R.n_valid > 0]
    F = d.fails.fillna("").map(lambda s: [x for x in s.split("|") if x])
    rows = []
    for c in CHECKS:
        for how, hit in (("first", F.map(lambda x: x[:1] == [c])), ("alone", F.map(lambda x: c in x)), ("only", F.map(lambda x: x == [c]))):
            rows.append({"check": c, "count": how, "right blocked": int((hit & d.top_right).sum()), "wrong prevented": int((hit & ~d.top_right).sum())})
    return pd.DataFrame(rows).pivot(index="check", columns="count")[["right blocked", "wrong prevented"]].reindex(CHECKS)


# ------------------------------------------------------------------ voting rules
def pooled(P: np.ndarray, classes) -> dict:
    """Both ways of combining window scores P (valid windows only): averaged scores, and one vote per window (ties: the higher average)."""
    mean, win = P.mean(0), P.argmax(1)
    share = np.bincount(win, minlength=P.shape[1]) / len(P)
    a, b = int(mean.argmax()), int(np.lexsort((mean, share))[-1])
    return {"mean_top": classes[a], "mean_score": mean[a], "mean_agreement": share[a], "major_top": classes[b], "major_share": share[b], "major_score": mean[b], "n": len(P)}


def near(F: np.ndarray, g, cls: str) -> bool:
    """The distance check on its own, for any class name (Noise is never checked, as in production)."""
    return True if cls == sl.NOISE else g.check(F, cls)["ok"]


RULES = {                                                             # (which top, accepted when)
    "average + agreement (Tayf)": ("mean_top", lambda d: (d.mean_score >= .6) & (d.mean_agreement >= .6)),
    "average only": ("mean_top", lambda d: d.mean_score >= .6),
    "majority only": ("major_top", lambda d: d.major_share >= .6),
    "average, always answers": ("mean_top", lambda d: d.n > 0),
    "majority, always answers": ("major_top", lambda d: d.n > 0)}


def vote_table(V: pd.DataFrame, distance: bool = False) -> pd.DataFrame:
    """Right / wrong / unknown per voting rule; distance=True: the distance check after it, as in production. No family fallback."""
    rows = []
    for name, (top, ok) in RULES.items():
        a = ok(V) & (V.n >= sl.MIN_VALID)
        if distance:
            a &= V[top.replace("top", "near")].astype(bool)
        r = V[top] == V.true
        rows.append({"rule": name, "right": int((a & r).sum()), "wrong": int((a & ~r).sum()), "unknown": int((~a).sum())})
    return pd.DataFrame(rows).set_index("rule")


def votes(W: pd.DataFrame, P: np.ndarray, true: pd.Series, classes, g) -> pd.DataFrame:
    """One row per signal with both votes. W: window rows with 'sid' and 'snr_est_db'; true: sid -> label."""
    rows = []
    for sid, i in W.groupby("sid", sort=True).indices.items():
        ok = (W.snr_est_db.to_numpy()[i] >= sl.VALID_SNR_DB)
        if ok.any():
            q, F = pooled(P[i][ok], classes), W[FEATURE_NAMES].to_numpy(np.float32)[i][ok]
            rows.append({"sid": sid, "true": true[sid], **q, "mean_near": near(F, g, q["mean_top"]), "major_near": near(F, g, q["major_top"])})
    return pd.DataFrame(rows)


def coverage_curve(V: pd.DataFrame, top: str, value: str) -> pd.DataFrame:
    """Wrong answers against answers given when the least sure signals are dropped first (shape only: no threshold is chosen)."""
    d = V.sort_values(value, ascending=False)
    wrong = (d[top] != d.true).cumsum().to_numpy()
    last = np.r_[d[value].to_numpy()[1:] != d[value].to_numpy()[:-1], True]           # equal values are answered together
    return pd.DataFrame({"answered": np.arange(1, len(d) + 1)[last], "wrong": wrong[last]})


def resample(W: pd.DataFrame, P: np.ndarray, R: pd.DataFrame, n: int = 400, seed: int = 0) -> pd.DataFrame:
    """How much of a decision is luck of the windows: the vote repeated on windows drawn again (with replacement)."""
    rng, rows, cl = np.random.default_rng(seed), [], model().classes_
    ok = W.snr_est_db.to_numpy() >= sl.VALID_SNR_DB
    for sid, i in W.groupby("sid", sort=True).indices.items():
        i = i[ok[i]]
        if len(i) < sl.MIN_VALID:
            continue
        d = [sl.aggregate(P[rng.choice(i, len(i))], cl, np.ones(len(i), bool)).decision for _ in range(n)]
        now = R.set_index("sid").vote[sid]
        rows.append({"sid": sid, "same": float(np.mean([x == now for x in d]))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ synthetic signals: known and never-seen classes
def synthetic(force: bool = False) -> pd.DataFrame:
    """The harness's pseudo-signals (validation groups of 20 windows). 'known': the frozen model. 'unseen': groups of classes
    the diagnostic model (same configuration) never saw. The test split is not read."""
    def make():
        import joblib
        d = pd.read_csv(fe.SYN / "features.csv")
        d = d[d.split == "val"]
        rows = []
        for name, mod in (("known", MODEL), ("unseen", f"{MODEL}_open3")):
            m, g = joblib.load(ood.MODELS_DIR / f"{mod}.joblib"), guard(mod)
            q = d if name == "known" else d[~d.label.isin([str(c) for c in m.classes_])]
            for (lab_, grp), w in q.groupby(["label", "group"], sort=True):
                F = w[FEATURE_NAMES].to_numpy(np.float32)
                t = trace(F, m, g, lab_)
                ok = sl.valid_windows(F)
                v = pooled(m.predict_proba(F[ok][:, [FEATURE_NAMES.index(c) for c in CLASSIFIER_FEATURES]]), m.classes_) if ok.any() else {}
                v.update({f"{k}_near": near(F[ok], g, v[f"{k}_top"]) for k in ("mean", "major") if v})
                rows.append({"set": name, "sid": f"{lab_}-{grp}", "snr_db": w.snr_db.median(), **t, **v})
        return pd.DataFrame(rows)
    return cached("synthetic", make, force)


# ------------------------------------------------------------------ the trees
def booster(m=None):
    return (m or model()).est.get_booster()


def margins(X: np.ndarray, rounds: int | None = None, m=None) -> np.ndarray:
    """Raw class scores (before softmax) after the first `rounds` boosting rounds (all by default)."""
    import xgboost as xgb
    b = booster(m)
    return b.predict(xgb.DMatrix(np.atleast_2d(X)), output_margin=True, iteration_range=(0, rounds or 0))


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def leaf_values(x: np.ndarray, m=None) -> np.ndarray:
    """(rounds, classes): the number each tree adds for window x, read out of the trees themselves by walking them."""
    b, k = booster(m), len((m or model()).classes_)
    T = [json.loads(t) for t in b.get_dump(dump_format="json")]
    out = np.zeros(len(T))
    for i, t in enumerate(T):
        while "leaf" not in t:
            v = np.float32(x[int(t["split"][1:])])
            go = t["yes"] if v < np.float32(t["split_condition"]) else t["no"]
            t = next(c for c in t["children"] if c["nodeid"] == go)
        out[i] = t["leaf"]
    return out.reshape(-1, k)


def path(x: np.ndarray, tree: int, m=None) -> list[str]:
    """The questions one tree asks about window x, and the number it ends with."""
    t, steps = json.loads(booster(m).get_dump(dump_format="json")[tree]), []
    while "leaf" not in t:
        i, c = int(t["split"][1:]), t["split_condition"]
        yes = np.float32(x[i]) < np.float32(c)
        steps.append(f"{CLASSIFIER_FEATURES[i]} = {x[i]:.3g} {'<' if yes else '≥'} {c:.3g}")
        t = next(k for k in t["children"] if k["nodeid"] == (t["yes"] if yes else t["no"]))
    return steps + [f"adds {t['leaf']:+.4f}"]


def contributions(X: np.ndarray, m=None) -> np.ndarray:
    """(windows, classes, features + 1): how much each feature moved each raw score (exact Shapley values of the trees; the last column is the start value)."""
    import xgboost as xgb
    return booster(m).predict(xgb.DMatrix(np.atleast_2d(X)), pred_contribs=True)
