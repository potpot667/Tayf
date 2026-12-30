"""Experiment 12.1: does the width in Hz help? Test code only: production never imports it, nothing is written outside data/ml/exp12.

    python -m tayf.ml.bandwidth_eval            # tables (about 1 minute), then models A and B for V0 and V1 (about 6 minutes)

A  the 22 features;  B  22 + log10(99 % bandwidth in Hz);  C  A, then the width names the FM kind.
The bandwidth is measured from the samples by one function, window_obw: the 99 % width the feature extractor finds inside a window (feature_lab.stages is
the frozen extractor opened up and tested to be identical). Training windows, real windows and other software's windows all go through it."""
from __future__ import annotations

import sys
import time

import joblib
import numpy as np
import pandas as pd

from ..paths import ML_DIR
from . import compare_v1 as c, decision_eval as de, feature_eval as fe, ood
from . import signal_level as sl
from .features import FEATURE_NAMES
from .labels import MOD_FAMILIES, mod_family
from .train import CLASSIFIER_FEATURES as CF

EXP = ML_DIR / "exp12"
OUT = EXP / "bandwidth"
BW = "log_obw"
CF23 = [*CF, BW]
FM, LIMIT_HZ = ("NBFM", "WBFM"), 30e3


# ------------------------------------------------------------------ one measurement for everything
def window_obw(x: np.ndarray, fs: float) -> float:
    """99 % occupied bandwidth (Hz) of one window, exactly as the feature extractor measures it on the way to its features."""
    from .feature_lab import stages
    return float(stages(x, fs)["obw"])


def _obw_job(j):
    xs, fs = j
    return [window_obw(x[:, 0].astype(np.float32) + 1j * x[:, 1].astype(np.float32) if x.ndim == 2 else x, f) for x, f in zip(xs, fs)]


def obw_many(xs, fs, workers: int = 10) -> np.ndarray:
    fs = np.broadcast_to(np.asarray(fs, float), (len(xs),))
    return np.concatenate(fe.pmap(_obw_job, [(np.asarray(xs[i:i + 250]), fs[i:i + 250]) for i in range(0, len(xs), 250)], workers))


def dataset_obw(folder) -> pd.Series:
    """Measured width of every stored example of a training set, in the order of its features.csv."""
    p = OUT / f"obw_{folder.name}.csv"
    if not p.exists():
        d = pd.read_csv(folder / "features.csv", usecols=["id", "label", "fs_hz"]); d["obw"] = np.nan
        for l, i in d.groupby("label", sort=False).indices.items():
            d.loc[i, "obw"] = obw_many(np.load(folder / f"iq_{l}.npy", mmap_mode="r"), d.fs_hz.to_numpy()[i])
        d[["id", "obw"]].to_csv(p, index=False)
    return pd.read_csv(p).obw


def data23(folder) -> pd.DataFrame:
    d = pd.read_csv(folder / "features.csv")
    return d.assign(obw_m=dataset_obw(folder)).assign(**{BW: lambda q: np.log10(q.obw_m)})


def _real_job(j):
    sid, fs, starts = j; y = fe.channel(sid)
    return [[sid, s, window_obw(y[s:s + 4096], fs)] for s in starts]


def real_obw(W: pd.DataFrame, name: str) -> pd.DataFrame:
    p = OUT / f"obw_{name}.csv"
    if not p.exists():
        fs = fe.real_signals().set_index("sid").fs
        r = sum(fe.pmap(_real_job, [(s, fs[s], w.start.astype(int).tolist()) for s, w in W.groupby("sid")], 10), [])
        pd.DataFrame(r, columns=["sid", "start", "obw_m"]).to_csv(p, index=False)
    return W.merge(pd.read_csv(p), on=["sid", "start"], how="left", validate="one_to_one").assign(**{BW: lambda q: np.log10(q.obw_m)})


def outside_obw() -> pd.DataFrame:
    X = c.outside(); p = OUT / "obw_outside.csv"
    if not p.exists():
        o = [obw_many(z["x"], z["sample_rate_hz"]) for z in (np.load(q) for q in (ML_DIR / "dataset_design" / "gr.npz", ML_DIR / "dataset_design" / "ts.npz", c.OUT / "gr.npz", c.OUT / "ts.npz"))]
        pd.DataFrame({"obw_m": np.concatenate(o)}).to_csv(p, index=False)
    return X.assign(obw_m=pd.read_csv(p).obw_m).assign(**{BW: lambda q: np.log10(q.obw_m)})


# ------------------------------------------------------------------ models that may use the 23rd number; decisions exactly as production's
class Wide:
    """A trained model with its own list of columns, answering for tables instead of for the 24-column matrix."""
    def __init__(self, m, g, cols):
        self.m, self.g, self.cols, self.classes_ = m, g, cols, np.array([str(k) for k in m.classes_])

    def proba(self, w: pd.DataFrame) -> np.ndarray:
        return self.m.predict_proba(w[self.cols].to_numpy(np.float32))


def in_airtime(d: pd.DataFrame) -> pd.DataFrame:
    """The width in airtime's place. features.csv has that name twice (metadata, then the feature, which pandas calls airtime.1): both are replaced."""
    return d.assign(**{k: d[BW] for k in ("airtime", "airtime.1") if k in d or k == "airtime"})


def guard_for(d: pd.DataFrame, classes, cols):
    """The distance check, recipe unchanged. For B it is fitted on the 23 numbers too: the last column is swapped into the unused airtime place."""
    if BW not in cols:
        return ood.fit(d, classes)
    return ood.fit(in_airtime(d), classes, features=[*CF, "airtime"])


def matrix(w: pd.DataFrame, cols) -> np.ndarray:
    from .inspector_eval import _features
    return _features(w if BW not in cols else in_airtime(w))


class _P:
    """predict_proba that returns rows computed beforehand (sl.decide asks for the features' columns; the answer is the same)."""
    def __init__(self, P, classes): self.P, self.classes_ = P, classes
    def predict_proba(self, X): return self.P


def by_width(P, classes, F, g, obw) -> str | None:
    """Approach C, as in notebook 11: the family rule of the app must accept FM, then the measured width names it."""
    i = [list(classes).index(k) for k in FM if k in classes]
    if len(i) < 2 or P[:, i].sum(1).mean() < sl.UNKNOWN_CONF or np.isin(P.argmax(1), i).mean() < sl.MIN_AGREEMENT or not any(g.check(F, k, exclude=FM)["ok"] for k in FM):
        return None
    return "WBFM" if obw > LIMIT_HZ else "NBFM"


def answer(M: Wide, w: pd.DataFrame, true: str, P=None, rule_obw=None) -> dict:
    """One signal (its windows w) as the app would answer; also approach C from the same scores."""
    P = M.proba(w) if P is None else P; F = matrix(w, M.cols)
    r = sl.decide(_P(P, M.classes_), F, ood=M.g); ok = sl.valid_windows(F); st = sl.status_of(r)
    out = dict(final=r.decision, status=st, top=r.model_top, score=r.confidence, n_valid=int(ok.sum()), outcome=de.outcome(r.decision, st, true))
    if BW not in M.cols:
        obw = float(np.median(w.obw_m[ok])) if rule_obw is None and ok.any() else rule_obw
        n = by_width(P[ok], M.classes_, F[ok], M.g, obw) if ok.sum() >= sl.MIN_VALID else None
        out.update(rule=n or r.decision, rule_outcome=de.outcome(n or r.decision, "identified" if n else st, true), obw=obw)
    return out


def single(M: Wide, X: pd.DataFrame) -> pd.DataFrame:
    """Outside windows one by one: the top class, whether it would be named (score and distance check), and approach C."""
    P = M.proba(X); F = matrix(X, M.cols); top = M.classes_[P.argmax(1)]; named = P.max(1) >= sl.UNKNOWN_CONF
    for i in np.flatnonzero(named):
        named[i] = de.near(F[i:i + 1], M.g, top[i])
    out = pd.DataFrame(dict(source=X.source.to_numpy(), kind=X.kind.to_numpy(), obw=X.obw_m.to_numpy(), top=top, named=named))
    if BW not in M.cols:
        n = [by_width(P[i:i + 1], M.classes_, F[i:i + 1], M.g, o) for i, o in enumerate(X.obw_m)]
        out["rule_top"] = [a or t for a, t in zip(n, top)]; out["rule_named"] = [bool(a) or bool(k) for a, k in zip(n, named)]
    return out


def fit(folder, approach: str, seed: int, held=()) -> Wide:
    p = OUT / "models" / f"{folder.name}_{approach}_seed{seed}{'_open' if held else ''}.joblib"
    if p.exists():
        return joblib.load(p)
    cols = CF if approach == "A" else CF23
    d = data23(folder); d = d[(d.split != "test") & ~d.label.isin(held)]
    m = fe.fit(d, cols, seed); m.est.set_params(n_jobs=6)
    M = Wide(m, guard_for(d, [str(k) for k in m.classes_], cols), cols)
    p.parent.mkdir(parents=True, exist_ok=True); joblib.dump(M, p)
    return M


def recipe(X: pd.DataFrame, top: str = "top") -> float:
    from sklearn.metrics import f1_score
    k = X[X.kind.isin(c.RECIPE)]
    return 100 * f1_score(k.kind, k[top], average="macro", labels=c.RECIPE)


def study(versions=("V0", "V1"), out=OUT) -> None:
    """Every approach on every version: real signals, their next second, other software, own validation groups."""
    t0 = time.time(); (out / "tables").mkdir(parents=True, exist_ok=True)
    W, W2, X = real_obw(de.windows(), "real"), real_obw(c.next_windows(), "next"), outside_obw()
    X = X[X.snr_est_db >= sl.VALID_SNR_DB].reset_index(drop=True); S = fe.real_signals().set_index("sid")
    print(f"tables ready, {time.time() - t0:.0f} s", flush=True)
    for v in versions:
        f = out / "tables" / f"{v}.pkl"
        if f.exists():
            continue
        R, O, G = [], [], []
        for a in "AB":
            for s in c.SEEDS:
                M = fit(c.SETS[v], a, s); tag = dict(version=v, approach=a, seed=s)
                for name, T in (("first second", W), ("next second", W2)):
                    P = M.proba(T)
                    for sid, i in T.groupby("sid").indices.items():
                        R.append({"when": name, "sid": sid, "session": S.session[sid], "true": S.label[sid], **answer(M, T.iloc[i], S.label[sid], P[i]), **tag})
                O.append(single(M, X).assign(**tag))
                d = data23(c.SETS[v]); d = d[d.split == "val"]; P = M.proba(d)
                for (l, g), i in d.groupby(["label", "group"]).indices.items():
                    G.append({"true": l, "group": g, **answer(M, d.iloc[i], l, P[i]), **tag})
                print(v, a, s, f"{time.time() - t0:.0f} s", flush=True)
        joblib.dump(dict(real=pd.DataFrame(R), outside=pd.concat(O), groups=pd.DataFrame(G)), f)


if __name__ == "__main__":
    from tayf.ml.bandwidth_eval import study as run                         # so that saved models name this module, not __main__
    run()
