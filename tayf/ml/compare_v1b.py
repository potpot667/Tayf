"""V1b (V1 + realistic narrow FM) against V0, by the same rule and the same code as notebook 10 (notebook 11). Test code only.

    python -m tayf.ml.compare_v1b        # trains V1b with 3 seeds, about 2 minutes; tables in data/ml/compare_v1/v1b/

FIXED BEFORE V1b WAS TRAINED:
  - the five tests and limits of compare_v1, unchanged, V1b against V0 (the model in the app);
  - two goals for this step alone: narrow FM made by GNU Radio and TorchSig gets a wrong name in at most 2 points more windows than
    with V0, and at least as many of the 40 whole simulated narrow-FM signals get their exact name as with V0.
Expected before training: Refusal A may fail again, because nothing here teaches the model about LoRa chirps.
Not fully blind: the narrow-FM generator was compared with GNU Radio's narrow FM, which is also part of the recipe test."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import compare_v1 as c

OUT = c.OUT / "v1b"
GOAL_POINTS = 2.0


def table(name: str) -> pd.DataFrame:
    """One result table with V0, V1 and V1b."""
    return pd.concat([c.read(name), c.read(name, OUT)], ignore_index=True)


def wrong_names(X: pd.DataFrame) -> pd.DataFrame:
    """Share of the outside windows given a wrong name, per class, software and version."""
    k = X[X.kind.isin(c.RECIPE + ["WBFM"])]
    return (100 * k.assign(w=k.named.astype(bool) & (k.top != k.kind)).groupby(["kind", "source", "version"]).w.mean()).unstack()


def goals() -> pd.DataFrame:
    X, S = table("outside_answers"), table("signals"); n = X[X.kind == "NBFM"]; S = S[S.true == "NBFM"]
    w = 100 * n.assign(w=n.named.astype(bool) & (n.top != n.kind)).groupby("version").w.mean()
    e = S.assign(ok=S.final == "NBFM").groupby("version").ok.mean() * 100
    return pd.DataFrame([("narrow FM, other software: wrong name, % of windows", w.V0, w.V1, w.V1b, f"<= V0 + {GOAL_POINTS:.0f}", w.V1b <= w.V0 + GOAL_POINTS),
                         ("narrow FM, whole signals: exact name, %", e.V0, e.V1, e.V1b, ">= V0", e.V1b >= e.V0)], columns=["goal", "V0", "V1", "V1b", "limit", "passed"])


def verdict() -> pd.DataFrame:
    return c.verdict("V1b", table("real"), table("scores"))


# ------------------------------------------------------------------ after the verdict: is the missing piece the width in kHz? (an idea, decides nothing)
FM, LIMIT_HZ = ("NBFM", "WBFM"), 30e3        # licensed voice FM is at most 16 kHz wide; broadcast stations are far wider (narrowest of our 58: 47 kHz)


def by_width(P: np.ndarray, classes, F: np.ndarray, g, obw: float) -> str | None:
    """The FM family answers as the app's family rule does (summed score and votes >= 0.6, distance check of one member), then the
    measured width names it. None: the family rule does not apply."""
    i = [list(classes).index(k) for k in FM]
    if P[:, i].sum(1).mean() < c.sl.UNKNOWN_CONF or np.isin(P.argmax(1), i).mean() < c.sl.MIN_AGREEMENT or not any(g.check(F, k, exclude=FM)["ok"] for k in FM):
        return None
    return "WBFM" if obw > LIMIT_HZ else "NBFM"


def width_rule() -> pd.DataFrame:
    """Every real signal, whole simulated signal and outside window again, with and without the width rule; stored models, no training."""
    import joblib
    p = OUT / "width_rule.csv"
    if p.exists():
        return c.read("width_rule", OUT)
    ix, rows = [c.FEATURE_NAMES.index(k) for k in c.CF], []
    S = c.fe.real_signals().set_index("sid"); W = c.de.windows(); G = c.signal_windows(); X = c.outside()
    X["obw"] = np.r_[tuple(np.load(q)["obw99_hz"] for q in (c.ML_DIR / "dataset_design" / "gr.npz", c.ML_DIR / "dataset_design" / "ts.npz", c.OUT / "gr.npz", c.OUT / "ts.npz"))]
    jobs = [("real", s, S.label[s], S.session[s], S.obw[s], w) for s, w in W.groupby("sid")] + [("whole signals", f"{l}-{i}", l, "simulated", w.obw.iloc[0], w) for (l, i), w in G.groupby(["label", "i"])] \
        + [(q.source, f"x{i}", q.kind, "outside", q.obw, X.iloc[i:i + 1]) for i, q in enumerate(X.itertuples()) if q.snr_est_db >= c.sl.VALID_SNR_DB]
    for v, folder in (("V0", c.OUT), ("V1", c.OUT), ("V1b", OUT)):
        m, z = joblib.load(folder / f"{v}_seed0.joblib"), np.load(folder / f"{v}_seed0_ood.npz")
        g = c.ood.OODGuard(*(z[k] for k in ("classes", "features", "mu0", "sd0", "loc", "prec", "wq", "thr"))); cl = [str(k) for k in m.classes_]
        P = m.predict_proba(np.concatenate([w[c.FEATURE_NAMES].to_numpy(np.float32) for *_, w in jobs])[:, ix]); at = 0
        for kind, sid, true, session, obw, w in jobs:
            F, q = w[c.FEATURE_NAMES].to_numpy(np.float32), P[at:at + len(w)]; at += len(w); ok = c.sl.valid_windows(F)
            if session == "outside":
                top = cl[q[0].argmax()]; old = top if q[0].max() >= c.sl.UNKNOWN_CONF and c.de.near(F, g, top) else "Unknown"
            else:
                old = c.sl.decide(m, F, ood=g).decision
            new = by_width(q[ok], cl, F[ok], g, obw) if ok.sum() >= (1 if session == "outside" else c.sl.MIN_VALID) else None
            rows.append(dict(version=v, set=kind, sid=sid, true=true, session=session, obw=obw, old=old, new=new or old))
    pd.DataFrame(rows).to_csv(p, index=False)
    return width_rule()


def main():
    c.run(("V1b",), OUT); c.signals(("V1b",), OUT)
    print(verdict().to_string()); print(goals().round(1).to_string())


if __name__ == "__main__":
    main()
