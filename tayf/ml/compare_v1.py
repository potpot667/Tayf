"""Step 3.3: the same XGBoost trained on V0 and on V1, compared by the rule of notebook 08 (notebook 10). Test code only:
production never imports it, the frozen model is only read, and all new models stay in data/ml/compare_v1/.

    python -m tayf.ml.compare_v1            # about 5 minutes; tables in data/ml/compare_v1/

FIXED BEFORE ANY MODEL WAS TRAINED (notebook 08, section 8, plus the details it left open, marked *):
  - only the training folder differs: 22 features, depth 4, rate 0.05, 600 rounds, training split, seeds 0, 1, 2; the distance
    check is refitted by its own recipe on the same training data; vote and limits as in the app; the test split is not read;
  - * a signal's answer for a version = the outcome at least 2 of its 3 seeds give (three different outcomes: "unknown");
  - * "right" = the exact class after all checks, as the app would show it. "FM family" is not right and not wrong;
  - V1 replaces V0 only if, on the December recordings, signals won - signals lost >= 6 and no wrong name is added, and
    the key fob, Bluetooth and noise signals of all days stay right,
    the recipe test (BPSK, QPSK, 16QAM, NBFM, AM, OOK, GFSK made by GNU Radio and TorchSig) loses at most 2 points of macro F1,
    * the share of Refusal A windows (8PSK, single sideband, LoRa chirps) given a name rises by at most 2 points.
Refusal B and any new recording day stay unopened."""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from ..paths import ML_DIR
from . import decision_eval as de, feature_eval as fe, ood
from . import signal_level as sl
from .features import FEATURE_NAMES, extract_many
from .inspector_eval import HELD_OUT, _features
from .train import CLASSIFIER_FEATURES as CF

OUT = ML_DIR / "compare_v1"
SETS = {"V0": ML_DIR / "synthetic_v1", "V1": ML_DIR / "synthetic_v1_1fm", "V1b": ML_DIR / "synthetic_v1b"}
FIRST = ("V0", "V1")                                    # notebook 10; V1b came later and is added by compare_v1b (notebook 11)
SEEDS = (0, 1, 2)
DECEMBER = ("17-12", "18-12", "26-12")
RECIPE = ["BPSK", "QPSK", "16QAM", "NBFM", "AM", "OOK", "GFSK"]
REFUSE = ["8PSK", "AM-SSB", "CSS"]
LIMITS = dict(net=6, recipe_points=2.0, refusal_points=2.0)


def data(v: str) -> pd.DataFrame:
    d = pd.read_csv(SETS[v] / "features.csv")
    return d[d.split != "test"]


def train(v: str, seed: int, held: tuple = ()):
    """(model, distance check) of one version. held: classes left out, to see what the model calls a class it never met."""
    d = data(v)
    d = d[~d.label.isin(held)]
    m = fe.fit(d, CF, seed)
    m.est.set_params(n_jobs=4)
    return m, ood.fit(d, [str(c) for c in m.classes_])


def outside() -> pd.DataFrame:
    """Features of the signals made by GNU Radio and TorchSig (notebook 08's 1760 + the 1760 made for this test)."""
    p = OUT / "outside.csv"
    if p.exists():
        return pd.read_csv(p)
    a = pd.read_csv(ML_DIR / "dataset_design" / "pilot_features.csv")
    out = [a.assign(kind=a.native.str.split("@").str[0].replace({"AM-DSB": "AM"}))]
    for g, name in (("gr", "GNU Radio"), ("ts", "TorchSig")):
        z = np.load(OUT / f"{g}.npz")
        F = extract_many(z["x"], z["sample_rate_hz"], workers=8)
        out.append(pd.DataFrame(F, columns=FEATURE_NAMES).assign(source=name, native=z["label"], snr=z["snr_db"], kind=z["label"]))
    pd.concat(out)[[*FEATURE_NAMES, "source", "native", "kind", "snr"]].to_csv(p, index=False)
    return pd.read_csv(p)


def next_windows() -> pd.DataFrame:
    """The FM signals one second later (notebook 07's stability test), as windows."""
    p = OUT / "next_windows.csv"
    if not p.exists():
        S = fe.real_signals()
        q = S[(S.label == "WBFM") & (S.n >= 1.5 * S.fs)]
        r = sum(fe.pmap(de._next_second_job, list(zip(q.sid, q.fs))), [])
        pd.DataFrame(r, columns=["sid", "k", "start", "mode", "active", *FEATURE_NAMES]).to_csv(p, index=False)
    return pd.read_csv(p)


def real(m, g, W: pd.DataFrame) -> pd.DataFrame:
    S = fe.real_signals().set_index("sid")
    return pd.DataFrame([{"sid": s, "session": S.session[s], "f_mhz": S.f[s] / 1e6, **de.trace(w[FEATURE_NAMES].to_numpy(np.float32), m, g, S.label[s])}
                         for s, w in W.groupby("sid", sort=True)])


def named(m, g, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Single windows: (top class, would it be named: score >= 0.6 and the distance check passed)."""
    P = m.predict_proba(F[:, [FEATURE_NAMES.index(c) for c in CF]])
    top, ok = m.classes_[P.argmax(1)].astype(str), P.max(1) >= sl.UNKNOWN_CONF
    for i in np.flatnonzero(ok):
        ok[i] = de.near(F[i:i + 1], g, top[i])
    return top, ok


def groups(m, g, d: pd.DataFrame) -> pd.DataFrame:
    """Synthetic validation groups of 20 windows as signals."""
    return pd.DataFrame([{"group": k, "snr_db": w.snr_db.median(), **de.trace(_features(w), m, g, l)} for (l, k), w in d.groupby(["label", "group"], sort=True)])


def run(versions=FIRST, out=OUT):
    from sklearn.metrics import f1_score
    t0 = time.time()
    W, W2, O = de.windows(), next_windows(), outside()
    O = O[O.snr_est_db >= sl.VALID_SNR_DB].reset_index(drop=True)
    FO = O[FEATURE_NAMES].to_numpy(np.float32)
    R, N, X, V, U, M = [], [], [], [], [], []
    print(f"inputs ready, {time.time() - t0:.0f} s", flush=True)
    out.mkdir(exist_ok=True)
    for v in versions:
        d = data(v); val = d[d.split == "val"]
        for s in SEEDS:
            m, g = train(v, s)
            tag = dict(version=v, seed=s)
            import joblib
            joblib.dump(m, out / f"{v}_seed{s}.joblib"); g.save(out / f"{v}_seed{s}_ood.npz", tag)
            R.append(real(m, g, W).assign(**tag)); N.append(real(m, g, W2).assign(**tag)); V.append(groups(m, g, val).assign(**tag))
            top, ok = named(m, g, FO); X.append(O[["source", "native", "kind", "snr", "snr_est_db"]].assign(top=top, named=ok, **tag))
            r = O.kind.isin(RECIPE).to_numpy()
            M.append({**tag, **fe.score(m, d, CF), "recipe macro F1": f1_score(O.kind[r], top[r], average="macro", labels=RECIPE),
                      **{f"named {k}": ok[(O.kind == k).to_numpy()].mean() for k in REFUSE}, "refusal named": np.mean([ok[(O.kind == k).to_numpy()].mean() for k in REFUSE]),
                      **{f"importance {c}": x for c, x in zip(CF, m.est.feature_importances_)}})
            mo, go = train(v, s, tuple(HELD_OUT))
            U.append(groups(mo, go, val[val.label.isin(HELD_OUT)]).assign(**tag))
            print(v, s, f"{time.time() - t0:.0f} s", flush=True)
    for name, t in dict(real=R, next_second=N, outside_answers=X, synthetic=V, unseen=U).items():
        pd.concat(t).to_csv(out / f"{name}.csv", index=False)
    pd.DataFrame(M).to_csv(out / "scores.csv", index=False)
    if out != OUT:
        return
    j = verdict(); j.to_csv(OUT / "verdict.csv", index=False)
    print(j.to_string()); return j


def read(name: str, out=OUT) -> pd.DataFrame:
    return pd.read_csv(out / f"{name}.csv", keep_default_na=False, na_values=["", "nan"])


def majority(o: pd.Series) -> str:
    c = o.value_counts()
    return c.index[0] if c.iloc[0] >= 2 else "unknown"


def paired(R: pd.DataFrame, column: str = "outcome") -> pd.DataFrame:
    """One row per real signal: the answer of each version (at least 2 of 3 seeds)."""
    p = R.groupby(["sid", "session", "true", "version"])[column].agg(majority).unstack("version").reset_index()
    return p.assign(december=p.session.str[:5].isin(DECEMBER))


def verdict(new: str = "V1", R=None, M=None) -> pd.DataFrame:
    """The five tests of version `new` against V0."""
    p, M = paired(read("real") if R is None else R), (read("scores") if M is None else M).groupby("version").mean()
    bad = lambda s: s.isin(["wrong", "wrong family"])
    d, o = p[p.december], p[p.true != "WBFM"]
    won, lost = int(((d[new] == "right") & (d.V0 != "right")).sum()), int(((d.V0 == "right") & (d[new] != "right")).sum())
    names = int((bad(p[new]) & ~bad(p.V0)).sum())
    f, r = 100 * (M["recipe macro F1"][new] - M["recipe macro F1"].V0), 100 * (M["refusal named"][new] - M["refusal named"].V0)
    return pd.DataFrame([
        ("December: signals won - lost", f"{won} - {lost} = {won - lost}", f">= {LIMITS['net']}", won - lost >= LIMITS["net"]),
        ("new wrong names, all recordings", names, "0", names == 0),
        ("key fob, Bluetooth, noise right", f"{(o[new] == 'right').sum()} of {len(o)}", f"all {(o.V0 == 'right').sum()} V0 has", bool((o[new] == "right")[o.V0 == "right"].all())),
        ("recipe test, macro F1 change (points)", round(f, 1), f">= -{LIMITS['recipe_points']:.0f}", f >= -LIMITS["recipe_points"]),
        ("Refusal A, share named, change (points)", round(r, 1), f"<= +{LIMITS['refusal_points']:.0f}", r <= LIMITS["refusal_points"])],
        columns=["test", "result", "limit", "passed"])


# ------------------------------------------------------------------ after the verdict: whole signals instead of single windows (explains, decides nothing)
def _lora(rng):
    """LoRa-type chirps: the frequency sweeps up through the whole width again and again, each symbol starting elsewhere."""
    from .dataset_lab import RAW
    bw, sf = rng.choice([125e3, 250e3, 500e3]), int(rng.integers(7, 12)); fs = 8 * bw; ns = 8 * 2 ** sf
    start = np.repeat(rng.integers(0, 2 ** sf, RAW // ns + 1) / 2 ** sf, ns)[:RAW]; u = (start + (np.arange(RAW) % ns) / ns) % 1
    return np.exp(2j * np.pi * np.cumsum((u - .5) * bw) / fs), np.ones(RAW, bool), fs, 1.5 * bw, dict(sf=sf)


def _psk8(rng):
    from scipy import signal as sps
    from .dataset_lab import RAW
    from .synth import rrc
    rate = np.exp(rng.uniform(np.log(5e3), np.log(1e6))); up = np.zeros(RAW + 160, complex); up[::10] = np.exp(2j * np.pi / 8 * rng.integers(0, 8, len(up[::10])))
    return sps.fftconvolve(up, rrc(rng.uniform(.15, .5), 10), "same")[80:80 + RAW], np.ones(RAW, bool), rate * 10, 1.5 * rate, {}


def _signal_job(j):
    from . import dataset_lab as dl
    label, i = j
    dl.MAKERS.update({"LoRa": _lora, "8PSK": _psk8})
    c = dl.simulate(label, np.random.default_rng([33, *label.encode(), i]), snr_db=float(np.random.default_rng([34, i]).uniform(12, 40)))
    q = dl.process(c, 32)
    return [[label, i, c["snr"], c["obw"], *f] for f in q["F"]] if q["found"] else []


def signal_windows(n: int = 40) -> pd.DataFrame:
    p = OUT / "signal_windows.csv"
    if not p.exists():
        L = ["WBFM", "NBFM", "GFSK", "BPSK", "QPSK", "16QAM", "LoRa", "8PSK"]
        pd.DataFrame(sum(fe.pmap(_signal_job, [(l, i) for i in range(n) for l in L], 12, 2), []), columns=["label", "i", "snr", "obw", *FEATURE_NAMES]).to_csv(p, index=False)
    return pd.read_csv(p)


def signals(versions=FIRST, out=OUT) -> pd.DataFrame:
    """Whole simulated signals (raw 8-bit capture, Tayf's own Inspector and cut, up to 32 windows) answered as the app would.
    AM, on/off keying and single sideband are left out: such short captures hold only 1-2 of their (narrow) windows."""
    import joblib
    p = out / "signals.csv"
    if not p.exists():
        W, rows = signal_windows(), []
        for v in versions:
            for s in SEEDS:
                m, z = joblib.load(out / f"{v}_seed{s}.joblib"), np.load(out / f"{v}_seed{s}_ood.npz")
                g = ood.OODGuard(*(z[k] for k in ("classes", "features", "mu0", "sd0", "loc", "prec", "wq", "thr")))
                rows += [dict(version=v, seed=s, sid=f"{l}-{i}", session="simulated", snr=w.snr.iloc[0], obw=w.obw.iloc[0],
                              **de.trace(w[FEATURE_NAMES].to_numpy(np.float32), m, g, l if l in m.classes_ else "stranger")) for (l, i), w in W.groupby(["label", "i"])]
        pd.DataFrame(rows).to_csv(p, index=False)
    return read("signals", out)


if __name__ == "__main__":
    print(verdict().to_string()) if "--verdict" in sys.argv else run()
