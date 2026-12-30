"""Training and evaluation of V2a, V2b, V2c beside V0 and V1 (experiments 12.2 to 12.5). Test code: production never imports it.

    python -m tayf.ml.compare_v2 outside            # whole signals of GNU Radio and TorchSig through the app's own path (once)
    python -m tayf.ml.compare_v2 train V2a          # five tests (compare_v1's code, unchanged) + the wider tables, 22 features
    python -m tayf.ml.compare_v2 wide V2a           # the same tables with 23 features, and the width rule
    python -m tayf.ml.compare_v2 verdict V2a V1     # five tests against V0 and against the version before

Rules: notebooks/12_dataset_and_classification_experiments.md, section 0."""
from __future__ import annotations

import sys
import time

import joblib
import numpy as np
import pandas as pd

from . import bandwidth_eval as bw, compare_v1 as c, feature_eval as fe
from . import signal_level as sl
from .features import FEATURE_NAMES, extract
from .labels import mod_family

EXP = bw.EXP
OUT = EXP / "compare"
NEW = {v: EXP / v for v in ("V2a", "V2b", "V2c")}
c.SETS.update(NEW)                                                          # only in this process
REFUSE = ["8PSK", "AM-SSB", "CSS"]


# ------------------------------------------------------------------ whole signals made by other software
def _long_job(j):
    from ..dsp.inspect import inspect
    from . import classify
    path, i, row = j; z = np.load(path, mmap_mode="r"); x = np.array(z[i]).astype(np.complex64); fs, w = row["fs"], row["obw_true"] * 1.4; r = np.random.default_rng([12, i])
    q = inspect(x, fs, float(r.uniform(-.1, .1) * row["obw_true"]), min(w, .8 * fs))
    if not q.signal_found or q.obw_hz <= 0: return []
    b = min(q.obw_hz, w); y, rate = classify.channel(x, fs, q.f_center_hz, min(4., fs / b) * b); W, st, _ = sl.burst_windows(y, rate, classify.MAX_WINDOWS)
    return [[*row.values(), b, rate, int(s), bw.window_obw(k, rate), *[v[f] for f in FEATURE_NAMES]] for s, k in zip(st, W) for v in [extract(k, rate)]]


def outside_signals() -> pd.DataFrame:
    p = EXP / "outside" / "signals.csv"
    if not p.exists():
        rows = []
        for g, name in (("gr", "GNU Radio"), ("ts", "TorchSig")):
            m = pd.read_csv(EXP / "outside" / f"{g}_meta.csv"); jobs = [(str(EXP / "outside" / f"{g}_x.npy"), i, dict(source=name, native=q.label, kind=q.label.split("@")[0].replace("AM-DSB", "AM"), sid=f"{g}-{i}", snr=q.snr_db, fs=q.sample_rate_hz, obw_true=q.obw99_hz)) for i, q in enumerate(m.itertuples())]
            rows += sum(fe.pmap(_long_job, jobs, 10, 4), [])
        pd.DataFrame(rows, columns=["source", "native", "kind", "sid", "snr", "fs", "obw_true", "obw_app", "rate", "start", "obw_m", *FEATURE_NAMES]).to_csv(p, index=False)
    return pd.read_csv(p).assign(**{bw.BW: lambda q: np.log10(q.obw_m)})


def captures(version: str) -> pd.DataFrame:
    """Every window of the validation captures of V2b or V2c."""
    p = NEW[version] / "val_windows.csv"; d = pd.read_csv(p)
    if "obw_m" not in d: raise RuntimeError("val_windows.csv holds no measured width")
    return d.assign(**{bw.BW: lambda q: np.log10(q.obw_m)})


# ------------------------------------------------------------------ the wider tables
def answers(M, T: pd.DataFrame, key: str, label: str, keep=(), rule_obw: str | None = None) -> pd.DataFrame:
    P, rows = M.proba(T), []
    for k, i in T.groupby(key, sort=False).indices.items():
        w = T.iloc[i]; q = w.iloc[0]; true = q[label] if q[label] in M.classes_ else "stranger"
        rows.append({key: k, "true": q[label], **{f: q[f] for f in keep}, **bw.answer(M, w, true, P[i], None if rule_obw is None else float(q[rule_obw]))})
    return pd.DataFrame(rows)


def wide(version: str, approaches="AB", out=OUT) -> None:
    """All tables of one version: 22 features (A, and C from it) and 23 features (B), three seeds."""
    t0 = time.time(); f = out / f"{version}_wide.pkl"; D = joblib.load(f) if f.exists() else {}
    W, W2, X, O = bw.real_obw(c.de.windows(), "real"), bw.real_obw(c.next_windows(), "next"), bw.outside_obw(), outside_signals(); S = fe.real_signals().set_index("sid"); X = X[X.snr_est_db >= sl.VALID_SNR_DB].reset_index(drop=True)
    for T in (W, W2): T["true_"], T["session"] = T.sid.map(S.label), T.sid.map(S.session)
    vals = {v: bw.data23(p) for v, p in c.SETS.items() if v != "V1b" and (p / "features.csv").exists()}; caps = {v: captures(v) for v in ("V2b", "V2c") if (NEW[v] / "features.csv").exists()}
    for a in approaches:
        for s in c.SEEDS:
            M = bw.fit(c.SETS[version], a, s); tag = dict(version=version, approach=a, seed=s); K = lambda name: (name, a, s); put = lambda name, make: D.__contains__(K(name)) or D.__setitem__(K(name), make().assign(**tag))
            put("real", lambda: answers(M, W, "sid", "true_", ("session",))); put("next", lambda: answers(M, W2, "sid", "true_", ("session",))); put("outside windows", lambda: bw.single(M, X)); put("outside signals", lambda: answers(M, O, "sid", "kind", ("source", "native", "snr", "obw_true", "obw_app")))
            for v, d in vals.items(): put(f"groups {v}", lambda: answers(M, d[d.split == "val"], "group", "label"))
            for v, d in caps.items(): put(f"captures {v}", lambda: answers(M, d, "id", "label", ("snr_db", "obw_true", "obw_app")))
            joblib.dump(D, f); print(version, a, s, f"{time.time() - t0:.0f} s", flush=True)


def tables(version: str, name: str, out=OUT) -> pd.DataFrame:
    D = joblib.load(out / f"{version}_wide.pkl"); return pd.concat([t for k, t in D.items() if k[0] == name], ignore_index=True)


def train(version: str) -> None:
    out = OUT / version; out.mkdir(parents=True, exist_ok=True)
    if not (out / "scores.csv").exists(): c.run((version,), out)


def loaded(name: str, versions) -> pd.DataFrame:
    return pd.concat([c.read(name).query("version in @versions")] + [c.read(name, OUT / v).query("version == @v") for v in versions if v in NEW], ignore_index=True)


def verdict(new: str, before: str = "V0") -> pd.DataFrame:
    """The five tests, code of compare_v1; `before` takes V0's place when a version is compared with the one before it."""
    ren = lambda t: t.assign(version=t.version.replace({before: "V0"})) if before != "V0" else t
    return c.verdict(new, ren(loaded("real", [before, new])), ren(loaded("scores", [before, new])))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "outside": print(outside_signals().groupby(["source", "kind"]).sid.nunique().unstack(0).to_string())
    elif a[0] == "train": [train(v) for v in a[1:]]
    elif a[0] == "wide": [wide(v) for v in a[1:]]
    else: print(verdict(*a[1:]).to_string())
