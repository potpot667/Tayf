"""Experiment 12.2: which generator for which class? Small sets of four makers compared through the same 22 features. Test code: production never imports it.

    python -m tayf.ml.generator_eval

today = V0; ours = waveforms_v2; GNU Radio and TorchSig = 60 whole signals per class through the app's own path (compare_v2.outside_signals).
Two questions: does a model trained on one maker's signals understand the others', and how much of the real signals' feature values does each maker cover?"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import bandwidth_eval as bw, compare_v2 as c2, feature_eval as fe
from . import signal_level as sl
from .train import CLASSIFIER_FEATURES as CF

OUT = bw.EXP / "generators"
K = ["AM", "NBFM", "OOK", "2FSK", "GFSK", "GMSK", "BPSK", "QPSK", "16QAM", "OFDM", "WBFM"]
PER = 180


def sources(ours=None) -> dict[str, pd.DataFrame]:
    """The same number of usable windows per class from every maker, spread over its signals; 6-30 dB, so strength is not the difference."""
    out = {}
    for name, d in (("today", pd.read_csv(c2.c.SETS["V0"] / "features.csv")), ("ours", ours if ours is not None else pd.read_csv(bw.EXP / "pilot_V2a" / "features.csv"))):
        out[name] = d.assign(kind=d.label, sid=d.id, g=d.group)
    O = c2.outside_signals()
    for n in ("GNU Radio", "TorchSig"): out[n] = O[(O.source == n) & (O.native != "GFSK@BLE") & (O.native != "GMSK@GSM")].assign(g=lambda q: q.sid)
    r = {}
    for n, d in out.items():
        d = d[(d.snr_est_db >= sl.VALID_SNR_DB) & (d.snr_est_db <= 32) & d.kind.isin(K)].sample(frac=1, random_state=0)
        d = d.assign(turn=d.groupby("sid").cumcount()).sort_values("turn", kind="stable"); r[n] = d.groupby("kind").head(PER).reset_index(drop=True)
    return r


def learn(d, seed=0):
    from . import benchmark as bm
    m = bm._xgb({"max_depth": 4, "learning_rate": .05}); m.est.set_params(random_state=seed, n_jobs=8, n_estimators=200); return m.fit(d[CF].to_numpy(np.float32), d.kind.to_numpy())


def main():
    from sklearn.metrics import f1_score, recall_score
    OUT.mkdir(parents=True, exist_ok=True); S = sources(); print({n: d.kind.value_counts().min() for n, d in S.items()}, flush=True); A, B = [], []
    for tr in S:
        for seed in (0, 1, 2):
            half = np.random.default_rng(seed); g = pd.Series(S[tr].g.unique()); keep = set(g[half.random(len(g)) < .7]); own = S[tr].g.isin(keep); m = learn(S[tr][own], seed)
            for te in S:
                t = S[te] if te != tr else S[te][~own]; p = m.predict(t[CF].to_numpy(np.float32)); A.append(dict(train=tr, test=te, seed=seed, f1=100 * f1_score(t.kind, p, average="macro", labels=K)))
                B += [dict(train=tr, test=te, seed=seed, kind=k, recall=100 * np.mean(p[(t.kind == k).to_numpy()] == k), taken_for=pd.Series(p[(t.kind == k).to_numpy()]).value_counts().drop(k, errors="ignore").index[:1].tolist()) for k in K if (t.kind == k).any()]
    A, B = pd.DataFrame(A), pd.DataFrame(B); A.to_csv(OUT / "cross.csv", index=False); B.to_csv(OUT / "cross_class.csv", index=False)
    print(A.groupby(["train", "test"]).f1.mean().unstack().round(0).to_string()); other = B[(B.train != B.test)]
    print("\nmean recall on the OTHER makers' signals, by class and training maker\n", other.groupby(["kind", "train"]).recall.mean().unstack().round(0).to_string())
    print("\nmean recall of models trained on other makers, by class and maker tested\n", other.groupby(["kind", "test"]).recall.mean().unstack().round(0).to_string())
    print("\nour model's main confusion\n", B[(B.train == "ours") & (B.seed == 0)].assign(x=lambda q: q.recall.round(0).astype(int).astype(str) + " " + q.taken_for.str[0].fillna("")).pivot(index="kind", columns="test", values="x").to_string())
    # realism: share of the real windows' values inside a maker's 1-99 % range
    from . import decision_eval as de
    W = de.windows(); L = fe.real_signals().set_index("sid").label; W = W.assign(kind=W.sid.map(L)); W = W[W.snr_est_db >= 6]; F = [f for f in CF if f not in ("snr_est_db", "on_off_db")]; R = []
    full = {"today": pd.read_csv(c2.c.SETS["V0"] / "features.csv").assign(kind=lambda q: q.label), "ours": pd.read_csv(bw.EXP / "pilot_V2a" / "features.csv").assign(kind=lambda q: q.label)}
    for n in S:
        for k in ("OOK", "GFSK"):
            d = full.get(n, S[n]); d = d[(d.kind == k) & (d.snr_est_db >= 6)][F]; w = W[W.kind == k][F]; lo, hi = d.quantile(.01), d.quantile(.99); q = ((w >= lo) & (w <= hi)); R.append(dict(maker=n, kind=k, covered=100 * q.to_numpy().mean(), worst=q.mean().idxmin(), worst_covered=100 * q.mean().min()))
    R = pd.DataFrame(R); R.to_csv(OUT / "real.csv", index=False); print("\n", R.round(0).to_string())


if __name__ == "__main__":
    main()
