"""Diagnosis made AFTER the V2b / V2c results: why does the distance check refuse the real key fob? Nothing here enters the five tests.

The check's limit is the 95th percentile, over the class's training groups, of the median distance of a group. A group holds 20 different transmitters; a signal is
one transmitter heard 3 to 32 times. Three rules, same trained models (22 features, 3 seeds):
  as is      limits from training groups (production's recipe)
  captures   limits from whole simulated signals: 95th percentile over the V2c validation captures of the class (no real signal, no other software used)
  none       no distance check
Written to data/ml/exp12/distance_unit/."""
import copy

import joblib
import numpy as np
import pandas as pd

import tayf
from tayf.ml import bandwidth_eval as bw, compare_v1 as c, compare_v2 as c2, decision_eval as de, feature_eval as fe, signal_level as sl


def values(M, d):
    """Relative distance of each capture to its true class."""
    F, R = bw.matrix(d, M.cols), []
    for (l, k), i in d.groupby(["label", "id"]).indices.items():
        ok = sl.valid_windows(F[i])
        if ok.sum() >= sl.MIN_VALID and l in M.classes_: R.append((l, M.g.check(F[i][ok], l)["distance"]))
    return pd.DataFrame(R, columns=["label", "value"])


def main():
    out = bw.EXP / "distance_unit"; out.mkdir(exist_ok=True); S = fe.real_signals().set_index("sid"); W = bw.real_obw(de.windows(), "real").assign(true_=lambda q: q.sid.map(S.label)); O, C = c2.outside_signals(), c2.captures("V2c"); A, L = [], []
    for v in ("V0", "V1", "V2a", "V2b", "V2c"):
        for s in c.SEEDS:
            M = bw.fit(c.SETS[v], "A", s); q = values(M, C); lim = q.groupby("label").value.quantile(.95); old = dict(zip(M.g.classes, M.g.thr))
            L += [dict(version=v, seed=s, label=k, limit=old[k], captures_limit=lim.get(k, np.nan), captures_refused=100 * (x.value > old[k]).mean(), n=len(x)) for k, x in q.groupby("label")]
            for rule in ("as is", "captures", "none"):
                N = copy.copy(M); N.g = copy.copy(M.g)
                if rule != "as is": N.g.thr = np.array([np.inf if rule == "none" else max(lim.get(k, np.nan), 0) for k in M.g.classes])
                for name, T, key, lab in (("real", W, "sid", "true_"), ("outside", O, "sid", "kind")): A.append(c2.answers(N, T, key, lab).assign(version=v, seed=s, rule_set=rule, where=name))
        print(v, flush=True)
    A, L = pd.concat(A, ignore_index=True), pd.DataFrame(L); joblib.dump(A, out / "answers.pkl"); L.to_csv(out / "limits.csv", index=False)
    pd.set_option("display.width", 220); print(L.groupby(["label", "version"])[["limit", "captures_limit", "captures_refused"]].mean().unstack().round(2).to_string())
    bad = A.outcome.isin(["wrong", "wrong family"]); R = A[A["where"] == "real"]; X = A[A["where"] == "outside"]; key = ["version", "rule_set"]; T = {}
    for k in ("WBFM", "OOK", "GFSK", "Noise"): T[f"real {k} right"] = (R[R.true == k].outcome == "right").groupby([R.version, R.rule_set]).sum() / 3
    T["real, wrong names"] = bad[R.index].groupby([R.version, R.rule_set]).sum() / 3
    K = X[~X.true.isin(c2.REFUSE)]; T["other software right %"] = 100 * (K.outcome == "right").groupby([K.version, K.rule_set]).mean(); T["... wrong %"] = 100 * bad[K.index].groupby([K.version, K.rule_set]).mean()
    U = X[X.true.isin(c2.REFUSE)]; T["unsupported named %"] = 100 * (~U.final.isin(["Unknown", "Noise"]) & ~U.final.str.endswith("family")).groupby([U.version, U.rule_set]).mean()
    T = pd.DataFrame(T).round(1); T.to_csv(out / "summary.csv"); print(T.to_string())


if __name__ == "__main__":
    main()
