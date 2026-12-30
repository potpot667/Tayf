"""Step 1: the decision repairs one after the other, on the stored V0 and V2c training windows (22 features). Tables of notebook 12, nothing cut again."""
import json, joblib, numpy as np, pandas as pd, tayf
from concurrent.futures import ProcessPoolExecutor
from tayf.ml import bandwidth_eval as bw, candidate as k, compare_v1 as c, compare_v2 as c2, decision_eval as de, feature_eval as fe
OUT = k.OUT / "step1"; OUT.mkdir(parents=True, exist_ok=True); pd.set_option("display.width", 250)


def inputs():
    S = fe.real_signals().set_index("sid"); W = bw.real_obw(de.windows(), "real").rename(columns={"sid": "id"}); W = W.assign(true=W.id.map(S.label), chirp=False)
    X = pd.read_csv(bw.EXP / "chirp" / "answers.csv"); X = X[X.set.isin(["GNU Radio", "TorchSig"])]; ch = {("gr" if s == "GNU Radio" else "ts") + "-" + i.rsplit("-", 1)[1]: f for s, i, f in zip(X.set, X.id, X.found)}
    O = c2.outside_signals().rename(columns={"sid": "id", "kind": "true", "obw_app": "obw"}); O["chirp"] = O.id.map(ch).fillna(False).astype(bool)
    C = c2.captures("V2c").rename(columns={"label": "true", "obw_app": "obw"}); C = C.loc[:, ~C.columns.duplicated()]; C["chirp"] = False; g = C.group.str[-3:].astype(int) % 2
    return W, O, C[g == 0], C[g == 1]


def one(a):
    """One trained model with one distance check: all its decision variants. Finished ones are skipped."""
    v, s, name = a; p = OUT / f"{v}_{s}_{name or 'plain'}.pkl"
    if p.exists(): return
    old = joblib.load(bw.OUT / "models" / f"{c.SETS[v].name}_A_seed{s}.joblib"); assert list(old.cols) == list(k.F22); W, O, E, H = inputs(); d = bw.data23(c.SETS[v]); d = d[d.split != "test"]; J = k.Judge(d, k.F22, s, [*k.F22, bw.BW] if name else None, model=old.m)
    L = dict(version=v, seed=s, check=name, **J.calibrate(J.ready(E)), limits=dict(zip(J.classes, J.limits.round(3))), recipe=dict(zip(J.classes, J.recipe_limits.round(3))))
    if not name: assert np.allclose(old.g.thr, J.recipe_limits, atol=1e-6), "check differs from production's recipe"
    variants = {"app": {}, "limits": dict(limits="signals"), "limits+rule": dict(limits="signals", rule="obw_m"), "limits+rule+chirp": dict(limits="signals", rule="obw_m", chirp=True)} if not name else {"limits+width+rule+chirp": dict(limits="signals", rule="obw_m", chirp=True)}
    A = []
    for t in (W, O, H): q = J.ready(t); A.append(pd.concat([J.answers(q, **o).assign(variant=f"{v} {n}", seed=s) for n, o in variants.items()]))
    joblib.dump((*A, L), p); print(v, s, name, flush=True)


if __name__ == "__main__":
    JOBS = [(v, s, n) for v in ("V0", "V2c") for s in c.SEEDS for n in ("", "+width")]
    with ProcessPoolExecutor(3) as ex: list(ex.map(one, JOBS))
    D = [joblib.load(OUT / f"{v}_{s}_{n or 'plain'}.pkl") for v, s, n in JOBS]; L = [x[3] for x in D]
    R, X, Q = (pd.concat([x[i] for x in D], ignore_index=True) for i in range(3)); joblib.dump((R, X, Q, L), OUT / "answers.pkl"); T = k.summary(R, X); T["own right %"] = 100 * (Q.outcome == "right").groupby(Q.variant).mean(); T["own wrong %"] = 100 * Q.outcome.isin(k.BAD).groupby(Q.variant).mean(); T = T.round(1); T.to_csv(OUT / "summary.csv"); print(T.T.to_string())
    V = pd.DataFrame([k.verdict(R, X, *p) for p in (("V0 app", "V0 limits+rule+chirp"), ("V0 app", "V2c limits+rule+chirp"), ("V2c app", "V2c limits+rule+chirp"), ("V2c limits+rule+chirp", "V2c limits+width+rule+chirp"))]); V.to_csv(OUT / "verdict.csv", index=False); print(V.to_string())
