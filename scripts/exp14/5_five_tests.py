"""Notebook 14, step 6: the five tests of notebook 10 for the final version against V0. `features` once, then `run`."""
import sys, importlib; sys.path.insert(0, "scripts/exp14")
import joblib, numpy as np, pandas as pd, tayf
from sklearn.metrics import f1_score
from tayf.ml import candidate as k, compare_v1 as c, feature_eval as fe, neural_data as nd
m4 = importlib.import_module("4_teach_8psk"); s2 = m4.s2; P = nd.OUT / "refusal_windows.csv"; DD = c.ML_DIR / "dataset_design"


def f(a): return k.lab.features_all(np.asarray(a[0]).astype(np.complex64), a[1])


def features():
    O = c.outside(); X = []
    for folder in (DD, c.OUT):                                                  # the order of compare_v1.outside
        for g, n in (("gr", "GNU Radio"), ("ts", "TorchSig")): z = np.load(folder / f"{g}.npz"); X.append((folder.name, n, z["label"], z["x"], z["sample_rate_hz"]))
    R = [];
    for folder, n, lab, x, fs in X: F = np.array(fe.pmap(f, list(zip(x, fs)), 5, 16)); R.append(pd.DataFrame(F, columns=k.lab.ALL_NAMES).assign(source=n, native=lab, folder=folder))
    T = pd.concat(R, ignore_index=True); T["kind"] = T.native.str.split("@").str[0].replace({"AM-DSB": "AM"}) ; a = T[k.F22].to_numpy(float); b = O[k.F22].to_numpy(float); print(len(T), len(O), "same kinds", (T.kind.to_numpy() == O.kind.to_numpy()).all(), "largest relative difference", np.nanmax(np.abs(a - b) / (1 + np.abs(b)))); T.to_csv(P, index=False)


def run():
    T = pd.read_csv(P); T = T[T[k.SNR] >= 6].reset_index(drop=True); M = []
    for v in ("V0", "final"):
        for s in c.SEEDS:
            if v == "V0": w0 = joblib.load(k.bw.OUT / "models" / f"synthetic_v1_A_seed{s}.joblib"); m = w0.m; O = c.outside(); O = O[O[k.SNR] >= 6]; g = w0.g; top, ok = c.named(m, g, O[c.FEATURE_NAMES].to_numpy(np.float32)); kind, src = O.kind.to_numpy(), O.source.to_numpy()
            else:
                J = joblib.load(nd.OUT / f"psk13_{s}.pkl")["judge"]; q = J.ready(T.assign(id=T.index)); J.g.thr = J.limits; top, ok = J.classes[q["P"].argmax(1)], q["P"].max(1) >= .6; kind, src = T.kind.to_numpy(), T.source.to_numpy()
                for i in np.flatnonzero(ok): ok[i] = J.g.check(q["D"][i:i + 1], top[i])["ok"]
            for w in ("both", "GNU Radio"):
                u = (src == w) | (w == "both"); r = np.isin(kind, c.RECIPE) & u; bad = lambda x: 100 * (ok & (top != x) & (kind == x) & u).sum() / ((kind == x) & u).sum(); any_ = lambda x: 100 * (ok & (kind == x) & u).sum() / ((kind == x) & u).sum(); X = [x for x in c.REFUSE if ((kind == x) & u).any()]
                M.append(dict(version=v, seed=s, software=w, recipe=100 * f1_score(kind[r], top[r], average="macro", labels=c.RECIPE), wrong_name=np.mean([bad(x) for x in X]), any_name=np.mean([any_(x) for x in X]), **{f"wrong {x}": bad(x) for x in X}))
    M = pd.DataFrame(M).groupby(["software", "version"]).mean().drop(columns="seed").round(1); print(M.T.to_string()); a, b = M.loc[("both", "V0")], M.loc[("both", "final")]
    r1, *_ = joblib.load(k.OUT / "step1" / "answers.pkl"); R0 = r1[r1.variant == "V0 app"]; R1 = pd.concat([joblib.load(nd.OUT / f"psk13_{s}.pkl")["A"]["real"] for s in c.SEEDS]); x, y = (t.groupby("id").outcome.agg(c.majority) for t in (R0, R1)); S = fe.real_signals().set_index("sid"); dec = S.session.str[:5].isin(c.DECEMBER).reindex(x.index); oth = (S.label != "WBFM").reindex(x.index); W = lambda t: t.isin(k.BAD)
    won, lost = int(((y == "right") & (x != "right") & dec).sum()), int(((x == "right") & (y != "right") & dec).sum()); new = int((W(y) & ~W(x)).sum())
    V = pd.DataFrame([("December: won - lost", f"{won} - {lost}", won - lost >= 6), ("new wrong names", new, new == 0), ("fob, Bluetooth, noise right", f"{(y[oth] == 'right').sum()} of {oth.sum()}", bool((y[oth] == "right")[x[oth] == "right"].all())), ("recipe test, points", round(b.recipe - a.recipe, 1), b.recipe - a.recipe >= -2), ("Refusal A, wrong names, points", round(b.wrong_name - a.wrong_name, 1), b.wrong_name - a.wrong_name <= 2), ("(old count: any name, points)", round(b.any_name - a.any_name, 1), "")], columns=["test", "result", "passed"]); V.to_csv(nd.OUT / "five_tests.csv", index=False); print(V.to_string())


if __name__ == "__main__": globals()[sys.argv[1]]()
