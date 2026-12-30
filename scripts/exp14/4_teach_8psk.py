"""Notebook 14, step 6: 8PSK as a 13th class. `data` makes its windows (TorchSig transmissions, our air, the app's cut), `run` trains XGBoost and compares."""
import sys, time, importlib; sys.path.insert(0, "scripts/exp14")
import joblib, numpy as np, pandas as pd, tayf
from tayf.ml import candidate as k, compare_v1 as c, feature_eval as fe, labels, neural_data as nd
s2 = importlib.import_module("2_compare"); d, L = k.d, "8PSK"; CSV = nd.OUT / "8psk.csv"
labels.MOD_FAMILIES = {**labels.MOD_FAMILIES, "PSK/QAM": (*labels.MOD_FAMILIES["PSK/QAM"], L)}      # in this process only; production keeps its list
_draws = d.v0_draws


def job(i):
    """candidate._mixed_job with one TorchSig transmission per example; validation captures give every window."""
    val = d.split_of(d.group_of(L, i)) == "val"; make = k.wf.make; d.v0_draws = lambda l, j: _draws("QPSK" if l == L else l, j)      # strength and receiver draws: QPSK's
    d.wf.make = lambda l, s: k.torchsig_transmission(L, 2 * i) if l == L and s == k.wf.seed_of(L, i) else make(l, s)
    try:
        for extra in range(0, 36, 3):
            q = d.capture("V2c", L, i, extra); x = (q["raw"][:, 0].astype(np.float32) + 1j * q["raw"][:, 1].astype(np.float32)) / 128; r = k.app(x - x.mean(), q["fs"], q["asked_hz"], q["width"])
            if not r["found"]: continue
            F = k.rows(r); ok = [z for z in F if z[3 + k.lab.ALL_NAMES.index(k.SNR)] >= 6]; tag = [f"ts-{L}-{i:05d}", L, d.group_of(L, i), "val" if val else "train", q["receiver"]["snr_db"], *(r[a] for a in k.INFO)]
            if val: return [[*tag, *z] for z in F]
            if ok: return [[*tag, *ok[int(np.random.default_rng([d._seed(0, L, i), 6]).integers(len(ok)))]]]
    finally: d.wf.make, d.v0_draws = make, _draws
    return []


def data():
    t = time.time(); J = [i for i in range(2000) if d.split_of(d.group_of(L, i)) != "test"]; r = sum(fe.pmap(job, J, 12, 4), []); T = pd.DataFrame(r, columns=["id", "label", "group", "split", "snr_db", *k.INFO, *k.WIN]); T.to_csv(CSV, index=False); print(T.groupby("split").id.agg(["size", "nunique"]), f"{time.time() - t:.0f} s")


def one(s):
    p = nd.OUT / f"psk13_{s}.pkl"
    if p.exists(): return
    fe.THREADS = 5; T = pd.read_csv(CSV); S = s2.tables(); B = pd.read_csv(k.TAB / "train_V2e.csv"); J = k.Judge(pd.concat([B[B.split != "test"], T], ignore_index=True), k.F25, s); V = T[T.split == "val"].rename(columns={"label": "true"}).assign(chirp=False); C = pd.concat([S["captures"], V], ignore_index=True); e = C.group.str[-3:].astype(int) % 2 == 0
    info = J.calibrate(J.ready(C[e])); A = {n: J.answers(J.ready(t), **s2.OPT).assign(variant="13 classes", seed=s) for n, t in (("real", S["real"]), ("outside", S["outside"]), ("own", C[~e]))}; joblib.dump(dict(A=A, info=info, judge=J), p); print(s, flush=True)


def run():
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as ex: list(ex.map(one, c.SEEDS))
    base = [joblib.load(s2.STEPS / f"V2e_25_{s}.pkl")["A"] for s in c.SEEDS]; new = [joblib.load(nd.OUT / f"psk13_{s}.pkl")["A"] for s in c.SEEDS]
    R, O, Q = (pd.concat([*(x[w].query("variant == 'V2e 25 inspector width'").assign(variant="12 classes") for x in base), *(x[w] for x in new)], ignore_index=True) for w in ("real", "outside", "own")); G = O[O.id.str.startswith("gr")]; T = k.summary(R, G); g = G[G.true == L]; wrongly = 100 * ((g.status == "identified") & ~g.final.isin([L, "Noise"])).groupby(g.variant).mean()
    known = G[~G.true.isin(k.c2.REFUSE)]; T["8PSK right %"] = 100 * (g.final == L).groupby(g.variant).mean(); T["8PSK given another name %"] = wrongly; T["others called 8PSK %"] = 100 * (known.final == L).groupby(known.variant).mean(); T["own right %"] = 100 * (Q[Q.true != L].outcome == "right").groupby(Q.variant).mean(); T = T.round(1); T.to_csv(nd.OUT / "psk13_summary.csv"); print(T.T.to_string())
    a, b = T.loc["12 classes"], T.loc["13 classes"]; v = k.verdict(R, G, "12 classes", "13 classes"); t = ["lost 0" in v["real"] and v["real"].endswith("[]"), a["8PSK given another name %"] - b["8PSK given another name %"] >= 20, b["other right %"] - a["other right %"] >= -2 and b["other wrong %"] - a["other wrong %"] <= 1, all(b[x] - a[x] <= 2 for x in ("AM-SSB", "CSS"))]; print(v["real"], "tests", t, "KEPT" if all(t) else "NOT KEPT")
    print((100 * (G.outcome == "right").groupby([G.true, G.variant]).mean()).unstack().round(0).T.to_string()); print((100 * G.groupby(["variant", "true"]).final.value_counts(normalize=True)).round(0)[lambda z: z >= 3].loc["13 classes"].loc[["8PSK", "QPSK", "16QAM", "AM-SSB"]].to_string())


if __name__ == "__main__": globals()[sys.argv[1]]()
