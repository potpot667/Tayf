"""Notebook 14, step 5: labels for the networks (prepare), XGBoost on the same windows (control), and the comparison (report). tayf Python."""
import sys, joblib, numpy as np, pandas as pd, tayf
from tayf.ml import candidate as k, compare_v1 as c, feature_eval as fe, neural_data as nd
OUT, STEPS = nd.OUT, k.OUT / "steps"; CL = sorted(k.d.CLASSES); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
OPT = dict(limits="signals", rule="obw", chirp=True)
train_table = lambda: pd.concat([pd.read_csv(nd.IQ / f"train_{l}.csv") for l in CL], ignore_index=True)
tables = lambda: {n: pd.read_csv(k.TAB / f"{n}.csv") for n in ("real", "outside", "captures")}


def prepare():
    T = train_table(); X = np.concatenate([np.load(nd.IQ / f"train_{l}.npy") for l in CL]); assert len(T) == len(X); np.save(nd.IQ / "train_all.npy", X); one = 1 / T.groupby("id").id.transform("size"); cw = 1 / one.groupby(T.label).transform("sum"); w = one * cw; assert (T.id != T.id.shift()).sum() == T.id.nunique(); F = T[k.F25].to_numpy(np.float64); mu, sd = np.average(F, 0, w), F.std(0) + 1e-9; z = lambda t: np.clip((t[k.F25].to_numpy(np.float64) - mu) / sd, -6, 6).astype(np.float32); S = tables(); C = S["captures"]; even = (C.group.str[-3:].astype(int) % 2 == 0) & (C[k.SNR] >= 6)
    np.savez(OUT / "labels.npz", y=np.searchsorted(CL, T.label), w=(cw / cw.mean()).to_numpy(np.float32), gid=(T.id != T.id.shift()).cumsum().to_numpy(), F=z(T), val=np.flatnonzero(even), val_y=np.searchsorted(CL, C.true[even]), **{f"F_{n}": z(t) for n, t in S.items()}); print(T.groupby("label").agg(windows=("id", "size"), transmissions=("id", "nunique")).T.to_string())
    for n, t in S.items():                                                      # stored windows and tables are the same thing
        a = np.load(nd.IQ / f"{n}.npy", mmap_mode="r"); i = np.linspace(0, len(t) - 1, 12).astype(int); f = np.stack([k.lab.features_all(a[j, :, 0].astype(np.float32) + 1j * a[j, :, 1].astype(np.float32), t.fs_hz[j]) for j in i]); print(n, "largest difference to the table", np.nanmax(np.abs(f - t.loc[i, k.lab.ALL_NAMES].to_numpy(float)) / (1 + np.abs(f))))


def control():
    T = train_table()
    for s in c.SEEDS:
        p = OUT / f"control_{s}.joblib"
        if not p.exists(): fe.THREADS = 8; joblib.dump(fe.fit(T, k.F25, s), p)


def report(names=("control", "cnn", "lstm", "hybrid")):
    S = tables(); g = S["captures"].group.str[-3:].astype(int) % 2 == 1; A = {n: [] for n in S}; acc = []
    for s in c.SEEDS:
        J = joblib.load(STEPS / f"V2e_25_{s}.pkl")["judge"]; assert [str(x) for x in J.classes] == CL; Q = {n: J.ready(t) for n, t in S.items()}
        for v in ("XGBoost", *names):
            for n, q in Q.items():
                P = q["P"] if v == "XGBoost" else joblib.load(OUT / f"control_{s}.joblib").predict_proba(S[n][k.F25].to_numpy(np.float32)) if v == "control" else np.load(OUT / "nets" / f"{v}_{s}.npz")[n]; r = J.answers({**q, "P": P}, **OPT).assign(variant=v, seed=s); A[n].append(r)
                if n != "real": t = S[n]; o = q["ok"] & (g if n == "captures" else t.id.str.startswith("gr") & ~t.true.isin(k.c2.REFUSE)).to_numpy(); acc.append([v, s, n, 100 * pd.Series(np.array(CL)[P[o].argmax(1)] == t.true[o].to_numpy()).groupby(t.true[o].to_numpy()).mean().mean()])
    R, O, Q = (pd.concat(A[n], ignore_index=True) for n in ("real", "outside", "captures")); Q = Q[Q.id.isin(set(S["captures"].id[g]))]; G = O[O.id.str.startswith("gr")]; joblib.dump((R, O, Q), OUT / "answers.pkl"); T = k.summary(R, G); T["own right %"] = 100 * (Q.outcome == "right").groupby(Q.variant).mean(); T["own wrong %"] = 100 * Q.outcome.isin(k.BAD).groupby(Q.variant).mean()
    a = pd.DataFrame(acc, columns=["variant", "seed", "set", "acc"]).groupby(["variant", "set"]).acc.mean().unstack(); T["single windows, own %"], T["single windows, GNU %"] = a.captures, a.outside; T = T.round(1); T.to_csv(OUT / "summary.csv"); print(T.T.to_string())
    z = (100 * (G.outcome == "right").groupby([G.true, G.variant]).mean()).unstack().round(0); z.to_csv(OUT / "classes.csv"); print(z.T.to_string()); V = []
    for v in names:
        d = k.verdict(R, G, "XGBoost", v); lost = int(d["real"].split("lost ")[1].split(",")[0]); t = [lost == 0 and d["real"].endswith("[]"), d["right"] >= (1 if v == "control" else 3), d["wrong"] <= 1, d["named"] <= 2]; V.append({**d, "passed": "".join("Y" if x else "n" for x in t), "kept": all(t)})
    V = pd.DataFrame(V); V.to_csv(OUT / "verdict.csv", index=False); print(V.to_string())
    b = R[R.outcome.isin(k.BAD)]; print(b.groupby(["variant", "seed"]).apply(lambda q: ", ".join(q.id + ":" + q.true + "->" + q.final)).to_string())


if __name__ == "__main__": globals()[sys.argv[1]]()
