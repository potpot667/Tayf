"""Notebook 14, step 6: a PSK / QAM name must be backed by the spectral line its phases leave, else "PSK/QAM family". python 3_phase_rule.py [XGBoost|control|cnn|lstm|hybrid]"""
import sys, importlib; sys.path.insert(0, "scripts/exp14")
import joblib, numpy as np, pandas as pd, tayf
from tayf.ml import candidate as k, compare_v1 as c
s2 = importlib.import_module("2_compare"); LINE = {"QPSK": "c40_line", "16QAM": "c40_line", "BPSK": "c20_line"}


def medians(t): u = t[t[k.SNR] >= 6]; return u.groupby("id")[["c20_line", "c40_line"]].median()


def limits(C):
    """5th percentile over whole simulated signals of each class, even groups, at least 3 usable windows."""
    e = C[(C.group.str[-3:].astype(int) % 2 == 0) & (C[k.SNR] >= 6)]; n = e.groupby("id").id.transform("size"); e = e[n >= 3]; return {l: float(e[e.true == l].groupby("id")[f].median().quantile(.05)) for l, f in LINE.items()}


def apply(A, M, L, name):
    v = A.id.map(M.c40_line).where(A.final != "BPSK", A.id.map(M.c20_line)); bad = A.final.isin(LINE) & (A.status == "identified") & (v < A.final.map(L)); B = A.copy(); B.loc[bad, ["final", "status"]] = ["PSK/QAM family", "family"]
    B["outcome"] = [o if not b else k.de.outcome("PSK/QAM family", "family", t if t in s2.CL else "stranger") for o, b, t in zip(A.outcome, bad, A.true)]; return B.assign(variant=name)


if __name__ == "__main__":
    base = sys.argv[1] if len(sys.argv) > 1 else "XGBoost"; S = s2.tables(); L = limits(S["captures"]); print("limits", {a: round(b, 3) for a, b in L.items()}); M = {n: medians(t) for n, t in S.items()}; Q = {n: [] for n in S}
    if (s2.OUT / "answers.pkl").exists(): R, O, C = (t[t.variant == base] for t in joblib.load(s2.OUT / "answers.pkl"))
    else: D = [joblib.load(s2.STEPS / f"V2e_25_{s}.pkl")["A"] for s in c.SEEDS]; R, O, C = (pd.concat([x[w] for x in D]).query("variant == 'V2e 25 inspector width'").assign(variant=base) for w in ("real", "outside", "own"))
    A = [pd.concat([t, apply(t, M[n], L, base + " + phase rule")], ignore_index=True) for t, n in ((R, "real"), (O, "outside"), (C, "captures"))]; G = A[1][A[1].id.str.startswith("gr")]
    print(k.summary(A[0], G).T.to_string()); print((100 * (G.outcome == "right").groupby([G.true, G.variant]).mean()).unstack().round(0).T.to_string()); d = k.verdict(A[0], G, base, base + " + phase rule"); p8 = k.summary(A[0], G)["8PSK"]; print(d); print("kept:", p8.iloc[0] - p8.iloc[1] >= 20 and d["right"] >= -2 and "lost 0" in d["real"], "8PSK", p8.to_dict())
    m = M["outside"].join(S["outside"].drop_duplicates("id").set_index("id")[["true"]]); m = m[m.index.str.startswith("gr") & m.true.isin([*LINE, "8PSK"])]; print(m.groupby("true").quantile([.05, .25, .5, .75, .95]).unstack().round(3).to_string()); joblib.dump(L, s2.OUT / "phase_limits.pkl")
