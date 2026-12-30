"""The main versions against V0 as it is in the app and against V2c with repaired decisions (the four rules), and what 8PSK is called."""
import importlib, sys; sys.path.insert(0, "scripts/exp13")
import joblib, pandas as pd, tayf
from tayf.ml import candidate as k
s = importlib.import_module("3_steps_2_to_4"); R, O, Q, _ = s.load([(v, n) for v in ("V2d", "V2e") for n in (22, 25)]); r1, o1, _, _ = joblib.load(k.OUT / "step1" / "answers.pkl"); B = "V2c limits+rule+chirp"; f = lambda t: t[t.variant.isin(["V0 app", B])]
R, O = pd.concat([f(r1), R], ignore_index=True), pd.concat([f(o1), O], ignore_index=True); N = [f"{v} {n} inspector width" for v in ("V2d", "V2e") for n in (22, 25)]; g = O[O.id.str.startswith("gr")]
V = pd.DataFrame([{**k.verdict(R, t, a, b), "software": n} for n, t in (("both", O), ("GNU Radio", g)) for a in ("V0 app", B) for b in N]); V.to_csv(s.OUT / "against_v0.csv", index=False); print(V.to_string())
x = O[O.variant.isin(["V0 app", *N]) & (O.true == "8PSK")]; print((100 * x.groupby("variant").final.value_counts(normalize=True)).round(0)[lambda z: z >= 4].to_string())
x = O[O.variant.isin(N) & O.true.isin(["GFSK", "GMSK"]) & O.id.str.startswith("gr")]; print((100 * x.groupby(["variant", "true"]).final.value_counts(normalize=True)).round(0)[lambda z: z >= 7].to_string())
m = R.groupby(["variant", "id"]).agg(o=("outcome", k.c.majority), true=("true", "first"), session=("id", "first")).reset_index(); S = k.fe.real_signals().set_index("sid").session; m["dec"] = m.id.map(S).str.contains("12-2026")
x = m[(m.true == "WBFM") & m.variant.isin(["V0 app", B, *N])]; print((x.o == "right").groupby([x.variant, x.dec]).sum().unstack().to_string())
