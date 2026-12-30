"""Steps 2 to 4 on the tables of tayf.ml.candidate: V2d (carrier floor), the Inspector's width, the FSK-family rule, 22 against 25 features, and V2e (with TorchSig).

    python scripts/exp13/3_steps_2_to_4.py V2d        # or V2e; one file per model, finished ones are skipped
    python scripts/exp13/3_steps_2_to_4.py report"""
import sys, joblib, numpy as np, pandas as pd, tayf
from concurrent.futures import ProcessPoolExecutor
from tayf.ml import candidate as k, compare_v1 as c
OUT = k.OUT / "steps"; OUT.mkdir(parents=True, exist_ok=True); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
BASE = dict(limits="signals", rule="obw_m", chirp=True); INS = {**BASE, "rule": "obw"}; SIB = {**INS, "siblings": True}
VARIANTS = {"base": BASE, "inspector width": INS, "inspector width + family": SIB, "old limits": {**INS, "limits": "recipe"}, "model alone": dict(limits="none")}


def one(a):
    k.fe.THREADS = 5; v, n, s = a; p = OUT / f"{v}_{n}_{s}.pkl"
    if p.exists(): return
    d, R, O, C = (pd.read_csv(k.TAB / f"{t}.csv") for t in (f"train_{v}", "real", "outside", "captures")); J = k.Judge(d[d.split != "test"], k.F22 if n == 22 else k.F25, s); even = C.group.str[-3:].astype(int) % 2 == 0
    info = J.calibrate(J.ready(C[even])); q = {"real": J.ready(R), "outside": J.ready(O), "own": J.ready(C[~even])}; A = {w: pd.concat([J.answers(z, **o, keep=("source", "snr", "obw", "h") if w == "outside" else ()).assign(variant=f"{v} {n} {x}", seed=s) for x, o in VARIANTS.items()]) for w, z in q.items()}
    joblib.dump(dict(A=A, info=info, limits=dict(zip(J.classes, J.limits)), recipe=dict(zip(J.classes, J.recipe_limits)), judge=J), p); print(v, n, s, flush=True)


def load(names):
    D = [joblib.load(OUT / f"{v}_{n}_{s}.pkl") for v, n in names for s in c.SEEDS]; return *(pd.concat([x["A"][w] for x in D], ignore_index=True) for w in ("real", "outside", "own")), D


def report():
    names = [(v, n) for v in ("V2d", "V2e") for n in (22, 25) if all((OUT / f"{v}_{n}_{s}.pkl").exists() for s in c.SEEDS)]; R, O, Q, _ = load(names); r1, o1, q1, _ = joblib.load(k.OUT / "step1" / "answers.pkl"); b = "V2c limits+rule+chirp"; keep = lambda t: t[t.variant.isin([b, "V0 app"])]
    R, O, Q = (pd.concat([keep(x), y], ignore_index=True) for x, y in ((r1, R), (o1, O), (q1, Q)))
    if "source" in O: src = O.id.str[:2].map({"gr": "GNU Radio", "ts": "TorchSig"}); O["source"] = src
    T = k.summary(R, O); T["own right %"] = 100 * (Q.outcome == "right").groupby(Q.variant).mean(); T["own wrong %"] = 100 * Q.outcome.isin(k.BAD).groupby(Q.variant).mean(); G = k.summary(R, O[O.source == "GNU Radio"])[["other right %", "+ family %", "other wrong %", "unsupported named %"]].add_prefix("GNU "); T = T.join(G).round(1); T.to_csv(OUT / "summary.csv"); print(T.T.to_string())
    P = [(b, "V2d 22 base", ("AM",)), ("V2d 22 base", "V2d 22 inspector width", ("NBFM",)), ("V2d 22 inspector width", "V2d 22 inspector width + family", ("GFSK", "GMSK"))]; have = set(R.variant)
    for v in ("V2d", "V2e"):
        for x in ("inspector width", "inspector width + family"): P.append((f"{v} 22 {x}", f"{v} 25 {x}", ()))
    V = [k.verdict(R, O, o, n, target=t) for o, n, t in P if n in have]; g = O[O.source == "GNU Radio"]
    for n in (22, 25):
        for x in ("inspector width", "inspector width + family"):
            if f"V2e {n} {x}" in have: V.append({**k.verdict(R, g, f"V2d {n} {x}", f"V2e {n} {x}", target=("AM", "GFSK")), "judged on": "GNU Radio + real"})
    V = pd.DataFrame(V); V.to_csv(OUT / "verdict.csv", index=False); print(V.to_string())
    for name, t in (("other software", O), ("GNU Radio only", g), ("own", Q)): z = (100 * (t.outcome == "right").groupby([t.true, t.variant]).mean()).unstack().round(0); z.to_csv(OUT / f"classes_{name.replace(' ', '_')}.csv"); print(name); print(z.T.to_string())


if __name__ == "__main__":
    if sys.argv[1] == "report": report()
    else:
        with ProcessPoolExecutor(3) as ex: list(ex.map(one, [(sys.argv[1], n, s) for n in (22, 25) for s in c.SEEDS]))
