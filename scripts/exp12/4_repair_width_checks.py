"""One-off, 2026-12-27: B's distance checks had been fitted on airtime instead of the width (see bandwidth_eval.in_airtime). Models kept, checks refitted; files saved under the module's name."""
import __main__, joblib, tayf
from tayf.ml import bandwidth_eval as b, compare_v1 as c
__main__.Wide = b.Wide
for v in ("V0", "V1"):
    d = b.data23(c.SETS[v]); d = d[d.split != "test"]
    for a in "AB":

        for s in c.SEEDS:
            p = b.OUT / "models" / f"{c.SETS[v].name}_{a}_seed{s}.joblib"; M = joblib.load(p); joblib.dump(b.Wide(M.m, b.guard_for(d, list(M.classes_), M.cols) if s == 0 else G, M.cols), p); G = joblib.load(p).g
    (b.OUT / "tables" / f"{v}.pkl").unlink(missing_ok=True); print(v, "done")
