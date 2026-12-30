"""How much of the real signals' feature values lies inside a version's 1-99 % range (same class, usable windows). Pilots, or full sets once they exist."""
import pandas as pd, tayf
from tayf.ml import decision_eval as de, feature_eval as fe, dataset_v2 as d, compare_v1 as c
from tayf.ml.train import CLASSIFIER_FEATURES as CF
W = de.windows(); W["kind"] = W.sid.map(fe.real_signals().set_index("sid").label); R = []
for v in ("V0", "V1", "V2a", "V2b", "V2c"):
    p = c.SETS[v] if v in c.SETS else d.EXP / v; kind = "full"
    if not (p / "features.csv").exists(): p, kind = d.EXP / f"pilot_{v}", "pilot"
    D = pd.read_csv(p / "features.csv")
    for k in ("WBFM", "OOK", "GFSK"):
        t, w = D[(D.label == k) & (D.snr_est_db >= 6)][CF], W[(W.kind == k) & (W.snr_est_db >= 6)][CF]; q = (w >= t.quantile(.01)) & (w <= t.quantile(.99)); m = 100 * q.mean()
        R.append(dict(version=v, data=kind, kind=k, examples=len(t), covered=round(m.mean(), 1), least=", ".join(f"{a} {b:.0f}" for a, b in m.nsmallest(4).items())))
R = pd.DataFrame(R); R.to_csv(d.EXP / "real_coverage.csv", index=False); print(R.sort_values(["kind", "version"]).to_string(index=False))
