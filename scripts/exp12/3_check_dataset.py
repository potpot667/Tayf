"""Checks of one V2 dataset (or pilot) before it is trained on:  python scripts/exp12/3_check_dataset.py V2b [--pilot]
   complete, no NaN, groups in one split; strength measured against strength asked for; what the app refused; and the shortcut check: can the class be told from
   the recording's bookkeeping alone (strength, receiver settings, offset, level), which would mean the simulation gives the answer away?"""
import json, sys
import numpy as np, pandas as pd, tayf
from tayf.ml import dataset_v2 as d
from tayf.ml.features import FEATURE_NAMES
v = sys.argv[1]; p = d.EXP / (f"pilot_{v}" if "--pilot" in sys.argv else v); F = pd.read_csv(p / "features.csv"); I = pd.DataFrame([json.loads(l) for l in open(p / "index.jsonl", encoding="utf-8")]); I = I[~I.id.str.endswith("failed")]
print(v, "examples", F.label.value_counts().to_dict(), "| failed", int(pd.read_csv(p / "features.csv").label.isna().sum()), "| NaN", int(F[FEATURE_NAMES].isna().sum().sum()), "| groups in two splits", int((F.groupby("group").split.nunique() > 1).sum()))
q = F[F.label != "Noise"]; print("measured - asked strength (dB), 5/50/95 %:", (q.snr_est_db - q.snr_db).groupby(q.label).quantile([.05, .5, .95]).unstack().round(1).T.to_string())
if "capture" in I:
    c = pd.json_normalize(I.capture); c.index = I.index; I["stronger"], I["ratio"], I["rate"], I["offset"], I["clipped"] = c.stronger_by_db, I.obw_hz / c.true_obw_hz, c.fs_hz, c.offset_hz, c.clipped; I["kbw"] = c.true_obw_hz
    print(I.groupby("label").agg(retried=("stronger", lambda x: (x > 0).mean()), mean_dB=("stronger", "mean"), width_5=("ratio", lambda x: x.quantile(.05)), width_50=("ratio", "median"), width_95=("ratio", lambda x: x.quantile(.95)), usable=("window", lambda x: np.median([k["usable"] for k in x])), clipped=("clipped", lambda x: (x > 1e-3).mean())).round(2).to_string())
    R = pd.json_normalize(I.receiver); R.index = I.index; X = pd.concat([R.drop(columns=["snr_db", "neighbour_hz", "drift_hz", "spur_hz"], errors="ignore").apply(pd.to_numeric, errors="coerce").fillna(-99).astype(float), I[["snr_db"]].astype(float).fillna(-99)], axis=1)
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupKFold, cross_val_score
    k = (I.label != "Noise").to_numpy(); print("bookkeeping columns:", list(X)); m = RandomForestClassifier(200, min_samples_leaf=5, random_state=0, n_jobs=8)
    for name, z in (("11 signal classes", k), ("without WBFM (its band has more neighbours and longer echoes)", k & (I.label != "WBFM").to_numpy())):
        print(f"shortcut check, {name}: {100 * cross_val_score(m, X[z], I.label[z], groups=I.group[z], cv=GroupKFold(5)).mean():.1f} % right, chance {100 / I.label[z].nunique():.1f} %")
