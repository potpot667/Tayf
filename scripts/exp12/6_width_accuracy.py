"""Measured width against the true one: median of a signal's usable windows, and the Inspector's own number. Other software's signals, then V2 captures if built (with and without a neighbour)."""
import json, numpy as np, pandas as pd, tayf
from tayf.ml import compare_v2 as c2, bandwidth_eval as bw
pd.set_option("display.width", 200); O = c2.outside_signals(); O = O[O.snr_est_db >= 6]; T = [O.assign(where=O.source, id=O.sid, neighbour="none")[["where", "id", "kind", "snr", "obw_true", "obw_app", "obw_m", "neighbour"]]]
for v in ("V2b", "V2c"):
    p = bw.EXP / v
    if not (p / "features.csv").exists(): p = bw.EXP / f"pilot_{v}"
    if not (p / "val_windows.csv").exists(): continue
    d = pd.read_csv(p / "val_windows.csv"); d = d[(d.snr_est_db >= 6) & (d.label != "Noise")]; I = {m["id"]: m.get("receiver", {}).get("neighbour_db") for m in map(json.loads, open(p / "index.jsonl", encoding="utf-8"))}
    n = d.id.map(I); T.append(d.assign(where=v, kind=d.label, snr=d.snr_db, neighbour=np.where(n.isna(), "none", np.where(n < -10, "weak (< -10 dB)", "strong (> -10 dB)")))[["where", "id", "kind", "snr", "obw_true", "obw_app", "obw_m", "neighbour"]])
S = pd.concat(T).groupby(["where", "id", "kind", "neighbour"]).median().reset_index(); S["window"], S["inspector"] = S.obw_m / S.obw_true, S.obw_app / S.obw_true; S["band"] = pd.cut(S.snr, [-10, 6, 12, 20, 30, 60], labels=["<6", "6-12", "12-20", "20-30", ">30"]); S.to_csv(bw.OUT / "width_accuracy.csv", index=False)
f = lambda q: pd.Series({"n": len(q), **{f"{w} {k}": g(q[w]) for w in ("window", "inspector") for k, g in (("median", np.median), ("within 20 %", lambda x: 100 * np.mean(np.abs(x - 1) <= .2)), ("off by > x2", lambda x: 100 * np.mean((x > 2) | (x < .5))))}})
for by in ("kind", "band", "neighbour"): print(S.groupby(["where", by], observed=True)[["window", "inspector"]].apply(f).round(2).to_string(), "\n")
