"""Checks of dataset V1 against V0 and our development recordings (notebook 09). Test code only; nothing is trained.

    python -m tayf.ml.dataset_v1_checks <folder>      # v1_pilot or synthetic_v1_1fm: tables in <folder>/checks

The real stations are used in two parts: up to 16 November (the generator's loudness and tone were set with these) and December
(only compared). The limits below were written down before the pilot was judged."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import dataset_v1 as v

LIMITS = dict(spectrum_db=3.0, swing_khz=3.0, quiet_points=5.0, vary_db=1.0, kurtosis=0.5, over_limit=1e-3, fsk_points=5.0, feature_worse_iqr=0.5)
SNR = (20, 30)                                    # windows compared at equal strength: both sides have plenty here
EARLY = ("27-10", "28-10", "12-11", "16-11", "17-11")
SETS = ["real, up to 16 Nov", "real, December"]


def _stations(job):
    kind, k = job
    if kind == "V0":                              # V0's own signal, before channel and receiver
        c = v.synth.GENERATORS["WBFM"](np.random.default_rng(v._seed(0, "WBFM", k))); x, fs, extra = c.x, c.fs, {}
    elif kind == "real":
        from .feature_eval import channel
        x, fs, extra = channel(k[0])[int(k[2] * k[1]):int((k[2] + k[3]) * k[1])], k[1], {}
    else:
        folder, row, fs, n, extra = k
        a = np.load(Path(folder) / "clean" / "clean_WBFM.npy", mmap_mode="r")[row][:n].astype(np.float32); x = a[:, 0] + 1j * a[:, 1]
    m = v.measure(x, fs); sw, b = m.pop("swing"), m.pop("bands")
    return dict(kind=kind, id=str(k[0]) if kind == "real" else str(k if kind == "V0" else k[1]), **extra, **m, **{f"b{int(a)}": q for a, q in zip(v.BANDS, b)}), sw[:60] / 1e3


def stations(folder: Path, n: int = 300) -> tuple[pd.DataFrame, pd.DataFrame]:
    from . import feature_eval as fe
    W = pd.read_csv(fe.OUT / "real_windows.csv"); snr = W[W.n == 4096].groupby("sid").snr_est_db.median()
    M = [json.loads(l) for l in open(folder / "wbfm_index.jsonl", encoding="utf-8")]
    pick = np.unique(np.linspace(0, len(M) - 1, min(n, len(M))).astype(int))
    R = fe.real_signals(); R = R[(R.label == "WBFM") & R.sid.map(snr).ge(24)]
    jobs = [("V1", (str(folder), int(i), M[i]["clean_fs_hz"], M[i]["clean_samples"], {k: M[i]["params"][k] for k in ("programme", "format", "pilot_hz", "rds_hz", "over_limit")})) for i in pick]
    jobs += [("V0", int(i)) for i in range(0, 2000, 2000 // n)]
    piece = float(np.median([v.KEEP / m["clean_fs_hz"] for m in M]))      # real stations in pieces as long as the clean examples, or level changes are not comparable
    jobs += [("real", (r.sid, r.fs, j * piece, piece)) for r in R.itertuples() for j in np.unique(np.linspace(0, max(int(r.n / r.fs / piece) - 1, 0), 8).astype(int))]
    out = fe.pmap(_stations, jobs, 8, 4)
    day = dict(zip(R.sid, R.session.str[:5]))
    name = lambda r: r["kind"] if r["kind"] != "real" else SETS[0] if day[r["id"]] in EARLY else SETS[1]
    S = pd.DataFrame([dict(r, source=name(r)) for r, _ in out])
    Q = pd.DataFrame([dict(source=name(r), id=r["id"], swing=float(x)) for r, sw in out for x in sw])
    return S, Q


def windows(folder: Path) -> pd.DataFrame:
    """The 22 features of V0, V1 and real windows, with the frozen model's answer (used as a measuring instrument)."""
    from . import feature_eval as fe
    from .classify import load_model
    from .train import CLASSIFIER_FEATURES as CF
    f0 = pd.read_csv(v.V0 / "features.csv"); f0 = f0[f0.label == "WBFM"].assign(source="V0")
    f1 = pd.read_csv(folder / "wbfm_features.csv").assign(source="V1")
    r = pd.read_csv(fe.OUT / "real_windows.csv"); r = r[(r.n == 4096) & (r.label == "WBFM")]
    r = r.assign(source=np.where(r.session.str[:5].isin(EARLY), *SETS), id=r.sid)
    d = pd.concat([f0, f1, r])[["source", "id", "snr_db", "snr_est_db", "session", *[c for c in CF if c != "snr_est_db"]]]
    m = load_model(); m = m[0] if isinstance(m, tuple) else m
    d["model says"] = m.classes_[m.predict_proba(d[CF].to_numpy(np.float32)).argmax(1)]
    return d.reset_index(drop=True)


def features(d: pd.DataFrame) -> pd.DataFrame:
    """Per feature: distance of the middle values from the real ones (in real interquartile ranges) and real share inside the 1-99 % range."""
    from .train import CLASSIFIER_FEATURES as CF
    d = d[d.snr_est_db.between(*SNR)]; rows = []
    for real in SETS:
        r = d[d.source == real]
        for c in [c for c in CF if c != "snr_est_db"]:
            iq = max(r[c].quantile(.75) - r[c].quantile(.25), 1e-6)
            for s in ("V0", "V1"):
                a = d[d.source == s][c]; rows.append(dict(real=real, feature=c, source=s, gap=abs(a.median() - r[c].median()) / iq, covered=100 * r[c].between(*a.quantile([.01, .99])).mean()))
    return pd.DataFrame(rows)


def same_draws(folder: Path) -> dict:
    """Everything V1 must share with V0, example by example."""
    old = {m["id"]: m for m in map(json.loads, open(v.V0 / "index.jsonl", encoding="utf-8")) if m["label"] == "WBFM"}
    new = [json.loads(l) for l in open(folder / "wbfm_index.jsonl", encoding="utf-8")]
    P = [(old[m["replaces"]], m) for m in new]; I = ("tilt_db", "linewidth_hz", "spur", "spur_rel_db", "compression", "compression_db")
    return {"examples": len(new), "strength, level, seed, group, split identical": all(a[k] == b[k] for a, b in P for k in ("snr_db", "level_dbfs", "seed", "group", "split", "n", "airtime")),
            "receiver settings identical": all(a["impairments"][k] == b["impairments"][k] for a, b in P for k in I),
            # offsets and bandwidths are stored rounded to 0.1 Hz: the same offset / bandwidth may differ by that much, not more
            "offset / bandwidth identical within the stored rounding": all(abs(a["impairments"]["cfo_hz"] / a["obw_hz"] - b["impairments"]["cfo_hz"] / b["obw_hz"]) <= .055 / a["obw_hz"] + .055 / b["obw_hz"] for a, b in P),
            "largest difference of spur position / rate": max([abs(a["impairments"]["spur_hz"] / a["fs_hz"] - b["impairments"]["spur_hz"] / b["fs_hz"]) for a, b in P if "spur_hz" in a["impairments"]] or [0]),
            "different programmes": len({m["source_id"] for m in new}), "programmes in two splits": sum(len(s) > 1 for s in pd.DataFrame(new).groupby("source_id").split.agg(set))}


def judge(S, Q, D, F, draws) -> pd.DataFrame:
    L, rows = LIMITS, []
    def add(check, real, v0, v1, limit, ok): rows.append(dict(check=check, against=real, V0=v0, V1=v1, limit=limit, passed=bool(ok)))
    b = [c for c in S if c[0] == "b" and c[1:].isdigit()]; pc = [5, 25, 50, 75, 95]
    med = S.groupby("source")[b].median(); sw = {k: g.swing.to_numpy() for k, g in Q.groupby("source")}
    hi = D[D.snr_est_db.between(*SNR)]; fsk = hi.groupby("source")["model says"].apply(lambda s: 100 * (s == "2FSK").mean())
    for r in SETS:
        e = {s: float((med.loc[s] - med.loc[r]).abs().mean()) for s in ("V0", "V1")}; add("audio spectrum, mean error of 8 bands, dB", r, e["V0"], e["V1"], f"<= {L['spectrum_db']:g} and below V0", e["V1"] <= L["spectrum_db"] and e["V1"] < e["V0"])
        e = {s: float(np.mean(np.abs(np.percentile(sw[s], pc) - np.percentile(sw[r], pc)))) for s in ("V0", "V1")}; add("frequency swing, mean error of 5 percentiles, kHz", r, e["V0"], e["V1"], f"<= {L['swing_khz']:g} and below V0", e["V1"] <= L["swing_khz"] and e["V1"] < e["V0"])
        q = {s: 100 * np.mean(sw[s] < 2) for s in ("V0", "V1", r)}; add(f"moments below 2 kHz, % (real {q[r]:.1f})", r, q["V0"], q["V1"], f"within {L['quiet_points']:g} of real", abs(q["V1"] - q[r]) <= L["quiet_points"])
        q = S.groupby("source").vary.median(); add(f"level changes within a station, dB (real {q[r]:.1f})", r, q["V0"], q["V1"], f"within {L['vary_db']:g} of real", abs(q["V1"] - q[r]) <= L["vary_db"])
        q = S.groupby("source")["kurt"].median(); add(f"shape of the swing: kurtosis (real {q[r]:.2f}; two levels = 1)", r, q["V0"], q["V1"], f"within {L['kurtosis']:g} of real", abs(q["V1"] - q[r]) <= L["kurtosis"])
        add(f"windows the frozen model calls 2FSK, % (real {fsk[r]:.1f})", r, fsk["V0"], fsk["V1"], f"at most real + {L['fsk_points']:g}", fsk["V1"] <= fsk[r] + L["fsk_points"])
        g = F[F.real == r]; m = g.groupby("source").agg(gap=("gap", "median"), covered=("covered", "mean"))
        add("features: typical distance of the middle values", r, m.gap["V0"], m.gap["V1"], "below V0", m.gap["V1"] < m.gap["V0"]); add("features: real values covered, %", r, m.covered["V0"], m.covered["V1"], "above V0", m.covered["V1"] > m.covered["V0"])
        p = g.pivot(index="feature", columns="source", values="gap"); bad = p[(p.V1 > p.V0 + L["feature_worse_iqr"]) & (p.V1 > 1)]
        add("features clearly worse than in V0" + (": " + ", ".join(bad.index) if len(bad) else ""), r, 0, len(bad), "0", len(bad) == 0)
    one = S[S.kind == "V1"]; over = float(one.over_limit.astype(float).max())
    add("largest share of samples cut at 75 kHz", "rule", np.nan, over, f"<= {L['over_limit']:g}", over <= L["over_limit"])
    has = one.pilot_hz.astype(float) > 0; seen = one.pilot > 3e3; add("pilot found by demodulation where sent, %", "metadata", np.nan, 100 * float((has == seen).mean()), "100", (has == seen).all())
    st = one.format == "stereo"; add("stereo part 10 dB stronger in stereo than in mono examples (median)", "metadata", np.nan, float(one[st].side_db.median() - one[~st].side_db.median()), ">= 10", one[st].side_db.median() - one[~st].side_db.median() >= 10)
    ok = all(x for x in draws.values() if isinstance(x, bool)) and draws["largest difference of spur position / rate"] < 1e-5
    add("strength, noise settings and receiver as in V0", "V0", np.nan, float(ok), "all identical", ok)
    add("programmes in two splits", "metadata", np.nan, draws["programmes in two splits"], "0", draws["programmes in two splits"] == 0 and draws["different programmes"] == draws["examples"])
    return pd.DataFrame(rows)


def run(folder: Path) -> pd.DataFrame:
    out = folder / "checks"; out.mkdir(exist_ok=True)
    S, Q = stations(folder); D = windows(folder); F = features(D); draws = same_draws(folder); J = judge(S, Q, D, F, draws)
    for n, t in (("stations", S), ("swing", Q), ("windows", D), ("features", F), ("verdict", J)):
        t.to_csv(out / f"{n}.csv", index=False)
    (out / "same_draws.json").write_text(json.dumps(draws, indent=2, default=float))
    return J


if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 90)
    f = Path(sys.argv[1]); f = f if f.exists() else v.ML / sys.argv[1]
    J = run(f); print(J.round(2).to_string()); print("ALL PASSED" if J.passed.all() else f"{(~J.passed).sum()} FAILED")
