"""Tables and plots of experiment 12 from the stored answers (nothing is trained or simulated here). Test code: production never imports it.

    python -m tayf.ml.exp12_report        # data/ml/exp12/report/*.csv, *.png, tables.md"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import bandwidth_eval as bw, compare_v1 as c, compare_v2 as c2
from .labels import mod_family

OUT = bw.EXP / "report"
ORDER = ["AM", "WBFM", "NBFM", "OOK", "2FSK", "GFSK", "GMSK", "BPSK", "QPSK", "16QAM", "OFDM", "Noise"]
SETS = ("real", "next", "outside signals", "groups V0", "groups V1", "groups V2a", "groups V2b", "groups V2c", "captures V2b", "captures V2c")


def ready() -> list[str]: return [v for v in ("V0", "V1", "V2a", "V2b", "V2c") if (c2.OUT / f"{v}_wide.pkl").exists()]


def load(name: str, versions=None) -> pd.DataFrame:
    """One answer table of all versions; approach C is added as rows of its own, made from A's."""
    import joblib
    T = []
    for v in versions or ready():
        D = joblib.load(c2.OUT / f"{v}_wide.pkl"); T += [t for k, t in D.items() if k[0] == name]
    if not T: return pd.DataFrame()
    T = pd.concat(T, ignore_index=True)
    if "rule_outcome" in T: T = pd.concat([T, T[T.approach == "A"].assign(approach="C", outcome=lambda q: q.rule_outcome, final=lambda q: q.rule)], ignore_index=True)
    return T


def shares(T: pd.DataFrame, by) -> pd.DataFrame:
    """Right / right family / unknown / wrong in %, mean of the three seeds."""
    k = T.assign(o=T.outcome.replace({"wrong family": "wrong"})).groupby([*by, "o"]).size().unstack(fill_value=0); k = 100 * k.div(k.sum(1), axis=0)
    return k.reindex(columns=["right", "right family", "unknown", "wrong"], fill_value=0).round(1)


def known(T): return T[T.true.isin(ORDER)]


def per_class(name, approach="A") -> pd.DataFrame:
    T = known(load(name)); T = T[T.approach == approach]
    return pd.concat({o: (T.assign(x=T.outcome.isin(w)).groupby(["true", "version"]).x.mean() * 100).unstack().reindex([k for k in ORDER if k in set(T.true)]).round(0) for o, w in (("right", ["right"]), ("wrong", ["wrong", "wrong family"]))}, axis=1)


def confusion(name, version, approach="A") -> pd.DataFrame:
    T = load(name, [version]); T = T[T.approach == approach]; f = T.final.where(T.final.isin(ORDER) | T.final.str.endswith("family"), "Unknown")
    return (100 * pd.crosstab(T.true, f, normalize="index")).round(0).astype(int)


def refusals(approach="A") -> pd.DataFrame:
    """Whole signals of kinds the model does not know: share that gets a class name."""
    T = load("outside signals"); T = T[(T.approach == approach) & T.true.isin(c2.REFUSE)]; ok = T.final.isin(ORDER) & (T.final != "Noise")
    return (100 * ok.groupby([T.true, T.version]).mean()).unstack().round(0)


def five_tests() -> pd.DataFrame:
    V = ready(); R = []
    for i, v in enumerate(V[1:], 1):
        for b in dict.fromkeys(("V0", V[i - 1])): R.append(c2.verdict(v, b).assign(version=v, against=b))
    return pd.concat(R, ignore_index=True)


def summary(approach="A") -> pd.DataFrame:
    """The consolidated table: one column per version."""
    R = {}; S = c2.loaded("scores", ready()) if approach == "A" else None; real, nxt, out = (load(n) for n in ("real", "next", "outside signals"))
    for v in ready():
        q = lambda T: T[(T.version == v) & (T.approach == approach)]; r, n, o = q(real), q(nxt), known(q(out)); fm = r[r.true == "WBFM"]; d = fm.session.str[:5].isin(c.DECEMBER)
        own = q(load(f"groups {v}")); x = lambda T, *w: 100 * T.outcome.isin(w).mean(); per = lambda T, m: T.outcome.isin(m).sum() / 3
        R[v] = {"real FM right, earlier days (of 30)": per(fm[~d], ["right"]), "real FM right, December (of 28)": per(fm[d], ["right"]), "real FM 'FM family' (of 58)": per(fm, ["right family"]), "real FM unknown (of 58)": per(fm, ["unknown"]),
                "real, wrong names (of 98)": per(r, ["wrong", "wrong family"]), "next second, FM right": per(n, ["right"]), "key fob, Bluetooth, noise right (of 40)": per(r[r.true != "WBFM"], ["right"]),
                "own validation right %": x(own, "right"), "own validation wrong %": x(own, "wrong", "wrong family"), "other software, whole signals right %": 100 * (o.outcome == "right").groupby(o.true).mean().mean(), "... right or right family %": 100 * o.outcome.isin(["right", "right family"]).groupby(o.true).mean().mean(),
                "... unknown %": 100 * (o.outcome == "unknown").groupby(o.true).mean().mean(), "... wrong %": 100 * o.outcome.isin(["wrong", "wrong family"]).groupby(o.true).mean().mean(), **{f"unsupported {k} named %": refusals(approach).loc[k, v] for k in c2.REFUSE}}
        for w in ("V2b", "V2c"):
            T = q(load(f"captures {w}")) if len(load(f"captures {w}")) else pd.DataFrame()
            if len(T): R[v][f"{w} captures, right %"], R[v][f"{w} captures, wrong %"] = x(T, "right"), x(T, "wrong", "wrong family")
        if S is not None: m = S[S.version == v]; R[v]["recipe test, macro F1"] = m["recipe macro F1"].mean(); R[v]["Refusal A, windows named %"] = 100 * m["refusal named"].mean()
    return pd.DataFrame(R).round(1)


def plots() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    V = ready(); col = dict(zip(("V0", "V1", "V2a", "V2b", "V2c"), ("#9a9a94", "#2a78d6", "#1baf7a", "#eda100", "#4a3aa7")))
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e8e8e4", "axes.axisbelow": True})
    T = known(load("outside signals")); T = T[T.approach == "A"].assign(b=lambda q: pd.cut(q.snr, [5, 12, 18, 24, 30, 41], labels=["6-12", "12-18", "18-24", "24-30", "30-40"])); f, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharex=True)
    for a, w, t in ((ax[0], ["right"], "right class"), (ax[1], ["wrong", "wrong family"], "wrong name")):
        for v in V: k = T[T.version == v]; a.plot(100 * k.outcome.isin(w).groupby(k.b, observed=True).mean(), color=col[v], lw=2, marker="o", ms=4, label=v)
        a.set(title=f"Other software's signals: {t}", xlabel="SNR (dB)", ylabel="% of signals"); a.set_ylim(0)
    ax[0].legend(frameon=False); f.tight_layout(); f.savefig(OUT / "snr.png", dpi=130); plt.close(f)
    P = per_class("outside signals")["right"]; f, ax = plt.subplots(figsize=(10, 3.4)); w = .8 / len(V)
    for i, v in enumerate(V): ax.bar(np.arange(len(P)) + (i - len(V) / 2 + .5) * w, P[v], w * .9, color=col[v], label=v)
    ax.set_xticks(range(len(P)), P.index); ax.set(title="Other software's whole signals: right class", ylabel="% of signals"); ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(.5, -.1)); ax.grid(axis="x", visible=False); f.tight_layout(); f.savefig(OUT / "classes.png", dpi=130); plt.close(f)
    for v in V:
        C = confusion("outside signals", v); C = C.reindex(columns=[k for k in [*ORDER, "FM family", "FSK family", "PSK/QAM family", "Unknown"] if k in C], index=[k for k in [*ORDER, *c2.REFUSE] if k in C.index]); f, ax = plt.subplots(figsize=(8.5, 6)); ax.imshow(C, cmap="Blues", vmin=0, vmax=100); ax.grid(False)
        for (i, j), q in np.ndenumerate(C.to_numpy()): q and ax.text(j, i, q, ha="center", va="center", color="white" if q > 55 else "#333")
        ax.set_xticks(range(C.shape[1]), C.columns, rotation=40, ha="right"); ax.set_yticks(range(len(C)), C.index); ax.set(title=f"{v}: other software's whole signals, answers in % of each true class (rows)"); f.tight_layout(); f.savefig(OUT / f"confusion_{v}.png", dpi=130); plt.close(f)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True); md = []; put = lambda title, t: (t.to_csv(OUT / f"{title.split(':')[0].strip().replace(' ', '_')}.csv"), md.append(f"## {title}\n\n```\n{t.to_string()}\n```\n"))
    put("five_tests: against V0 and against the version before", five_tests())
    for a in "ABC": put(f"summary_{a}: versions side by side", summary(a))
    for a in "ABC": put(f"outside_classes_{a}: whole signals of other software", per_class("outside signals", a)); put(f"refused_{a}: unsupported kinds, share named", refusals(a))
    for n in ("outside signals", "captures V2c", "captures V2b"):
        if len(load(n)): put(f"shares_{n.replace(' ', '_')}: right, family, unknown, wrong", shares(known(load(n)), ["approach", "version"]))
    put("captures_V2c_classes: per class", per_class("captures V2c")) if len(load("captures V2c")) else None
    for n in SETS[3:8]:
        if len(load(n)): put(f"{n.replace(' ', '_')}: every version on this version's validation groups", shares(load(n), ["approach", "version"]))
    for v in ready(): put(f"confusion_{v}: other software, 22 features", confusion("outside signals", v))
    (OUT / "tables.md").write_text("\n".join(md), encoding="utf-8"); plots(); print("\n".join(md[:4]))


if __name__ == "__main__":
    main()
