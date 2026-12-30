"""The candidate of notebook 13: V2c with repaired decisions. Test code: production never imports it.

    python -m tayf.ml.candidate tables          # every window of every signal, cut as before and with the carrier floor (about 15 minutes, once)
    python -m tayf.ml.candidate mixed           # V2e: every second example of ten classes from TorchSig
Rules: notebooks/13_candidate_steps_1_to_4.md, section 0. The app's own steps are called, not copied; what is new is in `floor`, `Judge` and `chirp`."""
from __future__ import annotations

import json
import sys
import time

import joblib
import numpy as np
import pandas as pd

from ..dsp.inspect import inspect
from . import bandwidth_eval as bw, chirp_eval, classify, compare_v1 as c, compare_v2 as c2, dataset_v2 as d, decision_eval as de, feature_eval as fe, feature_lab as lab, ood, waveforms_v2 as wf
from . import signal_level as sl
from .labels import mod_family
from .train import CLASSIFIER_FEATURES as F22

OUT = c2.EXP.parent / "exp13"
TAB = OUT / "tables"
F25 = fe._I                                                                 # notebook 06's "set I"
FLOOR_HZ, CARRIER = 8e3, .25
SNR = "snr_est_db"
WIN = ["start", "fs_hz", "obw_m", *lab.ALL_NAMES]


# ------------------------------------------------------------------ the app's steps, with one addition: the carrier floor
def floor(obw: float, carrier: float, fs: float) -> float:
    """Width used for the cut. A signal that is mostly carrier reads far too narrow; its channel is then slow and one window lasts seconds."""
    return max(obw, min(FLOOR_HZ, fs / 4)) if carrier >= CARRIER and obw < FLOOR_HZ else obw


def app(x, fs: float, asked: float, width: float, floored: bool = True, known: tuple | None = None, guard: bool = True) -> dict:
    """dataset_v2.app / compare_v2._long_job (guard=False: no HackRF line to avoid) plus what the rules need: Inspector width, carrier, chirp, FSK index."""
    from ..dsp.verify import fsk_index
    if known: f, b0, carrier = *known, 0.
    else:
        q = inspect(x, fs, asked, width)
        if not q.signal_found or not q.obw_hz > 0: return dict(found=False)
        f, b0, carrier = q.f_center_hz, min(q.obw_hz, width), q.carrier_fraction
    b = floor(b0, carrier, fs) if floored else b0
    if guard and fs / b < sl.MIN_OVERSAMPLING: return dict(found=False)
    ratio = min(classify.CHANNEL_RATIO, fs / b)
    if guard:
        if abs(f) < ratio * b / 2 + classify.LO_GUARD_FRAC * fs: return dict(found=False)
        x = x[:int(min(classify.MAX_SAMPLES, fs * max(classify.MAX_CAPTURE_S, classify.MAX_WINDOWS * d.SNIPPET_LEN / (ratio * b))))]
    y, rate = classify.channel(x, fs, f, ratio * b); w, st, _ = sl.burst_windows(y, rate, classify.MAX_WINDOWS)
    if not len(w): return dict(found=False)
    h = fsk_index(y, rate)["value"] or {}
    return dict(found=True, windows=w, starts=st, fs=rate, obw=float(b0), cut=float(b), carrier=float(carrier), chirp=bool(chirp_eval.check(y, rate, b0)["found"]), h=h.get("h"))


def rows(r: dict) -> list:
    out = []
    for s, w in zip(r["starts"], r["windows"]):
        w = d._store(w); x = w[:, 0].astype(np.float32) + 1j * w[:, 1].astype(np.float32); out.append([int(s), r["fs"], bw.window_obw(x, r["fs"]), *lab.features_all(x, r["fs"])])
    return out


INFO = ["obw", "cut", "carrier", "chirp", "h"]


def raw_of(m: dict) -> tuple:
    k = m["capture"]; a = np.fromfile(d.EXP / "V2c" / f"raw_{m['label']}.ci8", np.int8, 2 * k["samples"], offset=2 * k["raw_start"]).reshape(-1, 2).astype(np.float32); x = (a[:, 0] + 1j * a[:, 1]) / 128
    return x - x.mean(), k


def _capture_job(m):
    x, k = raw_of(m); r = app(x, k["fs_hz"], k["asked_hz"], k["asked_width_hz"], known=(k["offset_hz"], k["true_obw_hz"]) if m["label"] == "Noise" else None)
    return [[m["id"], m["label"], m["group"], m["snr_db"], k["true_obw_hz"], *(r[i] for i in INFO), *q] for q in rows(r)] if r["found"] else []


def _outside_job(j):
    path, i, sid, source, kind, snr, fs, o = j; x = np.array(np.load(path, mmap_mode="r")[i]).astype(np.complex64); r = np.random.default_rng([12, i]); r = app(x, fs, float(r.uniform(-.1, .1) * o), min(o * 1.4, .8 * fs), guard=False)
    return [[sid, kind, source, snr, o, *(r[i] for i in INFO), *q] for q in rows(r)] if r["found"] else []


def _train_job(j):
    """One training example cut again if the floor applies; None: unchanged."""
    m, iq, fs = j
    if m["obw_hz"] < FLOOR_HZ and m["label"] != "Noise":
        x, k = raw_of(m); r = app(x, k["fs_hz"], k["asked_hz"], k["asked_width_hz"])
        if r["found"] and r["cut"] > r["obw"]:
            F = rows(r); ok = [q for q in F if q[3 + lab.ALL_NAMES.index(SNR)] >= sl.VALID_SNR_DB]
            if ok: return [True, *ok[int(np.random.default_rng([d._seed(0, m["label"], int(m["id"][-5:])), 6]).integers(len(ok)))]]
    x = iq[:, 0].astype(np.float32) + 1j * iq[:, 1].astype(np.float32); return [False, -1, fs, bw.window_obw(x, fs), *lab.features_all(x, fs)]


def _real_job(j):
    sid, fs, starts = j; y = fe.channel(sid); return [[sid, s, fs, bw.window_obw(y[s:s + 4096], fs), *lab.features_all(y[s:s + 4096], fs)] for s in starts]


def _plain_job(j):
    iq, fs = j; x = iq[:, 0].astype(np.float32) + 1j * iq[:, 1].astype(np.float32); return [-1, fs, bw.window_obw(x, fs), *lab.features_all(x, fs)]


def tables(workers: int = 12) -> None:
    TAB.mkdir(parents=True, exist_ok=True); t0 = time.time(); M = [json.loads(l) for l in open(d.EXP / "V2c" / "index.jsonl", encoding="utf-8")]; M = [m for m in M if not m["id"].endswith("-failed")]; say = lambda n, t: (t.to_csv(TAB / f"{n}.csv", index=False), print(n, len(t), f"{time.time() - t0:.0f} s", flush=True))
    if not (TAB / "real.csv").exists():
        W, S = de.windows(), fe.real_signals().set_index("sid"); r = sum(fe.pmap(_real_job, [(s, S.fs[s], w.start.astype(int).tolist()) for s, w in W.groupby("sid")], workers), []); t = pd.DataFrame(r, columns=["id", *WIN])
        say("real", t.assign(true=t.id.map(S.label), session=t.id.map(S.session), obw=t.id.map(S.obw), chirp=False))
    if not (TAB / "outside.csv").exists():
        J = []
        for g, n in (("gr", "GNU Radio"), ("ts", "TorchSig")):
            J += [(str(d.EXP / "outside" / f"{g}_x.npy"), i, f"{g}-{i}", n, q.label.split("@")[0].replace("AM-DSB", "AM"), q.snr_db, q.sample_rate_hz, q.obw99_hz) for i, q in enumerate(pd.read_csv(d.EXP / "outside" / f"{g}_meta.csv").itertuples())]
        say("outside", pd.DataFrame(sum(fe.pmap(_outside_job, J, workers, 4), []), columns=["id", "true", "source", "snr", "obw_true", *INFO, *WIN]))
    if not (TAB / "captures.csv").exists():
        say("captures", pd.DataFrame(sum(fe.pmap(_capture_job, [m for m in M if m["split"] == "val"], workers, 4), []), columns=["id", "true", "group", "snr", "obw_true", *INFO, *WIN]))
    if not (TAB / "train_V2d.csv").exists():
        T = []
        for l in d.CLASSES:
            Q = [m for m in M if m["label"] == l]; iq = np.load(d.EXP / "V2c" / f"iq_{l}.npy", mmap_mode="r"); assert len(iq) == len(Q); r = []
            for a in range(0, len(Q), 1000): r += fe.pmap(_train_job, [(m, np.array(iq[a + i]), m["fs_hz"]) for i, m in enumerate(Q[a:a + 1000])], workers, 8)
            T.append(pd.concat([pd.DataFrame([[m[k] for k in ("id", "label", "group", "split", "snr_db", "fs_hz")] for m in Q], columns=["id", "label", "group", "split", "snr_db", "fs_before"]), pd.DataFrame(r, columns=["recut", *WIN])], axis=1)); print(l, int(T[-1].recut.sum()), "cut again", f"{time.time() - t0:.0f} s", flush=True)
        say("train_V2d", pd.concat(T))


# ------------------------------------------------------------------ V2e: TorchSig transmissions on the same simulated air
TS = OUT / "torchsig"


def torchsig_transmission(label: str, i: int) -> dict:
    """Example i's transmission from TorchSig, in the form of waveforms_v2.make; the on/off keying of digital and voice classes is ours, as for our own examples."""
    m = pd.read_csv(TS / f"{label}.csv").iloc[i // 2]; x = np.array(np.load(TS / f"{label}.npy", mmap_mode="r")[i // 2]).astype(complex); fs = float(m.fs); rng = np.random.default_rng([d._seed(1, label, i), 9]); obw = wf.obw99(x, fs)
    if obw > wf.MAX_OBW: k = wf.lu(rng, max(1e3, .02 * wf.MAX_OBW), wf.MAX_OBW) / obw; fs *= k; obw *= k      # wider than the app can take: the same waveform, slower
    if label in ("AM", "NBFM"): on, b = wf.key(rng, len(x), fs); x = x * wf.ramp(on, int(.004 * fs))
    elif label in ("OOK", "OFDM"): on, b = np.ones(len(x), bool), False
    else: on, b = wf.bursts(rng, len(x), fs / obw); x = x * wf.ramp(on, int(2 * fs / obw))
    if not on.any(): on, b = np.ones(len(x), bool), False
    return wf.out(x, fs, on, b, keyed=label == "OOK", source="TorchSig", key=str(m.key))


def _mixed_job(j):
    """dataset_v2._job for one TorchSig example, with the carrier floor."""
    label, i = j; make = wf.make; d.wf.make = lambda l, s: torchsig_transmission(label, i) if s == wf.seed_of(label, i) and l == label else make(l, s); why, extra = [], 0.
    try:
        for _ in range(12):
            k = d.capture("V2c", label, i, extra); x = (k["raw"][:, 0].astype(np.float32) + 1j * k["raw"][:, 1].astype(np.float32)) / 128; r = app(x - x.mean(), k["fs"], k["asked_hz"], k["width"])
            if r["found"]:
                ok = [q for q in rows(r) if q[3 + lab.ALL_NAMES.index(SNR)] >= sl.VALID_SNR_DB]
                if ok: return [f"ts-{label}-{i:05d}", label, d.group_of(label, i), "train", k["receiver"]["snr_db"], True, *ok[int(np.random.default_rng([d._seed(0, label, i), 6]).integers(len(ok)))]]
            extra += 3
    finally: d.wf.make = make
    return None


def mixed(workers: int = 12) -> None:
    """Training rows only: validation, limits and tests stay those of V2d."""
    t0 = time.time(); base = pd.read_csv(TAB / "train_V2d.csv"); T = []; (TAB / "parts").mkdir(exist_ok=True)
    for l in [k for k in d.CLASSES if k not in ("Noise", "WBFM")]:
        p = TAB / "parts" / f"mixed_{l}.csv"
        if not p.exists():
            r = [q for q in fe.pmap(_mixed_job, [(l, i) for i in base[(base.label == l) & (base.split == "train")].id.str[-5:].astype(int) if i % 2], workers, 4) if q]; pd.DataFrame(r, columns=["id", "label", "group", "split", "snr_db", "recut", *WIN]).to_csv(p, index=False); print(l, len(r), f"{time.time() - t0:.0f} s", flush=True)
        T.append(pd.read_csv(p))
    T = pd.concat(T); gone = set("syn" + T.id.str[2:]); pd.concat([base[~base.id.isin(gone)], T]).to_csv(TAB / "train_V2e.csv", index=False)


# ------------------------------------------------------------------ model, distance check and answers for any list of numbers
class Dist(ood.OODGuard):
    """The production check, fed with ready distances (one column per class) instead of features."""
    def window_distance(self, D, cls): return D[:, self._i[cls]]


class Judge:
    """One trained model with its distance check. Limits start as the production recipe's (training groups) and can be set from whole signals."""
    def __init__(self, train: pd.DataFrame, cols, seed: int, check_cols=None, model=None):
        from sklearn.covariance import LedoitWolf
        self.cols, self.check = list(cols), list(check_cols or cols); self.m = model or fe.fit(train, self.cols, seed); self.m.est.set_params(n_jobs=3); self.classes = np.array([str(k) for k in self.m.classes_]); self.fit_check(train, LedoitWolf)

    def fit_check(self, train, LW):
        t = train[(train.split == "train") & (train[SNR] >= sl.VALID_SNR_DB)]; X = t[self.check].to_numpy(np.float32).astype(np.float64); self.mu, self.sd = X.mean(0), X.std(0) + 1e-9; l = t.label.astype(str).to_numpy(); self.par = []
        for k in self.classes:
            Z = (X[l == k] - self.mu) / self.sd; w = LW().fit(Z); D = Z - w.location_; self.par.append((w.location_, w.precision_, float(np.quantile(np.sqrt(np.einsum("ij,jk,ik->i", D, w.precision_, D)), ood.WINDOW_Q))))
        self.g = Dist(self.classes, F22, None, None, None, None, None, np.full(len(self.classes), np.inf)); D, G = self.distances(t), t.group.to_numpy()
        self.g.thr = np.array([self._limit([np.median(v) for _, v in pd.Series(self.g.relative(D[l == k], k)).groupby(G[l == k]) if len(v) >= ood.MIN_GROUP]) for k in self.classes]); self.recipe_limits = self.g.thr.copy()

    @staticmethod
    def _limit(v): return float(np.quantile(v, ood.GROUP_Q)) if len(v) else np.inf

    def distances(self, t) -> np.ndarray:
        Z = (t[self.check].to_numpy(np.float32).astype(np.float64) - self.mu) / self.sd; return np.stack([np.sqrt(np.einsum("ij,jk,ik->i", Z - a, p, Z - a)) / q for a, p, q in self.par], 1)

    def ready(self, t: pd.DataFrame) -> dict:
        """Scores and distances of a table of windows, once for all rules."""
        t = t.reset_index(drop=True); return dict(t=t, P=self.m.predict_proba(t[self.cols].to_numpy(np.float32)), D=self.distances(t), ok=(t[SNR] >= sl.VALID_SNR_DB).to_numpy(), i=t.groupby("id", sort=False).indices)

    def calibrate(self, q: dict) -> dict:
        """Limits from whole signals of known class (the caller passes the even validation groups only); and the GFSK / GMSK share."""
        t, L, S = q["t"], {k: [] for k in self.classes}, []
        for k, i in q["i"].items():
            j = i[q["ok"][i]]; true = t.true[i[0]]
            if len(j) < sl.MIN_VALID: continue
            L[true].append(float(np.median(self.g.relative(q["D"][j], true)))); P = q["P"][j].mean(0)
            if true in ("GFSK", "GMSK"): a, b = P[self._k("GFSK")], P[self._k("GMSK")]; S.append((max(a, b) / (a + b + 1e-12), ("GFSK" if a > b else "GMSK") == true))
        S = pd.DataFrame(S, columns=["share", "right"]); r = next((x for x in np.arange(.5, 1, .01) if (S.share >= x).any() and 1 - S.right[S.share >= x].mean() <= .05), .99)
        self.limits, self.share = np.array([self._limit(L[k]) for k in self.classes]), float(r); return dict(n={k: len(v) for k, v in L.items()}, share=self.share)

    def _k(self, k): return int(np.flatnonzero(self.classes == k)[0])

    def answers(self, q: dict, limits="recipe", rule: str | None = None, chirp=False, siblings=False, keep=()) -> pd.DataFrame:
        """One answer per signal. rule: 'obw_m' (median of the windows) or 'obw' (Inspector) names the FM kind."""
        self.g.thr = {"recipe": self.recipe_limits, "signals": getattr(self, "limits", None), "none": np.full(len(self.classes), np.inf)}[limits]; t, out = q["t"], []; fm = [self._k("NBFM"), self._k("WBFM")]
        for k, i in q["i"].items():
            ok = q["ok"][i]; P, D = q["P"][i], q["D"][i][ok]; r = sl.guard(sl.aggregate(P, self.classes, ok), D, self.g); final, st = r.decision, sl.status_of(r); true = t.true[i[0]]
            if rule and ok.sum() >= sl.MIN_VALID and P[ok][:, fm].sum(1).mean() >= sl.UNKNOWN_CONF and np.isin(P[ok].argmax(1), fm).mean() >= sl.MIN_AGREEMENT and any(self.g.check(D, x, exclude=bw.FM)["ok"] for x in bw.FM):
                final, st = "WBFM" if (np.median(t[rule].to_numpy()[i][ok]) if rule == "obw_m" else t[rule][i[0]]) > bw.LIMIT_HZ else "NBFM", "identified"
            if siblings and final in ("GFSK", "GMSK"):
                a = r.mean_proba[final]; b = r.mean_proba["GMSK" if final == "GFSK" else "GFSK"]
                if a / (a + b) < self.share: final, st = "FSK family", "family"
            if chirp and t.chirp[i[0]]: final, st = "LoRa-type chirp", "verified"
            known = true in self.classes; o = de.outcome(final, st, true if known else "stranger") if st != "verified" else ("right" if true == "CSS" else "wrong")
            out.append({"id": k, "true": true, "final": final, "status": st, "top": r.model_top, "n_valid": int(ok.sum()), "outcome": o, **{f: t[f][i[0]] for f in keep}})
        return pd.DataFrame(out)


BAD = ("wrong", "wrong family")


def summary(R: pd.DataFrame, O: pd.DataFrame, by=("variant",)) -> pd.DataFrame:
    """The numbers the four rules look at. R: real, O: other software; both with a `seed` and the columns in `by`."""
    by = list(by); T = {}; S = R.seed.nunique(); per = lambda q: q.groupby(by).size() / S
    for n, k in (("FM", "WBFM"), ("fob", "OOK"), ("Bluetooth", "GFSK"), ("noise", "Noise")): T[f"real {n}"] = per(R[(R.true == k) & (R.outcome == "right")])
    T["real wrong"] = per(R[R.outcome.isin(BAD)]); K, U = O[~O.true.isin(c2.REFUSE)], O[O.true.isin(c2.REFUSE)]; cl = lambda q, w: 100 * q.assign(x=q.outcome.isin(w)).groupby([*by, "true"]).x.mean().groupby(level=by).mean()
    T["other right %"], T["+ family %"], T["other wrong %"] = cl(K, ["right"]), cl(K, ["right", "right family"]), cl(K, BAD); named = (U.status == "identified") & (U.final != "Noise"); T["unsupported named %"] = 100 * U.assign(x=named).groupby([*by, "true"]).x.mean().groupby(level=by).mean()
    for k in c2.REFUSE: T[k] = 100 * named[U.true == k].groupby([U[b] for b in by]).mean()
    return pd.DataFrame(T).fillna(0).round(1)


def verdict(R, O, old, new, column="variant", target=()) -> dict:
    """The four rules of section 0."""
    m = lambda v: R[R[column] == v].groupby("id").outcome.agg(c.majority); a, b = m(old), m(new); s = summary(R, O, (column,)); x, y = s.loc[old], s.loc[new]; new_wrong = sorted(b.index[b.isin(BAD) & ~a.isin(BAD)]); won, lost = int(((b == "right") & (a != "right")).sum()), int(((a == "right") & (b != "right")).sum())
    cls = lambda v, k: 100 * (O[(O[column] == v) & (O.true == k)].outcome == "right").mean(); gain = y["other right %"] - x["other right %"]; tg = {k: round(cls(new, k) - cls(old, k), 1) for k in target}
    t = [not new_wrong and won >= lost, gain >= 1 or any(v >= 5 for v in tg.values()), y["other wrong %"] - x["other wrong %"] <= 1, y["unsupported named %"] - x["unsupported named %"] <= 2]
    return dict(change=f"{old} -> {new}", real=f"won {won}, lost {lost}, new wrong {new_wrong}", right=round(gain, 1), **{f"right {k}": v for k, v in tg.items()}, wrong=round(y["other wrong %"] - x["other wrong %"], 1), named=round(y["unsupported named %"] - x["unsupported named %"], 1), passed="".join("Y" if k else "n" for k in t), kept=all(t))


if __name__ == "__main__":
    from tayf.ml import candidate as me
    getattr(me, sys.argv[1])()
