"""Windows (I/Q) for the networks of notebook 14, cut by the same steps as notebook 13's tables. Test code: production never imports it.

    python -m tayf.ml.neural_data score          # the windows of tables/{real,outside,captures}.csv, row by row
    python -m tayf.ml.neural_data train          # up to 4 usable windows of every training transmission of V2e, with their 25 features"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from . import candidate as k, dataset_v2 as d, feature_eval as fe, feature_lab as lab
from . import signal_level as sl

OUT = k.OUT.parent / "exp14"
IQ = OUT / "windows"
PER = 4
SNR = lab.ALL_NAMES.index(k.SNR)


def _score_job(j):
    kind, key, starts, a = j
    if kind == "real": y = k.fe.channel(key); return np.stack([d._store(y[s:s + 4096]) for s in starts])
    if kind == "captures":
        x, q = k.raw_of(a); r = k.app(x, q["fs_hz"], q["asked_hz"], q["asked_width_hz"], known=(q["offset_hz"], q["true_obw_hz"]) if a["label"] == "Noise" else None)
    else:
        path, i, snr, fs, o = a; x = np.array(np.load(path, mmap_mode="r")[i]).astype(np.complex64); g = np.random.default_rng([12, i]); r = k.app(x, fs, float(g.uniform(-.1, .1) * o), min(o * 1.4, .8 * fs), guard=False)
    assert r["starts"].tolist() == starts, key; return np.stack([d._store(w) for w in r["windows"]])


def score(workers: int = 12) -> None:
    IQ.mkdir(parents=True, exist_ok=True); t0 = time.time(); M = {m["id"]: m for m in map(json.loads, open(d.EXP / "V2c" / "index.jsonl", encoding="utf-8"))}; P = {g: pd.read_csv(d.EXP / "outside" / f"{g}_meta.csv") for g in ("gr", "ts")}
    for n in ("real", "outside", "captures"):
        if (IQ / f"{n}.npy").exists(): continue
        t = pd.read_csv(k.TAB / f"{n}.csv"); J = []; assert (t.id != t.id.shift()).sum() == t.id.nunique()
        for i, g in t.groupby("id", sort=False):
            a = M[i] if n == "captures" else None
            if n == "outside": p, z = i.split("-"); q = P[p].iloc[int(z)]; a = (str(d.EXP / "outside" / f"{p}_x.npy"), int(z), q.snr_db, q.sample_rate_hz, q.obw99_hz)
            J.append((n, i, g.start.astype(int).tolist(), a))
        x = np.concatenate(fe.pmap(_score_job, J, workers, 4)); assert len(x) == len(t); np.save(IQ / f"{n}.npy", x); print(n, x.shape, x.dtype, f"{time.time() - t0:.0f} s", flush=True)


def _usable(r, noise: bool, rng):
    """Up to PER windows spread over the transmission; signals: only windows a vote would use."""
    out = []
    for i in rng.permutation(len(r["windows"]))[:3 * PER]:
        w = d._store(r["windows"][i]); x = w[:, 0].astype(np.float32) + 1j * w[:, 1].astype(np.float32); f = lab.features_all(x, r["fs"])
        if noise or f[SNR] >= sl.VALID_SNR_DB: out.append((w, r["fs"], *f))
        if len(out) == PER: break
    return out


def _train_job(j):
    i, label, a = j; rng = np.random.default_rng([d._seed(0, label, int(i[-5:])), 14])
    if a is not None: x, q = k.raw_of(a); r = k.app(x, q["fs_hz"], q["asked_hz"], q["asked_width_hz"], known=(q["offset_hz"], q["true_obw_hz"]) if label == "Noise" else None); u = _usable(r, label == "Noise", rng) if r["found"] else []
    else:                                                                       # candidate._mixed_job, keeping the windows
        n = int(i[-5:]); make = k.wf.make; d.wf.make = lambda l, s: k.torchsig_transmission(label, n) if s == k.wf.seed_of(label, n) and l == label else make(l, s); u, extra = [], 0.
        try:
            while not u and extra < 36:
                q = d.capture("V2c", label, n, extra); x = (q["raw"][:, 0].astype(np.float32) + 1j * q["raw"][:, 1].astype(np.float32)) / 128; r = k.app(x - x.mean(), q["fs"], q["asked_hz"], q["width"]); u = _usable(r, False, rng) if r["found"] else []; extra += 3
        finally: d.wf.make = make
    return [(i, label, *t) for t in u]


def train(workers: int = 12) -> None:
    IQ.mkdir(parents=True, exist_ok=True); t0 = time.time(); e = pd.read_csv(k.TAB / "train_V2e.csv", usecols=["id", "label", "group", "split"]); e = e[e.split == "train"]; M = {m["id"]: m for m in map(json.loads, open(d.EXP / "V2c" / "index.jsonl", encoding="utf-8"))}
    for l, g in e.groupby("label"):
        p = IQ / f"train_{l}.csv"
        if p.exists(): continue
        r = sum(fe.pmap(_train_job, [(i, l, M.get(i)) for i in g.id], workers, 4), []); np.save(IQ / f"train_{l}.npy", np.stack([q[2] for q in r]))
        pd.DataFrame([[*q[:2], *q[3:]] for q in r], columns=["id", "label", "fs_hz", *lab.ALL_NAMES]).merge(g[["id", "group", "split"]], on="id").to_csv(p, index=False); print(l, len(g), "transmissions", len({q[0] for q in r}), "used", len(r), "windows", f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    from tayf.ml import neural_data as me
    getattr(me, sys.argv[1])()
