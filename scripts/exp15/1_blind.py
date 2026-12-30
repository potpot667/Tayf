"""Notebook 15: the new recording day. `ble` finds decoded packets, `cut` makes the windows (one inspection per signal), `score` runs V0, V1 and the frozen candidate."""
import sys, json, time, glob, joblib, numpy as np, pandas as pd, tayf
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tayf.ml import candidate as k, compare_v1 as c, bandwidth_eval as bw, labels, decision_eval as de
import tayf.dsp.inspect as I
OUT = Path("data/ml/exp15"); DIR = "data/sessions/28-12-2026-home/recordings/"; REC = {Path(f).name[11:19]: f for f in glob.glob(DIR + "*.sigmf-data")}
GSM = [931.2, 931.8, 932.2, 932.4, 933.2, 933.4, 934.2, 934.6, 935.2, 935.4, 935.8, 936.0, 936.2, 936.4, 936.6, 936.8, 937.0, 937.2, 937.4]


def load(key, t0, dur):
    f = REC[key]; m = json.load(open(f.replace("-data", "-meta"), encoding="utf8")); fs = m["global"]["core:sample_rate"]
    x = np.fromfile(f, np.int8, 2 * int(dur * fs), offset=2 * int(t0 * fs)).astype(np.float32).view(np.complex64) / 128; return x - x.mean(), fs, m["captures"][0]["core:frequency"]


def ble_one(a):
    from tayf.dsp.verify import ble_identity
    x, fs, fc = load(a[0], a[1], 1.0); r = ble_identity(x, fs, fc, 2402e6); return a, r["value"]


def ble():
    with ProcessPoolExecutor(8) as ex:
        for a, v in ex.map(ble_one, [(r, float(t)) for r in ("22-14-19", "22-15-30") for t in range(10)]): print(a, v["packets_crc_ok"], [(d["packets"], d["f_hz"], d["level_dbfs"], d["adva"][:8]) for d in v.get("devices", [])], flush=True)


def jobs():
    F = pd.read_csv(OUT / "fm_pilots.csv"); J = [("WBFM", r[11:], 2.0, 1.0, f, 200e3) for r, f in F[F.status == "station"][["rec", "f"]].itertuples(index=False) if abs(f - {"21-52-27": 93e6, "21-53-04": 99e6, "21-53-37": 105e6}[r[11:]]) <= 4.5e6]
    J += [("GMSK", "22-01-55", 1.0, 1.0, f * 1e6, 200e3) for f in GSM]
    J += [("NBFM", "22-32-32", 1.6, 4.0, 145.525e6, 25e3), ("NBFM", "22-33-15", 3.0, 4.0, 145.525e6, 25e3), ("NBFM", "22-33-30", 3.0, 4.0, 145.525e6, 25e3), ("NBFM", "22-34-26", 4.5, 3.0, 145.525e6, 25e3), ("silent carrier", "22-31-00", 2.0, 4.0, 145.525e6, 25e3)]
    J += [("OOK", "22-20-02", 0.2, 2.0, 314.3516e6, 100e3), *[("GFSK", r, t, 2.0, 2402e6, 1.5e6) for r, t in json.load(open(OUT / "ble_times.json")).items()], ("3G", "22-01-55", 1.0, .5, 927.4e6, 5e6)]
    return J + [("Noise", r, 2.0, 1.0, f, b) for r, f in (("21-57-56", 99.2e6), ("21-57-56", 102.6e6), ("21-58-20", 433.5e6), ("21-58-20", 436.6e6)) for b in (20e3, 150e3)]


def cut_one(a):
    n, (true, key, t0, dur, f, width) = a; x, fs, fc = load(key, t0, dur); t = time.time(); q = I.inspect(x, fs, f - fc, width); took = time.time() - t; k.inspect = I.inspect; I.inspect, old = (lambda *z, **y: q), I.inspect; out = []
    if true == "Noise": known = (f - fc, width)
    else: known = None
    try:
        for fl in (False, True):
            r = k.app(x, fs, f - fc, width, floored=fl, known=known) if q.signal_found or known else dict(found=False)
            out.append((fl, [[f"N{n:03d}", true, key, f, *(r[i] for i in k.INFO), *w] for w in k.rows(r)] if r["found"] else []))
    finally: I.inspect = old
    return dict(id=f"N{n:03d}", true=true, rec=key, f=f, asked=width, found=bool(q.signal_found), snr=q.snr_db, obw=q.obw_hz, carrier=q.carrier_fraction, on=getattr(q, "on_share", None), inspect_s=took), out


def cut():
    J = list(enumerate(jobs())); J.sort(key=lambda a: a[0]); W = {False: [], True: []}; M = []
    with ProcessPoolExecutor(6) as ex:
        for m, o in ex.map(cut_one, J): M.append(m); [W[fl].extend(r) for fl, r in o]; print({a: (round(b, 3) if isinstance(b, float) else b) for a, b in m.items()}, [len(r) for _, r in o], flush=True)
    M = pd.DataFrame(M); M.to_csv(OUT / "signals.csv", index=False)
    for fl in W: pd.DataFrame(W[fl], columns=["id", "true", "rec", "f", *k.INFO, *k.WIN]).to_csv(OUT / f"windows_{'floored' if fl else 'plain'}.csv", index=False)


def score():
    M = pd.read_csv(OUT / "signals.csv"); T = {n: pd.read_csv(OUT / f"windows_{n}.csv") for n in ("plain", "floored")}; A = []; fam = labels.MOD_FAMILIES
    for v in ("V0", "V1", "candidate"):
        labels.MOD_FAMILIES = {**fam, "PSK/QAM": (*fam["PSK/QAM"], "8PSK")} if v == "candidate" else fam
        for s in c.SEEDS:
            if v == "candidate": J = joblib.load(f"data/ml/candidate_v1/model_seed{s}.joblib"); o = dict(limits="signals", rule="obw", chirp=True)
            else: old = joblib.load(bw.OUT / "models" / f"{c.SETS[v].name}_A_seed{s}.joblib"); d = bw.data23(c.SETS[v]); J = k.Judge(d[d.split != "test"], k.F22, s, model=old.m); assert np.allclose(old.g.thr, J.recipe_limits, atol=1e-6); o = {}
            A.append(J.answers(J.ready(T["floored" if v == "candidate" else "plain"]), **o).assign(version=v, seed=s)); print(v, s, flush=True)
    A = pd.concat(A); A.to_csv(OUT / "answers_by_seed.csv", index=False); rows = []
    for v in ("V0", "V1", "candidate"):
        for m in M.itertuples():
            a = A[(A.version == v) & (A.id == m.id)]
            if len(a): o, f = c.majority(a.outcome), a.final.mode()[0]
            else: f = "no signal"; o = "right" if m.true == "Noise" else "unknown"
            rows.append(dict(version=v, id=m.id, true=m.true, rec=m.rec, f=m.f, snr=m.snr, obw=m.obw, carrier=m.carrier, final=f, top="" if a.top.dropna().empty else a.top.mode()[0], outcome=o))
    R = pd.DataFrame(rows); R.to_csv(OUT / "answers.csv", index=False); show(R)


def show(R):
    print(R.groupby(["true", "version"]).final.value_counts().to_string()); t = R[~R.true.isin(["3G", "silent carrier"])]; print(t.groupby(["version", "outcome"]).size().unstack(fill_value=0).to_string()); print((t.outcome == "right").groupby([t.true, t.version]).sum().unstack().to_string())


if __name__ == "__main__": globals()[sys.argv[1]]()
