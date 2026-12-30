"""Notebook 15: the new fingerprint checks on every signal we have: the new day, the older labelled recordings, simulated captures, GNU Radio and TorchSig."""
import sys, json, importlib, numpy as np, pandas as pd, tayf; sys.path.insert(0, "scripts/exp15")
from concurrent.futures import ProcessPoolExecutor
from tayf.dsp import fingerprints as fp
from tayf.ml import candidate as k
b = importlib.import_module("1_blind"); OUT = b.OUT


def all4(x, fs, off, bw, fc=None, gsm_any=True):
    """gsm_any: also outside the GSM bands (as if the signal were at 935.2 MHz), to look for false alarms."""
    fc_ = 935.2e6 - off if fc is None else fc; f = 935.2e6 if fc is None else fc + off; r = {}
    for n, g in (("voice", lambda: fp.voice_on_carrier(x, fs, off, bw)), ("gsm", lambda: fp.gsm_rate(x, fs, fc_, f, bw)), ("pilot", lambda: fp.fm_pilot(x, fs, off, bw)), ("umts", lambda: fp.umts_chip_rate(x, fs, off, bw))):
        q = g(); r[n], v = q["result"], q["value"] or {}; r |= {f"{n}_{a}": v.get(a) for a in ("carrier", "phase_rad", "strength", "phase_over_strength_db", "modulation", "keyed", "noise", "ratio", "offset_hz", "pilot_db") if a in v}
    return r


def day(a):
    n, m, j = a; x, fs, fc = b.load(j[1], j[2], j[3]); f = m["obw"] if m["found"] else j[5]; g = j[4] if j[0] in ("GMSK",) else None
    return dict(set="day", id=m["id"], true=j[0], **all4(x, fs, j[4] - fc, min(f, j[5] * 1.5), fc if j[0] == "GMSK" else None))


def sim(m): x, q = k.raw_of(m); return dict(set="simulated", id=m["id"], true=m["label"], snr=m["snr_db"], **all4(x, q["fs_hz"], q["offset_hz"], q["true_obw_hz"]))


def out(j): path, i, sid, source, kind, snr, fs, o = j; x = np.array(np.load(path, mmap_mode="r")[i]).astype(np.complex64); return dict(set=source, id=sid, true=kind, snr=snr, **all4(x, fs, 0., o))


def jobs(which):
    if which == "day": M = pd.read_csv(OUT / "signals.csv").to_dict("records"); return day, [(i, m, j) for i, (m, j) in enumerate(zip(M, b.jobs()))], 5
    if which == "sim": M = [json.loads(l) for l in open(k.d.EXP / "V2c" / "index.jsonl", encoding="utf-8")]; return sim, [m for m in M if m["split"] == "val" and not m["id"].endswith("-failed")][::2], 10
    J = []
    for g, n in (("gr", "GNU Radio"), ("ts", "TorchSig")): J += [(str(k.d.EXP / "outside" / f"{g}_x.npy"), i, f"{g}-{i}", n, q.label.split("@")[0].replace("AM-DSB", "AM"), q.snr_db, q.sample_rate_hz, q.obw99_hz) for i, q in enumerate(pd.read_csv(k.d.EXP / "outside" / f"{g}_meta.csv").itertuples())]
    return out, J, 10


if __name__ == "__main__":
    pd.set_option("display.width", 250); fn, J, w = jobs(sys.argv[1])
    with ProcessPoolExecutor(w) as ex: D = pd.DataFrame(ex.map(fn, J, chunksize=2))
    D.to_csv(OUT / f"checks_{sys.argv[1]}.csv", index=False)
    for c in ("voice", "gsm", "pilot", "umts"): print(D.groupby(["set", "true"])[c].value_counts().unstack(fill_value=0).to_string())
    print(D.groupby(["set", "true"]).voice_modulation.value_counts().to_string()) if "voice_modulation" in D else None
    print(D.groupby(["set", "true"])[[c for c in ("gsm_ratio", "pilot_pilot_db", "umts_ratio") if c in D]].max().round(1).to_string())
    if sys.argv[1] == "day": print(D[D.true.isin(["NBFM", "silent carrier", "GMSK", "3G"])].drop(columns=["set"]).dropna(axis=1, how="all").to_string())
