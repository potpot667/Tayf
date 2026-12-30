"""Dataset V1b = V1 with one more change: what the narrow-FM radios (NBFM) transmit. Test code: production never imports it.

Same method as V1 (dataset_v1): V0's random draws are replayed, its narrow-FM signal is thrown away and a handheld radio takes its
place. Strength, relative offset, noise and receiver settings stay V0's. The other 11 classes are V1's files, byte for byte.

    python -m tayf.ml.dataset_v1b --pilot     # 200 examples (10 groups) in data/ml/v1b_pilot, with checks
    python -m tayf.ml.dataset_v1b             # all 2000 in data/ml/synthetic_v1b, with checks

There is no real narrow-FM recording yet. The radio follows data sheets (peak swing 2.5 / 4 / 5 kHz for 12.5 / 20 / 25 kHz channels,
audio 300-3000 Hz rising 6 dB per octave); the squelch-tone level (10-20 % of the peak) and the mix of contents are assumptions."""
from __future__ import annotations

import csv
import json
import shutil
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal as sps

from . import dataset_v1 as v
from . import synth
from .dataset import META_COLUMNS, _seed
from .features import FEATURE_NAMES, extract
from .spec import SNIPPET_LEN, SYNTH_GROUP_SIZE, ExampleMeta, split_of

LABEL = "NBFM"
OUT, PILOT = v.ML / "synthetic_v1b", v.ML / "v1b_pilot"
FS0, FA = 64e3, v.FA
CHANNELS = {12.5: (2.5e3, .60), 20.0: (4e3, .12), 25.0: (5e3, .28)}        # channel kHz: (peak swing Hz, share)
CONTENT = {"speech": .82, "tone": .10, "key held, nobody speaks": .08}
MIN_OBW, MIN_WINDOW = 2.5e3, 1 / 3                                         # a bare carrier is not narrow FM: see handheld() and example()
CARSON = {12.5: 11.2e3, 20.0: 16e3, 25.0: 16e3}                            # licensed bandwidths of voice FM (11K2F3E, 16K0F3E)


# ------------------------------------------------------------------ the radio
def _filt(a, lo, hi):
    f = np.fft.rfftfreq(len(a), 1 / FA)
    return np.fft.irfft(np.fft.rfft(a) / np.sqrt(1 + (lo / np.maximum(f, 1)) ** 8) / np.sqrt(1 + (f / hi) ** 24), len(a))


def handheld(rng) -> tuple[np.ndarray, float, dict]:
    """Four seconds of a handheld radio with the key pressed: clean I/Q at FS0, its rate, everything that was drawn."""
    n = int(v.SECONDS * FA); t = np.arange(n) / FA
    ch = float(rng.choice(list(CHANNELS), p=[p for _, p in CHANNELS.values()])); peak = CHANNELS[ch][0]
    what = str(rng.choice(list(CONTENT), p=list(CONTENT.values())))
    tone_hz = float(rng.uniform(67, 254)) if rng.random() < .6 else 0.
    tone_dev = peak * float(rng.uniform(.10, .20)) if tone_hz else 0.
    room, top = peak - tone_dev, float(rng.uniform(2.7e3, 3.4e3))
    noise = v._rms(v._band(rng.standard_normal(n), 100, rng.uniform(400, 4000)))      # surroundings: wind, street, engine
    if what == "speech":
        ambient = float(rng.uniform(-40, -12)); a = v._speech(rng, n) + noise * 10 ** (ambient / 20); drive = float(rng.uniform(-8, 12))
    elif what == "tone":                                                   # call melody, whistle, roger beep
        k = int(rng.integers(1, 9)); f0 = rng.uniform(400, 2500, k); step = rng.uniform(.08, .5)
        f = f0[(t / step).astype(int) % k]; ambient = float(rng.uniform(-45, -25))
        a = np.sqrt(2) * np.sin(2 * np.pi * np.cumsum(f) / FA) + noise * 10 ** (ambient / 20); drive = float(rng.uniform(-10, 4))
    else:
        ambient = 0.; a = noise; drive = float(rng.uniform(-16, 0))
    f = np.fft.rfftfreq(n, 1 / FA)
    a = v._rms(np.fft.irfft(np.fft.rfft(_filt(a, 300, top)) * f / 1000, n))           # 6 dB per octave
    a = a * 10 ** (drive / 20)                                             # how loud the microphone drives the limiter (0 dB = rms at the limit)
    a = _filt(a / (1 + np.abs(a) ** 6) ** (1 / 6), 250, top)               # limiter, then the splatter filter
    while True:
        msg = sps.resample_poly(a, int(FS0 // FA), 1) * room; m = np.abs(msg).max()
        msg = msg * min(1., room / m)                                      # the filter overshoots a little: turn down, do not cut
        T = np.arange(len(msg)) / FS0
        msg = msg + tone_dev * np.sin(2 * np.pi * tone_hz * T + rng.uniform(0, 6.28))
        x = np.exp(2j * np.pi * np.cumsum(msg) / FS0); obw = synth.obw99(x, FS0)
        if obw >= MIN_OBW:
            break
        a = a * 1.25; drive += 1.94                                        # almost no modulation: louder, until it is a signal with a width
    return x, FS0, dict(channel_khz=ch, peak_limit_hz=peak, content=what, squelch_tone_hz=tone_hz, squelch_tone_dev_hz=tone_dev, audio_top_hz=top, ambient_db=ambient,
                        drive_db=drive, pre_emphasis="6 dB/octave", swing_rms_hz=float(np.std(msg)), swing_peak_hz=float(np.abs(msg).max()), station_obw_hz=obw)


# ------------------------------------------------------------------ one example: V0's draws, the radio's signal
def example(i: int, seed: int = 0):
    """(received window complex64 unit rms, clean I/Q around it, metadata) of NBFM example i."""
    group = f"syn-{LABEL}-{i // SYNTH_GROUP_SIZE:03d}"
    imp, s = synth.group_impairments(np.random.default_rng(_seed(seed, group, 0))), _seed(seed, LABEL, i)
    source_seed = zlib.crc32(f"v1b-nfm-{seed}-{i}".encode()); keep, original = {}, synth.GENERATORS[LABEL]

    def replacement(rng):
        old = original(rng); ratio = old.fs / synth.obw99(old.x, old.fs)   # V0's draws and its channel width relative to the signal
        x, fs0, par = handheld(np.random.default_rng(source_seed)); obw = par["station_obw_hz"]
        m = int(round(len(x) * ratio * obw / fs0)); m += m % 2
        y, fs = v._resample(x, m), fs0 * m / len(x)
        r = np.random.default_rng([source_seed, 1])
        for tries in range(1, 41):                                         # a window in a pause holds a bare carrier: look elsewhere
            at = int(r.integers(0, len(y) - SNIPPET_LEN))
            if synth.obw99(y[at:at + SNIPPET_LEN], fs) >= MIN_WINDOW * obw:
                break
        a = int(np.clip(at - r.integers(0, v.KEEP), 0, max(0, len(y) - v.KEEP))); a = max(a, at + SNIPPET_LEN - v.KEEP)
        clean = y[a:a + v.KEEP]
        keep.update(clean=clean, fs=fs)
        par.update(source_id=f"nfm-radio-{i:05d}", source_seed=source_seed, channel_ratio=float(ratio), clean_start=at - a, window_tries=tries)
        return synth.Clean(clean[at - a:at - a + SNIPPET_LEN].copy(), fs, np.ones(SNIPPET_LEN, bool), par)

    synth.GENERATORS[LABEL] = replacement                                  # only for this call, only in this process
    try:
        y, m = synth.make_example(LABEL, np.random.default_rng(s), imp=imp)
    finally:
        synth.GENERATORS[LABEL] = original
    y = y / np.sqrt(np.mean(np.abs(y) ** 2) + 1e-30)
    meta = ExampleMeta(id=f"v1b-{LABEL}-{i:05d}", source="synthetic", label=LABEL, group=group, split=split_of(group), seed=s,
                       **{k: m[k] for k in ("fs_hz", "n", "snr_db", "obw_hz", "level_dbfs", "airtime", "params", "impairments")}).to_dict()
    meta.update(source_id=f"nfm-radio-{i:05d}", replaces=f"syn-{LABEL}-{i:05d}", clean_fs_hz=keep["fs"], clean_samples=len(keep["clean"]))
    return y, keep["clean"], meta


def _job(i):
    y, clean, meta = example(i)
    iq = np.stack([y.real, y.imag], 1).astype(np.float16)
    f = extract(iq[:, 0].astype(np.float32) + 1j * iq[:, 1].astype(np.float32), meta["fs_hz"])
    return iq, np.round(np.stack([clean.real, clean.imag], 1) / 1.2 * 32767).astype(np.int16), meta, [f[k] for k in FEATURE_NAMES]


def build(out: Path, ids, workers: int = 12) -> None:
    from .feature_eval import pmap
    ids, t0 = list(ids), time.time(); (out / "clean").mkdir(parents=True)
    iq = np.lib.format.open_memmap(out / "iq_NBFM.npy", "w+", np.float16, (len(ids), SNIPPET_LEN, 2))
    cl = np.lib.format.open_memmap(out / "clean" / "clean_NBFM.npy", "w+", np.int16, (len(ids), v.KEEP, 2)); metas, rows = [], []
    for a in range(0, len(ids), 400):
        for k, (y, c, m, f) in enumerate(pmap(_job, ids[a:a + 400], workers, 5)):
            iq[a + k] = y; cl[a + k, :len(c)] = c; metas.append(m); rows.append(f)
        print(f"{len(metas)}/{len(ids)} ({time.time() - t0:.0f} s)", flush=True)
    iq.flush(); cl.flush()
    (out / "nbfm_index.jsonl").write_text("".join(json.dumps(m) + "\n" for m in metas), encoding="utf-8")
    with open(out / "nbfm_features.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(META_COLUMNS + FEATURE_NAMES)
        for m, r in zip(metas, rows):
            w.writerow([m.get(c) for c in META_COLUMNS] + [f"{q:.6g}" for q in r])


def assemble(out: Path) -> None:
    """V1's other classes copied byte for byte; index and features keep V1's lines, only the NBFM ones are new."""
    for p in v.V1.glob("iq_*.npy"):
        if p.name != "iq_NBFM.npy":
            shutil.copyfile(p, out / p.name)
    for name, fresh, mine in (("index.jsonl", (out / "nbfm_index.jsonl").open(encoding="utf-8", newline=""), lambda l: '"label": "NBFM"' in l),
                              ("features.csv", (out / "nbfm_features.csv").open(encoding="utf-8", newline=""), lambda l: l.startswith("syn-NBFM-"))):
        new = fresh.readlines(); fresh.close(); new = iter(new[1:] if name.endswith("csv") else new)
        with open(v.V1 / name, encoding="utf-8", newline="") as fh:
            old = fh.readlines()
        with open(out / name, "w", encoding="utf-8", newline="") as fh:
            fh.writelines(next(new) if mine(l) else l for l in old)
    shutil.copyfile(__file__, out / "generator_dataset_v1b.py")
    info = json.loads((v.V1 / "info.json").read_text())
    info.update(dataset="synthetic_v1b", dataset_version="1.2-fm-nfm", based_on="synthetic_v1_1fm", only_change="NBFM: handheld radio with speech, limiter, pre-emphasis, squelch tone",
                created=time.strftime("%Y-%m-%dT%H:%M:%S"), clean="clean/clean_NBFM.npy, as in V1; the clean WBFM stations stay in synthetic_v1_1fm/clean",
                v1_sha256={p.name: v.sha256(p) for p in sorted(v.V1.iterdir()) if p.is_file()},
                sha256={str(p.relative_to(out)).replace("\\", "/"): v.sha256(p) for p in sorted(out.rglob("*")) if p.is_file() and p.name != "info.json" and "checks" not in p.parts})
    (out / "info.json").write_text(json.dumps(info, indent=2))


# ------------------------------------------------------------------ checks: limits written before the first pilot was made
LIMITS = dict(over_hz=30, bandwidth=1.0, above_audio_db=-25, tone_found=95, carrier_like=10, fsk=5)


def _measure(j):
    folder, row, m = j
    a = np.load(folder / "clean" / "clean_NBFM.npy", mmap_mode="r")[row][:m["clean_samples"]].astype(np.float32) / 32767 * 1.2; x, fs, p = a[:, 0] + 1j * a[:, 1], m["clean_fs_hz"], m["params"]
    f = np.angle(x[1:] * np.conj(x[:-1])) * fs / 2 / np.pi
    q, d = sps.welch(f, fs, nperseg=min(len(f), int(fs * .5))); band = lambda lo, hi: float(d[(q >= lo) & (q < hi)].sum())
    k = np.flatnonzero((q > 60) & (q < 262)); best = q[k[d[k].argmax()]]
    w = f[:len(f) // int(.005 * fs) * int(.005 * fs)].reshape(-1, int(.005 * fs))
    return dict(id=m["id"], content=p["content"], channel_khz=p["channel_khz"], peak=float(np.abs(f).max()), over=float(p["swing_peak_hz"] - p["peak_limit_hz"]), obw=p["station_obw_hz"], tone=p["squelch_tone_hz"],
                tone_found=abs(best - p["squelch_tone_hz"]) < 4 if p["squelch_tone_hz"] else None, above=10 * np.log10(band(4000, fs / 2) / band(250, 3500) + 1e-9), window_share=m["obw_hz"] / p["station_obw_hz"], index=p["swing_peak_hz"] / p["audio_top_hz"],
                **{f"swing{q_}": float(np.percentile(np.sqrt(np.mean((w - w.mean(1, keepdims=True)) ** 2, 1)), q_)) for q_ in (5, 50, 95)})


def windows(folder: Path) -> pd.DataFrame:
    """22 features of V0, V1b and the outside software's narrow FM, with the frozen model's answer as a measuring instrument."""
    from .classify import load_model
    from .train import CLASSIFIER_FEATURES as CF
    a = pd.read_csv(v.V0 / "features.csv"); a = a[a.label == LABEL].assign(source="V0"); b = pd.read_csv(folder / "nbfm_features.csv").assign(source="V1b")
    a = a[a.id.str[-5:].isin(b.id.str[-5:])]                               # the same examples: a small pilot has a smaller spread than 2000 windows
    o = pd.read_csv(v.ML / "dataset_design" / "pilot_features.csv"); o = o[o.native == "NBFM"].rename(columns={"snr": "snr_db"})
    d = pd.concat([a, b, o])[["source", "snr_db", *CF]]; m = load_model()
    d["model says"] = m.classes_[m.predict_proba(d[CF].to_numpy(np.float32)).argmax(1)]
    return d.reset_index(drop=True)


def check(folder: Path) -> pd.DataFrame:
    from .dataset_v1_checks import SNR
    from .feature_eval import pmap
    from .train import CLASSIFIER_FEATURES as CF
    M = [json.loads(l) for l in open(folder / "nbfm_index.jsonl", encoding="utf-8")]; L, rows = LIMITS, []
    S = pd.DataFrame(pmap(_measure, [(folder, i, m) for i, m in enumerate(M)], 8, 10)); D = windows(folder); hi = D[D.snr_est_db.between(*SNR)]
    old = {m["id"]: m for m in map(json.loads, open(v.V0 / "index.jsonl", encoding="utf-8")) if m["label"] == LABEL}; P = [(old[m["replaces"]], m) for m in M]
    same = all(a[k] == b[k] for a, b in P for k in ("snr_db", "level_dbfs", "seed", "group", "split", "n", "airtime")) and all(a["impairments"][k] == b["impairments"][k] for a, b in P for k in ("tilt_db", "linewidth_hz", "spur", "spur_rel_db", "compression", "compression_db")) \
        and all(abs(a["impairments"]["cfo_hz"] / a["obw_hz"] - b["impairments"]["cfo_hz"] / b["obw_hz"]) <= .055 / a["obw_hz"] + .055 / b["obw_hz"] for a, b in P)
    F = []
    for r in ("GNU Radio", "TorchSig"):
        g = hi[hi.source == r]
        for c in CF[1:]:
            iq = max(g[c].quantile(.75) - g[c].quantile(.25), 1e-6)
            for s in ("V0", "V1b"):
                a = hi[hi.source == s][c]; F.append(dict(against=r, feature=c, source=s, gap=abs(a.median() - g[c].median()) / iq, covered=100 * g[c].between(*a.quantile([.01, .99])).mean()))
    F = pd.DataFrame(F); t = F[F.against == "GNU Radio"].groupby("source").agg(gap=("gap", "median"), covered=("covered", "mean")); add = lambda c, v0, v1, l, ok: rows.append(dict(check=c, V0=v0, V1b=v1, limit=l, passed=bool(ok)))
    add("swing beyond the channel's limit, worst, Hz", None, S.over.max(), "<= 30", S.over.max() <= L["over_hz"])
    r = (S.obw / S.channel_khz.map(CARSON)).max(); add("bandwidth / licensed bandwidth, worst", None, r, "<= 1", r <= L["bandwidth"])
    add("audio above 4 kHz against 250-3500 Hz, middle, dB", None, S.above.median(), "<= -25", S.above.median() <= L["above_audio_db"])
    q = 100 * S.tone_found.dropna().astype(float).mean(); add("squelch tone found where sent, %", None, q, ">= 95", q >= L["tone_found"])
    q = hi.groupby("source").carrier_frac.apply(lambda s: 100 * (s > .95).mean()); add("windows that are nearly a bare carrier, %", q["V0"], q["V1b"], "<= 10", q["V1b"] <= L["carrier_like"])
    q = hi.groupby("source")["model says"].apply(lambda s: 100 * s.isin(["2FSK", "OOK"]).mean()); add("windows the frozen model calls 2FSK or OOK, %", q["V0"], q["V1b"], "<= 5", q["V1b"] <= L["fsk"])
    add("features against GNU Radio: typical distance", t.gap["V0"], t.gap["V1b"], "not above V0", t.gap["V1b"] <= t.gap["V0"]); add("features against GNU Radio: values covered, %", t.covered["V0"], t.covered["V1b"], "not below V0", t.covered["V1b"] >= t.covered["V0"])
    add("strength, offset, receiver as in V0", None, float(same), "all identical", same)
    src = pd.DataFrame(M).groupby("source_id").split.nunique(); add("sources used twice or in two splits", None, len(M) - len(src) + int((src > 1).sum()), "0", len(src) == len(M))
    J = pd.DataFrame(rows); out = folder / "checks"; out.mkdir(exist_ok=True)
    for n, q in (("signals", S), ("windows", D), ("features", F), ("verdict", J)):
        q.to_csv(out / f"{n}.csv", index=False)
    return J


def main():
    import sys
    pd.set_option("display.width", 200, "display.max_colwidth", 80)
    folder, ids = (PILOT, [g * SYNTH_GROUP_SIZE + k for g in v.PILOT_GROUPS for k in range(SYNTH_GROUP_SIZE)]) if "--pilot" in sys.argv else (OUT, range(2000))
    if "--check" not in sys.argv:
        if folder.exists():
            raise SystemExit(f"{folder} exists already: nothing was changed")
        build(folder, ids)
        if folder == OUT:
            assemble(folder)
    J = check(folder); print(J.round(2).to_string()); print("ALL PASSED" if J.passed.all() else f"{(~J.passed).sum()} FAILED")


if __name__ == "__main__":
    main()
