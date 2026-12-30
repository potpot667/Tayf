"""Modulation estimate for one Inspector capture (Phase 4 backend; no UI).

    classify_capture(x, fs, fc, f_center_hz, obw_hz, ...) -> dict

Order of evidence (strongest first):
  1. refusals - reasons the ML answer would not mean anything: no signal, LO (DC spike) inside the
     channel, channel narrower than 3x the signal (out of the example spec, e.g. Wi-Fi at 20 MS/s);
  2. rule     - a noise-like wideband signal (the Inspector's OFDM-like check) that the ML cannot
     take (out of spec) is reported as "Noise-like wideband" (OFDM or DSSS: the check cannot tell
     them apart), with Wi-Fi as a family hypothesis, marked as a rule;
  3. ML       - the frozen XGBoost on burst-aligned 4096-sample windows of the signal's channel,
     soft vote over the valid windows, Unknown below 0.6 confidence / 0.6 agreement
     (tayf.ml.signal_level; evaluation: tayf.ml.signal_eval, reports in data/ml/signal_eval_v2_burst);
     then the guard (signal_level.guard): a named class must be like its training examples (distance
     check, tayf.ml.ood) or it is withdrawn; with no class, the modulation FAMILY answers when its
     classes together pass the same 0.6 / 0.6 rule ("FSK family").
  4. checks   - independent physical fingerprints (tayf.dsp.verify): OFDM cyclic prefix, 802.11b
     Barker code, BLE packets with a valid CRC. A pass outranks 1-3 (status "verified"); a fail is
     never a veto (a short or weak capture can miss a fingerprint). FSK index: shown, never decides.
Signal families are added as HYPOTHESES only (labels.families_for), except a decoded BLE identity.

Every result carries a `status` the dashboard switches on (it never re-derives the decision):
  verified    - an independent check proved it (OFDM cyclic prefix, DSSS Barker code, BLE decode);
  identified  - the ML vote gave a class;            unknown     - the ML ran but is not sure enough;
  family      - a modulation family, not one class (e.g. "FSK family");
  rule        - the noise-like wideband rule;        no_signal   - no usable signal (Inspector or windows);
  refused     - out of spec / LO in the channel;     unavailable - no model file;
  error / off - set by the session manager (classifier failed / switched off).
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..dsp.preprocess import CLASSIFIER_V1, cut
from ..paths import ML_DIR
from . import signal_level as sl
from . import ood as ood_mod
from .labels import MOD_FAMILIES, families_for
from .real import CHANNEL_RATIO

MODEL_NAME = "xgb_synthetic_v1"
MODEL_PATH = ML_DIR / "models" / f"{MODEL_NAME}.joblib"
MAX_CAPTURE_S = 1.0           # of the capture used for classification (longer for narrow signals, see below)
MAX_SAMPLES = 20_000_000
MAX_WINDOWS = 32              # signal_eval: no confident errors from 10 windows up; features cost ~10 ms each
NOISE_LIKE_WIDEBAND = "Noise-like wideband"
USE_CHECKS = True              # independent checks (tayf.dsp.verify); False only for evaluation runs
USE_FINGERPRINTS = True        # ... and the ones of tayf.dsp.fingerprints (GSM, 3G, FM pilot, voice on a carrier); False = as before 2026-12-28
USE_GUARD = True               # distance check + family level (signal_level.guard); False only for evaluation runs
LO_GUARD_FRAC = 0.002          # of the sample rate, around the LO (as tayf.ml.real.check)


@lru_cache(maxsize=2)
def load_model(path: str = str(MODEL_PATH)):
    """The frozen window-level model (fitted once on synthetic train; see signal_eval.frozen_models).
    None if the file is missing - the app never trains on its own."""
    p = Path(path)
    if not p.exists():
        return None
    import joblib
    m = joblib.load(p)
    if hasattr(m, "est") and hasattr(m.est, "n_jobs"):
        m.est.set_params(n_jobs=1)
    return m


def channel(x: np.ndarray, fs: float, offset_hz: float, fs_out: float, notch_offsets=(),
            half_hz: float = sl.NOTCH_HALF_HZ, seed: int = 0) -> tuple[np.ndarray, float]:
    """The signal's channel at ~fs_out with a flat floor to its edges (as real.flat_channel: an FFT
    cut, no taper), fast: the capture is cut to an FFT-friendly length, the channel length is a
    fast length >= SNIPPET_LEN, and receiver lines (notch_offsets, relative to the channel centre)
    are replaced by noise in the same spectrum (sl.notch_lines, without a second FFT)."""
    return cut(x, fs, offset_hz, CLASSIFIER_V1, fs_out=fs_out, notch_offsets=notch_offsets, notch_half_hz=half_hz, seed=seed)


STATUSES = ("verified", "identified", "family", "unknown", "rule", "no_signal", "refused", "unavailable", "error", "off")


def _result(decision: str | None, basis: str, evidence: str, status: str, **kw) -> dict:
    out = {"decision": decision, "status": status, "basis": basis, "evidence": evidence, "model": None,
           "confidence": None, "agreement": None, "runner_up": None, "runner_up_conf": None, "votes": {},
           "mean_proba": {}, "n_windows": 0, "n_valid": 0, "window_mode": None, "oversampling": None,
           "families": [], "level": None, "mod_family": None, "family_conf": None, "family_agreement": None,
           "ood": None, "checks": [], "verified": [], "ms": {},
           "reason": None, "distances": None, "windows": [], "preprocessing": None, "estimate": None}
    out.update(kw)
    return out


def classify_capture(x: np.ndarray, fs: float, fc: float, f_center_hz: float, obw_hz: float,
                     signal_found: bool = True, noise_like: bool = False, profile: dict | None = None,
                     model=None, raw_lo: bool = True, width_hz: float | None = None, checks: bool | None = None,
                     active: tuple | None = None) -> dict:
    """The ML / rule estimate (_estimate), then the independent checks (_apply_checks): a check that
    passes outranks the estimate; a check that fails changes nothing. `estimate` keeps the answer from
    before the checks, so the two are never confused. active = the selected signal's own activity,
    (slot length in s, bool per slot), to place each check's evidence against it (dsp.evidence)."""
    use = USE_CHECKS if checks is None else checks
    ready = None
    if use and signal_found and obw_hz and obw_hz > 0:     # the checks do not need the estimate: both at the same time
        ready = _start_checks(x, fs, fc, f_center_hz, min(obw_hz, width_hz) if width_hz else obw_hz)
    res = _estimate(x, fs, fc, f_center_hz, obw_hz, signal_found, noise_like, profile, model, raw_lo, width_hz)
    res["estimate"] = {k: res[k] for k in ("decision", "status", "basis", "evidence", "reason")}
    if ready is not None:
        obw = min(obw_hz, width_hz) if width_hz else obw_hz
        res = _apply_checks(res, x, fs, fc, f_center_hz, obw, active, ready)
    return res


def _estimate(x: np.ndarray, fs: float, fc: float, f_center_hz: float, obw_hz: float,
              signal_found: bool = True, noise_like: bool = False, profile: dict | None = None,
              model=None, raw_lo: bool = True, width_hz: float | None = None) -> dict:
    """Modulation estimate for the signal at f_center_hz (absolute, Hz) with occupied bandwidth
    obw_hz, from a capture x (complex, sample rate fs, centred on fc). raw_lo=False for captures
    with no HackRF DC spike at fc (e.g. an already-channelized recording). width_hz = the width the
    user selected: the measured OBW is capped at it (a receiver spur or a neighbour at the edge of
    the analysed band inflates the 99 % OBW; the user's selection is what is to be classified)."""
    t0 = time.perf_counter()
    if not signal_found or not obw_hz or obw_hz <= 0:
        return _result(sl.UNKNOWN, "no reliable signal found by the Inspector", "none", "no_signal", reason="not_present")
    if width_hz:
        obw_hz = min(obw_hz, width_hz)
    over = fs / obw_hz                                   # best channel ratio the capture allows
    if over < sl.MIN_OVERSAMPLING:
        if noise_like:
            # the Inspector's noise-like check cannot tell OFDM from DSSS (802.11b): say only what it shows
            # the family registry names Wi-Fi by its OFDM PHY; the rule cannot tell OFDM from DSSS (802.11b)
            fams = ["Wi-Fi (OFDM or DSSS)" if f.name == "Wi-Fi (OFDM)" else f.name
                    for f in families_for("OFDM", f_center_hz, obw_hz)]
            return _result(NOISE_LIKE_WIDEBAND, f"rule: noise-like wideband signal (Inspector), {obw_hz / 1e6:.1f} MHz "
                                                f"wide (OFDM or DSSS); too wide for the ML model at this sample rate "
                                                f"({over:.1f}x)", "rule", "rule", oversampling=round(over, 2), families=fams, reason="out_of_spec")
        return _result(sl.UNKNOWN, f"out of spec: the capture is only {over:.1f}x the signal width "
                                   f"(the model needs >= {sl.MIN_OVERSAMPLING:.0f}x)", "none", "refused", oversampling=round(over, 2), reason="out_of_spec")
    ratio = min(CHANNEL_RATIO, over)
    half = ratio * obw_hz / 2
    if raw_lo and abs(f_center_hz - fc) < half + LO_GUARD_FRAC * fs:
        return _result(sl.UNKNOWN, "the signal's channel contains the LO (HackRF DC spike): tune "
                                   f"{(half + LO_GUARD_FRAC * fs) / 1e3:.0f} kHz or more away and inspect again", "none", "refused",
                       oversampling=round(ratio, 2), reason="lo_in_channel")
    own = model is None
    model = model if model is not None else load_model()
    guard = ood_mod.load(MODEL_NAME) if own and USE_GUARD else None
    if model is None:
        return _result(sl.UNKNOWN, f"model file missing ({MODEL_PATH.name})", "none", "unavailable", reason="no_model")
    fs_out = ratio * obw_hz
    # at least MAX_CAPTURE_S, longer for narrow signals (a window of a 3 kHz signal is ~0.3 s), at most
    # what 32 windows need and MAX_SAMPLES
    need_s = MAX_WINDOWS * sl.SNIPPET_LEN / fs_out
    x = x[:int(min(MAX_SAMPLES, fs * max(MAX_CAPTURE_S, need_s)))]
    lines = sl.receiver_lines(f_center_hz - fs_out / 2, f_center_hz + fs_out / 2, profile)
    y, fsc = channel(x, fs, f_center_hz - fc, fs_out, [l - f_center_hz for l in lines])
    t1 = time.perf_counter()
    res, ms = sl.classify_channel(model, y, fsc, selection="burst", oversampling=fsc / obw_hz,
                                  max_windows=MAX_WINDOWS, ood=guard, guarded=USE_GUARD)
    mode = ms.pop("window_mode", None)
    ms = {"channel_ms": round((t1 - t0) * 1e3, 1), **{k: round(v, 1) for k, v in ms.items()},
          "all_ms": round((time.perf_counter() - t0) * 1e3, 1)}
    d = res.as_dict()
    status = sl.status_of(res)       # no_signal: the Inspector saw something, but no analysis window holds a usable signal
    named = MOD_FAMILIES[d["family"]] if status == "family" else (d["decision"],) if status == "identified" else ()
    fams = list(dict.fromkeys(f.name for m in named if m != sl.NOISE for f in families_for(m, f_center_hz, obw_hz)))
    if d["ood"] is None and own and USE_GUARD and status in ("identified", "family", "unknown") and d["decision"] != sl.NOISE:
        d["ood"] = {"checked": False, "ok": True, "note": "distance check unavailable (no guard file)"}
    return _result(d["decision"], d["basis"] if d["basis"] != "vote" else
                   f"{d['n_valid']} of {d['n_windows']} windows voted, {int(100 * (d['agreement'] or 0))} % agree",
                   "rule" if status == "no_signal" else ("ml" if d["model_top"] else "none"), status,
                   model=MODEL_NAME, mean_proba={k: round(v, 4) for k, v in sorted(d["mean_proba"].items(), key=lambda kv: -kv[1])}, confidence=d["confidence"], agreement=d["agreement"], runner_up=d["runner_up"],
                   runner_up_conf=d["runner_up_conf"], votes=d["votes"], n_windows=d["n_windows"], n_valid=d["n_valid"],
                   model_top=d["model_top"], window_mode=mode, oversampling=round(fsc / obw_hz, 2),
                   lines_notched_hz=lines, families=fams, level=d["level"], mod_family=d["family"],
                   family_conf=d["family_conf"], family_agreement=d["family_agreement"], ood=d["ood"], ms=ms,
                   reason=d["reason"], distances=d["distances"], windows=d["per_window"],
                   preprocessing={"channel": CLASSIFIER_V1.id, "rate_hz": round(fsc, 3), "samples": int(len(y)),
                                  "capture_s": round(len(x) / fs, 4), "lines_replaced_hz": lines, "window": sl.SNIPPET_LEN})


# ------------------------------------------------------------------ independent checks (step 4)
VERIFIED_NAMES = {("OFDM",): "OFDM", ("DSSS",): "DSSS (802.11b)", ("DSSS", "OFDM"): "OFDM + DSSS", ("GFSK",): "GFSK",
                  ("WCDMA",): "WCDMA (3G)", ("carrier",): "Unmodulated carrier"}


_CHECKS = ThreadPoolExecutor(4, thread_name_prefix="tayf-check")


def _voice(fp, x, fs, off, f_center_hz, obw_hz) -> dict:
    """In the FM broadcast band a quiet station is narrow for a moment and passes as a two-way radio: there only "carrier" counts."""
    c = fp.voice_on_carrier(x, fs, off, obw_hz)
    if c["result"] == "pass" and fp.FM_BAND[0] <= f_center_hz <= fp.FM_BAND[1] and c["value"]["modulation"] != "carrier":
        c = {**c, "result": "fail", "where": None, "evidence": c["evidence"] + "; in the FM broadcast band this is not proof of a two-way radio"}
    return c


def _start_checks(x, fs, fc, f_center_hz, obw_hz) -> list:
    """Every check, running at the same time: [(name, its future)] in the order they are listed."""
    from ..dsp import fingerprints as fp
    from ..dsp import verify as vf
    off = f_center_hz - fc
    jobs = [("OFDM cyclic prefix", lambda: vf.ofdm_cyclic_prefix(x, fs, off, obw_hz)), ("DSSS Barker code", lambda: vf.dsss_barker(x, fs, off, obw_hz)),
            ("BLE decode", lambda: vf.ble_identity(x, fs, fc, f_center_hz))]
    if USE_FINGERPRINTS:
        jobs += [("GSM symbol rate", lambda: fp.gsm_rate(x, fs, fc, f_center_hz, obw_hz)), ("3G chip rate", lambda: fp.umts_chip_rate(x, fs, off, obw_hz)),
                 ("FM stereo pilot", lambda: fp.fm_pilot(x, fs, off, obw_hz)), ("FM undone by its own audio", lambda: fp.fm_undo(x, fs, off, f_center_hz, obw_hz)),
                 ("Voice on a carrier", lambda: _voice(fp, x, fs, off, f_center_hz, obw_hz))]
    return [(name, _CHECKS.submit(run)) for name, run in jobs]


def _apply_checks(res: dict, x, fs, fc, f_center_hz, obw_hz, active=None, ready=None) -> dict:
    from ..dsp import evidence as ev
    from ..dsp import verify as vf
    from .labels import mod_family
    t0 = time.perf_counter()
    off = f_center_hz - fc
    checks = []
    for name, run in ready or _start_checks(x, fs, fc, f_center_hz, obw_hz):
        try:
            checks.append(run.result())
        except Exception as e:                               # a check that crashes says nothing, and stops no other
            checks.append({"check": name, "result": "inconclusive", "value": None, "evidence": f"check failed: {e}", "error": str(e)})
    for c in checks:                                         # where the evidence lies, against the selected signal
        if c.get("where"):
            c["where"] = ev.to_absolute(c["where"], fc)
            c["association"] = ev.associate(c["where"], f_center_hz, obw_hz, active)
    passed = {c["check"] for c in checks if c["result"] == "pass"}
    proves = {"OFDM cyclic prefix": "OFDM", "DSSS Barker code": "DSSS", "BLE decode": "GFSK", "GSM symbol rate": "GMSK", "3G chip rate": "WCDMA", "FM stereo pilot": "WBFM", "FM undone by its own audio": "WBFM"}
    said = {c["value"]["modulation"] for c in checks if c["check"] == "Voice on a carrier" and c["result"] == "pass"}
    proved = sorted({proves[c] for c in passed if c in proves} | said)
    fsk_shown = "GFSK" in proved or mod_family(res.get("decision") or "") == "FSK" or res.get("mod_family") == "FSK"
    if fsk_shown and obw_hz > 0:
        try:
            y, fsc = channel(x[:int(min(MAX_SAMPLES, fs * 1.0))], fs, off, CHANNEL_RATIO * obw_hz)
            checks.append(vf.fsk_index(y, fsc))
        except Exception as e:
            checks.append({"check": "FSK index", "result": "inconclusive", "value": None, "evidence": f"failed: {e}", "error": str(e)})
    res = dict(res)
    res["checks"] = checks
    res.setdefault("ms", {})["checks_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
    if not proved:
        return res
    name = VERIFIED_NAMES.get(tuple(proved), " + ".join(proved))
    before = res.get("decision") if res.get("status") in ("identified", "family", "rule") else None
    fams = []
    for c in checks:
        if c["result"] != "pass":
            continue
        if c["check"] == "BLE decode":
            fams.append(f"Bluetooth LE (decoded: {c['value']['packets_crc_ok']} packets, CRC OK)")
        elif c["check"] == "DSSS Barker code":
            fams.append("Wi-Fi 802.11b (Barker code at 11 Mchip/s)")
        elif c["check"] == "OFDM cyclic prefix":
            sysname = c["value"]["system"]
            fams.append(f"{sysname} (symbol {c['value']['lag_us']} us)" if "Wi-Fi" not in sysname or
                        2.4e9 <= f_center_hz <= 7.2e9 else f"OFDM with {sysname} numerology")
    fams += [{"GMSK": "GSM", "WCDMA": "3G (UMTS)", "WBFM": "FM broadcast (stereo)" if "FM stereo pilot" in passed else "FM broadcast (no stereo pilot: mono)", "NBFM": "Two-way radio, voice", "AM": "AM voice",
              "carrier": "Transmitter on, nothing said (or a receiver spur)"}[p] for p in proved if p in ("GMSK", "WCDMA", "WBFM", "NBFM", "AM", "carrier")]
    fams += ["802.11b DSSS packets also on the channel (other transmitters)" for c in checks if c["result"] == "present"]
    basis = "; ".join(c["evidence"] for c in checks if c["result"] == "pass")
    if before and before not in proved and before != name:
        basis += f" (the {'rule' if res['status'] == 'rule' else 'model'} said {before}; the check outranks it)"
    res.update(decision=name, status="verified", evidence="check", basis=basis, verified=proved, families=fams)
    return res
