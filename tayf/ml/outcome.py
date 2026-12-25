"""The outcome of one inspection, with separate questions answered separately (schema 2).

  processing      did every step run?                complete / partial / failed (+ which step, which error)
  acquisition     were the samples good?             good / degraded / unknown (tayf.core.quality)
  presence        is there a signal?                 present / not_detected / undetermined
  classification  what is it, and who says so?       class / family / rule / none / not_attempted / failed
  uncertainty     why no answer, what to beware of   resolved / unresolved / not_applicable + reason codes
  evidence        ml, distance, verification         three independent blocks, never blended into one score

Why: the older `modulation.status` is one word for all of these. "Unknown" meant an unsure model, a
crashed classifier or a refused capture; "Noise" was also the answer for a signal the Inspector had
measured but in which no window was usable. Here a crash is never uncertainty, uncertainty is never
absence, and absence is "not detected" (the capture shows none above its sensitivity), not proof.

`modulation` stays as it was (the frozen baseline and what the dashboard reads); this block restates
it and adds what it dropped. No threshold lives here: nothing in this module decides anything.
"""
from __future__ import annotations

from ..core.quality import touched

SCHEMA = 2

REASONS = {
    "not_present": "no signal detected, nothing to classify",
    "switched_off": "the modulation estimate is switched off",
    "no_model": "the model file is missing",
    "out_of_spec": "the capture is less than 3x as wide as the signal: outside what the model was trained on",
    "lo_in_channel": "the receiver's DC spike lies inside the signal's channel",
    "no_window": "the capture is shorter than one analysis window",
    "no_usable_window": "a signal was measured, but no single analysis window holds it 6 dB over the noise",
    "few_windows": "too few usable windows for a vote",
    "low_score": "the mean probability of the best class is below the limit",
    "windows_disagree": "the windows do not agree on a class",
    "unlike_training": "not clearly nearer the named class than another one (relative distance)",
    "model_says_noise": "the model calls the signal noise although the Inspector measured one",
    "classifier_error": "the classifier failed: says nothing about the signal",
    # cautions (an answer may still be given)
    "part_of_signal": "only part of the signal was analysed",
    "weak_signal": "measured at less than 10 dB over the noise",
    "outside_training_range": "farther from the class's centre than 95 % of its training windows (absolute distance)",
    "clipped": "the capture is clipped",
    "samples_lost": "samples are missing or a setting changed inside the capture",
    "continuity_unknown": "this source does not say whether samples were lost",
    "evidence_elsewhere": "a check passed on another frequency or at another time than the selected signal",
    "check_outranks_model": "an independent check and the model name different modulations; the check decides",
    "check_failed": "an independent check crashed: it says nothing",
}
NOT_ATTEMPTED = {"not_present", "switched_off", "no_model", "out_of_spec", "lo_in_channel"}


class ProcessingError(RuntimeError):
    """A step of the processing failed: nothing can be said about the signal (not "no signal")."""

    def __init__(self, stage: str, cause: Exception):
        super().__init__(str(cause) or type(cause).__name__)
        self.stage, self.error_type = stage, type(cause).__name__

    def outcome(self) -> dict:
        return {"schema": SCHEMA, "processing": {"state": "failed", "errors": [
                    {"stage": self.stage, "type": self.error_type, "message": str(self)}]},
                "acquisition": None, "presence": {"state": "undetermined", "basis": f"the {self.stage} step failed"},
                "classification": {"state": "failed", "label": None, "source": None},
                "uncertainty": {"state": "not_applicable", "reasons": [], "cautions": []}, "evidence": None}


def _why(codes) -> list:
    return [{"code": c, "text": REASONS[c]} for c in dict.fromkeys(codes)]


def presence(r: dict) -> dict:
    if r["signal_found"]:
        return {"state": "present", "basis": "energy over the noise in the selected band (FCME, Inspector)", "snr_db": r["snr_db"],
                "f_center_hz": r["f_center_hz"], "obw_hz": r["obw_hz"]}
    return {"state": "not_detected", "basis": "; ".join(r.get("notes") or []) or "nothing over the noise in the selected band",
            "snr_db": None, "f_center_hz": None, "obw_hz": None}


def classification(mod: dict, reason: str | None) -> dict:
    est = mod.get("estimate") or mod
    st, source = mod["status"], None
    if st == "verified":
        state, label, source = "class", mod["decision"], "verification"
    elif st == "error":
        state, label = "failed", None
    elif st == "rule":
        state, label, source = "rule", mod["decision"], "rule"
    elif reason in NOT_ATTEMPTED:
        state, label = "not_attempted", None
    elif st in ("identified", "family") and reason != "model_says_noise":
        state, label, source = "class" if st == "identified" else "family", mod["decision"], "model"
    else:
        state, label = "none", None
    # what the model alone says, whatever the checks found
    own = est["decision"] if est["status"] in ("identified", "family") else None
    return {"state": state, "label": label, "source": source, "model_label": own, "families": mod.get("families") or []}


def build(r: dict, mod: dict, quality: dict) -> dict:
    """r: the inspection result (tayf.dsp.inspect + manager fields); mod: classify_capture's result."""
    est = mod.get("estimate") or mod
    errors = []
    if mod["status"] == "error":
        errors.append({"stage": "classification", "type": mod.get("error_type"), "message": mod["basis"]})
    checks = mod.get("checks") or []
    errors += [{"stage": f"check: {c['check']}", "type": None, "message": c["error"]} for c in checks if c.get("error")]

    reason = "classifier_error" if mod["status"] == "error" else est.get("reason")
    if reason is None and est["status"] == "identified" and est["decision"] == "Noise":
        reason = "model_says_noise"
    cls = classification(mod, reason)
    answered = cls["state"] in ("class", "family", "rule")

    dist, cautions = mod.get("distances"), []
    if r.get("width_warning") or r.get("span_warning"):
        cautions.append("part_of_signal")
    if r["signal_found"] and r.get("snr_db") is not None and r["snr_db"] < 10:
        cautions.append("weak_signal")
    if dist and dist["available"] and not dist["absolute"]["inside"]:
        cautions.append("outside_training_range")
    if quality["clipping"]["samples"]:
        cautions.append("clipped")
    if quality["continuity"] != "continuous":
        cautions.append("samples_lost" if quality["continuity"] == "broken" else "continuity_unknown")
    if any(c["result"] == "pass" and (c.get("association") or {}).get("state") in ("other band", "same band, other time") for c in checks):
        cautions.append("evidence_elsewhere")
    if cls["source"] == "verification" and cls["model_label"] and cls["model_label"] not in (mod.get("verified") or []) \
            and est["status"] == "identified":
        cautions.append("check_outranks_model")
    if any(c.get("error") for c in checks):
        cautions.append("check_failed")
    # a reason that kept the model from answering stays listed when a check or the rule answered instead
    state = "resolved" if answered else "not_applicable" if cls["state"] in ("not_attempted", "failed") else "unresolved"

    windows = [{**w, **(touched(w["t0_ms"], w["t1_ms"], quality) if "t0_ms" in w else {})} for w in mod.get("windows") or []]
    ran = bool(mod.get("n_windows"))
    return {
        "schema": SCHEMA,
        "processing": {"state": "partial" if errors else "complete", "errors": errors},
        "acquisition": {k: quality[k] for k in ("state", "continuity", "issues")},
        "presence": presence(r),
        "classification": cls,
        "uncertainty": {"state": state, "reasons": _why([reason] if reason else []), "cautions": _why(cautions)},
        "evidence": {
            "ml": {"ran": ran, "model": mod.get("model"), "top": mod.get("model_top"),
                   "probabilities": mod.get("mean_proba") or {},                # mean over the valid windows
                   "agreement": {"share": mod.get("agreement"), "votes": mod.get("votes") or {},
                                 "valid_windows": mod.get("n_valid", 0), "windows": mod.get("n_windows", 0)},
                   "windows": windows,
                   "windows_clipped": sum(bool(w.get("clipped")) for w in windows),
                   "windows_with_gap": sum(bool(w.get("gap")) for w in windows)},
            "distance": dist,
            "verification": [{k: c.get(k) for k in ("check", "result", "value", "where", "association", "error")} for c in checks],
        },
    }


def brief(o: dict | None) -> dict | None:
    """One line per question, for lists."""
    if o is None:
        return None
    return {"processing": o["processing"]["state"], "acquisition": o["acquisition"]["state"], "presence": o["presence"]["state"],
            "classification": o["classification"]["state"], "label": o["classification"]["label"], "uncertainty": o["uncertainty"]["state"]}
