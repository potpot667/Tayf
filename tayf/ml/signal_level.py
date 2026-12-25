"""Signal-level modulation classification: many 4096-sample windows of one signal -> one answer.

One window is ~1 ms of the signal's channel; a capture holds dozens. Each valid window is
classified on its own (the window-level model is unchanged), then the windows vote:

  1. windows: whole SNIPPET_LEN windows of the signal's flat channel (tayf.ml.real.flat_channel),
     the tail shorter than a window is dropped, at most MAX_WINDOWS spread evenly over the capture;
  2. valid windows (label-blind): the feature extractor finds a signal in the window and its
     in-band SNR estimate is >= VALID_SNR_DB. Windows below that are noise-only gaps (between
     bursts / packets) or too weak to trust;
  3. decision:
       - no valid window at all          -> "Noise" (no signal in any window; rule, not the model)
       - fewer than MIN_VALID valid      -> Unknown (too little evidence)
       - otherwise soft vote: mean class probability over the valid windows; the answer is the
         top class unless its mean probability < UNKNOWN_CONF or its share of the window votes
         (agreement) < MIN_AGREEMENT -> Unknown.
     The result always carries the vote distribution, the confidence, the agreement, the
     runner-up and the window counts, so a reader can see why.

Thresholds are fixed in advance (not tuned on the real recordings that evaluate them).
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .features import FEATURE_NAMES, extract
from .spec import SNIPPET_LEN
from .train import CLASSIFIER_FEATURES

UNKNOWN = "Unknown"
NOISE = "Noise"
MAX_WINDOWS = 64
VALID_SNR_DB = 6.0          # same as the detector's minimum SNR
MIN_VALID = 3
UNKNOWN_CONF = 0.6
MIN_AGREEMENT = 0.6
MIN_OVERSAMPLING = 3.0      # channel rate / OBW below this is outside the example spec (e.g. Wi-Fi at 20 MS/s): refuse


CLOCK_HARMONIC_HZ = 40e6     # the HackRF's own carriers sit on multiples of 40 MHz (notebook 02: 40-200, 2200 MHz;
                             # 2400.000 MHz seen 40-47 dB over the floor with the ESP32 off, session 17-11-2026)
NOTCH_HALF_HZ = 5e3


def receiver_lines(f_lo_hz: float, f_hi_hz: float, profile: dict | None = None) -> list[float]:
    """Known / suspected HackRF-made carriers in [f_lo, f_hi]: the receiver profile's internal
    carriers plus every multiple of 40 MHz (same clock family; most are unchecked)."""
    lines = {float(c["freq_hz"]) for c in (profile or {}).get("internal_carriers", [])}
    k0, k1 = int(np.ceil(f_lo_hz / CLOCK_HARMONIC_HZ)), int(np.floor(f_hi_hz / CLOCK_HARMONIC_HZ))
    lines |= {k * CLOCK_HARMONIC_HZ for k in range(k0, k1 + 1)}
    return sorted(f for f in lines if f_lo_hz <= f <= f_hi_hz)


def notch_lines(y: np.ndarray, fs: float, offsets_hz, half_hz: float = NOTCH_HALF_HZ, seed: int = 0) -> np.ndarray:
    """Remove narrow receiver lines at `offsets_hz` (relative to the channel centre): their FFT bins
    (+-half_hz) are replaced by random-phase noise at the level of the bins around them, so the
    window filter and the features no longer see a 'signal' that the HackRF made."""
    if len(offsets_hz) == 0 or len(y) == 0:
        return y
    n = len(y)
    Y = np.fft.fft(y)
    f = np.fft.fftfreq(n, 1 / fs)
    rng = np.random.default_rng(seed)
    for off in offsets_hz:
        hit = np.abs(f - off) <= half_hz
        ring = (np.abs(f - off) > half_hz) & (np.abs(f - off) <= 4 * half_hz)
        if not hit.any() or not ring.any():
            continue
        level = np.sqrt(np.mean(np.abs(Y[ring]) ** 2))
        Y[hit] = level * np.exp(2j * np.pi * rng.random(hit.sum()))
    return np.fft.ifft(Y).astype(y.dtype)


def cut_windows(y: np.ndarray, max_windows: int = MAX_WINDOWS) -> tuple[np.ndarray, np.ndarray]:
    """(windows (k, SNIPPET_LEN) complex64, start sample of each). Whole windows only: the tail
    shorter than SNIPPET_LEN is dropped; a channel shorter than one window gives none."""
    n_whole = len(y) // SNIPPET_LEN
    if n_whole == 0:
        return np.zeros((0, SNIPPET_LEN), np.complex64), np.zeros(0, int)
    k = np.unique(np.round(np.linspace(0, n_whole - 1, min(max_windows, n_whole))).astype(int))
    starts = k * SNIPPET_LEN
    return np.stack([y[s:s + SNIPPET_LEN] for s in starts]).astype(np.complex64), starts


# --- burst-aligned selection (generic DSP; no labels, no protocol knowledge) ---------------------
BAND_FRAC = 0.30            # the signal's band inside the channel: |f| <= 0.30 fs (channel = ~4x OBW -> OBW/2 = 0.125 fs, + skirts)
NOISE_EDGE = 0.35           # noise reference: the channel's outer bins |f| > 0.35 fs
SMOOTH = 64                 # envelope smoothing, samples (~16 symbol times at 4x OBW)
ACTIVE_DB = 6.0             # active = smoothed in-band power >= noise in the band + 6 dB (same as VALID_SNR_DB)
CONTINUOUS_FRAC = 0.8       # active >= 80 % of the capture -> continuous -> the normal even grid
MIN_BURST = 128             # shorter "bursts" are noise blips
MERGE_GAP = 256             # gaps shorter than this inside a burst are closed
PRE = 256                   # a window starts this many samples before its burst (the rise is part of the burst)
DOMINANT_DB = 6.0           # bursty channels often hold other emitters too (other BLE devices, Wi-Fi skirts):
                            # the vote uses the DOMINANT emitter = bursts within 6 dB of the strongest burst level
                            # (90th percentile of burst levels), i.e. the signal the user clicked on


def activity(y: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    """(active mask per sample, smoothed in-band power, in-band noise power, active fraction).
    The band |f| <= BAND_FRAC fs is kept with one FFT mask; its noise power is predicted from the
    median PSD of the channel's outer bins (pure noise when the channel is ~4x the OBW; the median
    ignores a neighbour occupying part of them) - so a continuous signal does not set its own floor.
    The FFT runs at a fast length (zero-padded; only the first len(y) samples are used)."""
    from scipy import fft as sfft
    n = len(y)
    nf = sfft.next_fast_len(n)
    Y = sfft.fft(y.astype(np.complex64), nf, workers=-1)
    f = np.abs(sfft.fftfreq(nf, 1 / fs))
    band, outer = f <= BAND_FRAC * fs, f > NOISE_EDGE * fs
    po = np.abs(Y[outer][::max(1, outer.sum() // 200_000)]) ** 2   # a subsample is plenty for a median
    psd_noise = np.median(po) / nf                                 # per-bin power, robust
    Y[~band] = 0
    yb = sfft.ifft(Y, workers=-1)[:n]
    # complex Gaussian noise: |Y|^2 is exponential, median = ln2 x mean
    noise_band = psd_noise / np.log(2) * band.sum() / nf
    c = np.r_[0.0, np.cumsum(yb.real ** 2 + yb.imag ** 2)]         # moving average by cumulative sum
    i = np.clip(np.arange(n) + SMOOTH // 2, 0, n)
    j = np.clip(np.arange(n) - (SMOOTH - SMOOTH // 2), 0, n)
    env = (c[i] - c[j]) / SMOOTH
    act = env >= noise_band * (1 + 10 ** (ACTIVE_DB / 10))
    act = _close_gaps(act, MERGE_GAP)
    act = _drop_short(act, MIN_BURST)
    return act, env, float(noise_band), float(act.mean())


def _runs(m: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.r_[0, m.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _close_gaps(m: np.ndarray, gap: int) -> np.ndarray:
    m = m.copy()
    r = _runs(m)
    for (_, e0), (s1, _) in zip(r[:-1], r[1:]):
        if s1 - e0 < gap:
            m[e0:s1] = True
    return m


def _drop_short(m: np.ndarray, n: int) -> np.ndarray:
    m = m.copy()
    for s, e in _runs(m):
        if e - s < n:
            m[s:e] = False
    return m


def burst_windows(y: np.ndarray, fs: float, max_windows: int = MAX_WINDOWS) -> tuple[np.ndarray, np.ndarray, dict]:
    """Windows placed on detected activity: (windows, starts, info).
    Continuous signals (active >= CONTINUOUS_FRAC) or no activity at all -> the even grid
    (cut_windows). Bursty signals: only the dominant emitter's bursts (DOMINANT_DB); for each,
    a window starts PRE samples before it; a burst
    longer than a window gets back-to-back windows while >= half of the next window is still
    active. Every window is a complete slice of the capture: no padding, no repetition
    (windows never overlap). At most max_windows, spread evenly over the bursts."""
    W = SNIPPET_LEN
    n = len(y)
    if n < W:
        return np.zeros((0, W), np.complex64), np.zeros(0, int), {"mode": "none", "active_frac": 0.0, "bursts": 0}
    act, env, noise, frac = activity(y, fs)
    runs = _runs(act)
    if frac >= CONTINUOUS_FRAC or not runs:
        w, s = cut_windows(y, max_windows)
        return w, s, {"mode": "grid (continuous)" if runs else "grid (no activity)", "active_frac": frac, "bursts": len(runs)}
    level = np.array([10 * np.log10(np.median(env[b0:b1]) + 1e-30) for b0, b1 in runs])
    ref = np.percentile(level, 90)
    keep = [r for r, lv in zip(runs, level) if lv >= ref - DOMINANT_DB]
    starts, last_end = [], -1
    for b0, b1 in keep:
        s = max(0, min(b0 - PRE, n - W))
        while True:
            if s >= last_end:                              # never overlap the previous window
                starts.append(s); last_end = s + W
            nxt = s + W
            if nxt + W > n or act[nxt:nxt + W].mean() < 0.5 or nxt >= b1:
                break
            s = nxt
    starts = np.array(sorted(set(starts)), int)
    if len(starts) > max_windows:
        starts = starts[np.unique(np.round(np.linspace(0, len(starts) - 1, max_windows)).astype(int))]
    w = np.stack([y[s:s + W] for s in starts]).astype(np.complex64)
    return w, starts, {"mode": "burst", "active_frac": frac, "bursts": len(runs), "dominant_bursts": len(keep)}


def window_features(windows: np.ndarray, fs: float) -> np.ndarray:
    """Features (FEATURE_NAMES order) of each window: (k, len(FEATURE_NAMES))."""
    if len(windows) == 0:
        return np.zeros((0, len(FEATURE_NAMES)), np.float32)
    return np.array([[d[f] for f in FEATURE_NAMES] for d in (extract(w, fs) for w in windows)], np.float32)


def valid_windows(feats: np.ndarray) -> np.ndarray:
    """Label-blind window filter: a signal found (extract() returns -10 dB when none) with
    SNR estimate >= VALID_SNR_DB."""
    return feats[:, FEATURE_NAMES.index("snr_est_db")] >= VALID_SNR_DB


@dataclass
class SignalResult:
    decision: str                      # a class name, "Noise", or "Unknown"
    basis: str                         # why: "vote", "no signal in any window", "too few valid windows", ...
    model_top: str | None              # the vote's top class (also when the decision is Unknown)
    confidence: float | None           # mean probability of model_top over the valid windows
    agreement: float | None            # share of valid windows whose own top class is model_top
    runner_up: str | None
    runner_up_conf: float | None
    votes: dict = field(default_factory=dict)       # class -> share of valid windows
    mean_proba: dict = field(default_factory=dict)  # class -> mean probability
    n_windows: int = 0
    n_valid: int = 0
    level: str | None = None           # "class" or "family" when an answer is given
    family: str | None = None          # modulation family of model_top (labels.MOD_FAMILIES)
    family_conf: float | None = None   # summed mean probability of the family's classes
    family_agreement: float | None = None
    ood: dict | None = None            # distance check of the named class (tayf.ml.ood), None = not made
    reason: str | None = None          # why no class: a code (tayf.ml.outcome.REASONS), None when a class is given
    distances: dict | None = None      # absolute and relative distance of model_top, side by side (OODGuard.distances)
    per_window: list = field(default_factory=list)   # {valid, snr_db, proba} of every window, in time order

    def as_dict(self) -> dict:
        return asdict(self)


def aggregate(proba: np.ndarray, classes, valid: np.ndarray, min_valid: int = MIN_VALID,
              unknown_conf: float = UNKNOWN_CONF, min_agreement: float = MIN_AGREEMENT) -> SignalResult:
    """Combine per-window class probabilities (k, C) into one decision (see the module doc)."""
    classes = np.asarray(classes)
    n, nv = int(len(valid)), int(valid.sum())
    if n == 0:
        return SignalResult(UNKNOWN, "no whole window in the capture", None, None, None, None, None, n_windows=0, reason="no_window")
    if nv == 0:
        return SignalResult(NOISE, "no signal in any window", None, None, None, None, None, n_windows=n, reason="no_usable_window")
    P = proba[valid]
    mean = P.mean(0)
    order = np.argsort(mean)[::-1]
    top = int(order[0])
    winners = P.argmax(1)
    votes = {str(c): float(np.mean(winners == i)) for i, c in enumerate(classes) if np.any(winners == i)}
    agree = float(np.mean(winners == top))
    second = int(order[1]) if len(order) > 1 else None
    res = SignalResult(UNKNOWN, "vote", str(classes[top]), float(mean[top]), agree,
                       None if second is None else str(classes[second]),
                       None if second is None else float(mean[second]),
                       dict(sorted(votes.items(), key=lambda kv: -kv[1])),
                       {str(c): float(m) for c, m in zip(classes, mean)}, n, nv)
    if nv < min_valid:
        res.basis, res.reason = f"too few valid windows ({nv} < {min_valid})", "few_windows"
    elif mean[top] < unknown_conf:
        res.basis, res.reason = f"low confidence ({mean[top]:.3f} < {unknown_conf})", "low_score"
    elif agree < min_agreement:
        res.basis, res.reason = f"windows disagree (agreement {agree:.3f} < {min_agreement})", "windows_disagree"
    else:
        res.decision = str(classes[top])
        res.level = "class"
    return res


def select_windows(y: np.ndarray, fs: float, selection: str = "burst", max_windows: int = MAX_WINDOWS):
    """(windows, starts, info) by 'burst' (burst_windows) or 'grid' (cut_windows)."""
    if selection == "grid":
        w, s = cut_windows(y, max_windows)
        return w, s, {"mode": "grid", "active_frac": None, "bursts": None}
    return burst_windows(y, fs, max_windows)


def classify_channel(model, y: np.ndarray, fs: float, features: list[str] | None = None,
                     max_windows: int = MAX_WINDOWS, selection: str = "burst",
                     oversampling: float | None = None, ood=None, guarded: bool = True) -> tuple[SignalResult, dict]:
    """End to end on a signal's channel I/Q (flat channel at ~4x OBW): windows -> features ->
    model -> vote. Returns (result, timings in ms)."""
    if oversampling is not None and oversampling < MIN_OVERSAMPLING:
        return SignalResult(UNKNOWN, f"out of spec: channel only {oversampling:.1f}x the signal width "
                                     f"(the model needs >= {MIN_OVERSAMPLING}x)", None, None, None, None, None), {}
    t0 = time.perf_counter()
    w, starts, info = select_windows(y, fs, selection, max_windows)
    t1 = time.perf_counter()
    F = window_features(w, fs)
    t2 = time.perf_counter()
    res = decide(model, F, features, ood, guarded)
    for row, s in zip(res.per_window, starts):               # where in the capture each window lies
        row.update(t0_ms=round(1e3 * float(s) / fs, 4), t1_ms=round(1e3 * (float(s) + SNIPPET_LEN) / fs, 4))
    t3 = time.perf_counter()
    return res, {"window_mode": info["mode"], "select_ms": (t1 - t0) * 1e3, "features_ms": (t2 - t1) * 1e3,
                 "model_ms": (t3 - t2) * 1e3, "total_ms": (t3 - t0) * 1e3}


def status_of(r: SignalResult) -> str:
    """Outcome type of a signal-level result: no_signal (no whole window, or no valid window: the
    Noise rule), identified (a class, the model's Noise class included), family (a modulation
    family, not one class), or unknown."""
    if r.n_windows == 0 or r.n_valid == 0:
        return "no_signal"
    if r.decision == UNKNOWN:
        return "unknown"
    return "family" if r.level == "family" else "identified"


def guard(res: SignalResult, Fv: np.ndarray, ood=None, min_conf: float = UNKNOWN_CONF,
          min_agreement: float = MIN_AGREEMENT) -> SignalResult:
    """Fixed-order checks after the vote (refined roadmap, step 3):
      1. a named class must be like its training examples (ood.check on the valid windows Fv);
         otherwise it is vetoed -> Unknown;
      2. no class (vote too weak, windows split, or vetoed): the modulation FAMILY of the vote's top
         class answers if the family's summed score >= min_conf, the share of windows voting for one
         of its classes >= min_agreement, the family has more than one class (else it would just
         repeat the class), and at least one of its classes passes the distance check.
    No scores are blended: each step can only keep or withdraw an answer."""
    from .labels import MOD_FAMILIES, family_label, mod_family
    if res.model_top is None or res.n_valid < MIN_VALID:
        return res
    if res.decision != UNKNOWN and res.decision != NOISE and ood is not None:
        res.ood = ood.check(Fv, res.decision)
        if not res.ood["ok"]:
            res.basis = (f"unlike the trained {res.decision} examples: not clearly nearer them than another "
                         f"class (relative distance {res.ood['distance']:.2f} > {res.ood['threshold']:.2f})")
            res.decision, res.level, res.reason = UNKNOWN, None, "unlike_training"
    elif res.decision == UNKNOWN and ood is not None and res.model_top != NOISE:
        res.ood = ood.check(Fv, res.model_top)          # shown with the Unknown, for the reader
    fam = mod_family(res.model_top)
    if fam is None:
        return res
    members = [c for c in MOD_FAMILIES[fam] if c in res.mean_proba]
    res.family = fam
    res.family_conf = float(sum(res.mean_proba[c] for c in members))
    res.family_agreement = float(sum(res.votes.get(c, 0.0) for c in members))
    if res.decision != UNKNOWN or len(MOD_FAMILIES[fam]) < 2:
        return res
    if res.family_conf < min_conf or res.family_agreement < min_agreement:
        return res
    if ood is not None:
        checks = [ood.check(Fv, c, exclude=members) for c in members]
        ok = [c for c in checks if c["ok"]]
        if not ok:
            res.basis += f"; {family_label(fam)} too: unlike its trained examples"
            return res
        res.ood = min(ok, key=lambda c: c["distance"] / c["threshold"] if c["checked"] else 0)
    why = res.basis
    res.decision, res.level = family_label(fam), "family"
    res.basis = (f"{family_label(fam)}: its classes together score {np.floor(100 * res.family_conf) / 100:.2f}, "
                 f"{int(100 * res.family_agreement)} % of windows vote for one of them (no single class: {why})")
    return res


def decide(model, F: np.ndarray, features: list[str] | None = None, ood=None, guarded: bool = True) -> SignalResult:
    """The signal-level decision from the windows' feature rows F (columns = FEATURE_NAMES):
    valid-window filter -> model -> vote -> guard (distance check, family level). The one decision
    path shared by the Inspector (classify_channel) and the evaluation harness (tayf.ml.inspector_eval).
    guarded=False: the vote alone (the step-1 baseline: no distance check, no family level)."""
    cols = [FEATURE_NAMES.index(f) for f in (features or CLASSIFIER_FEATURES)]
    F = np.asarray(F, np.float32).reshape(-1, len(FEATURE_NAMES))
    valid = valid_windows(F) if len(F) else np.zeros(0, bool)
    proba = model.predict_proba(F[:, cols]) if valid.any() else np.zeros((len(F), len(model.classes_)))
    res = aggregate(proba, model.classes_, valid)
    if guarded:
        res = guard(res, F[valid], ood)
    snr = F[:, FEATURE_NAMES.index("snr_est_db")]
    res.per_window = [{"valid": bool(v), "snr_db": round(float(s), 2),
                       "proba": {str(c): round(float(q), 4) for c, q in zip(model.classes_, p)} if v else None}
                      for v, s, p in zip(valid, snr, proba)]
    if ood is not None and res.model_top is not None:
        res.distances = ood.distances(F[valid], res.model_top)
    return res
