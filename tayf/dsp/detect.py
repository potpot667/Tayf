"""Signal detection in one spectrum: FCME (forward consecutive mean excision).

The floor level is needed to say what is a signal, but averaging all bins does not
give it: the signals pull the average up. FCME starts from the quietest bins only,
takes their mean, sets a threshold a known factor above it, adds every bin under
the threshold to the noise set, and repeats until the set stops changing. The
bins left above the final threshold are signals.

The factor comes from the noise statistics: the power of one bin, averaged over K
FFTs, follows a Gamma(K) distribution around the true floor, so the threshold for
a chosen false-alarm probability is gamma.ppf(1 - pfa, K) / K.

FCME assumes a flat floor (decision D8). Before it runs:
  - the receiver's own floor shape (receiver profile: filter edges, DC bump) is
    divided out, when the spectrum comes from this HackRF at a profiled rate;
  - the DC bins at the LO are excluded;
  - a slow trend (a running 25th percentile over a quarter of the span) is taken
    out too: a tilted floor (antenna, environment) would otherwise put its high
    side above FCME's single threshold. Signals narrower than about 3/4 of that
    window barely move a low percentile. WIDE signals (Wi-Fi, LTE: often most of
    the span) would be taken for the trend and subtracted, leaving only their
    shoulders as "small signals"; so steep-edged wide regions are found first and
    left out of the trend (a tilt rises gradually, a signal rises at its edges);
and after the noise set is found, a local floor (a running median of the noise
bins) follows what is left.

Detections then need min_snr_db over the local floor (practical guard: with ~250
averages the statistical threshold alone is only ~1 dB, so floor ripples would
count), and their edges extend down to edge_snr_db (hysteresis).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import binary_closing, label, median_filter, percentile_filter, uniform_filter1d
from scipy.stats import gamma

from ..core.models import SpectrumFrame


FLOOR_TUNE_DB = 0.5                 # largest correction the held spectrum may make to the floor from single spectra

# One medium-width OFDM signal cut at its empty centre carrier (one_ofdm)
MEDIUM_MIN_BINS = 10                # each half: fewer bins give no usable shape
MEDIUM_WIDTH_RATIO = 1.25           # halves equally wide ...
MEDIUM_LEVEL_DB = 2.0               # ... equally strong ...
MEDIUM_FLAT_DB = 2.5                # ... and flat on top (10th percentile to median)
MEDIUM_NOTCH_FRAC = 0.085           # notch, as a share of one half


@dataclass
class DetectorConfig:
    pfa: float = 1e-3               # false-alarm probability per bin (noise only)
    min_snr_db: float = 6.0         # a detection's peak must stand this far over the local floor
    edge_snr_db: float = 3.0        # its edges extend down to this
    merge_gap_hz: float = 0.0       # join detections closer than this
    split_db: float = 6.0           # split a detection at a dip this far below the peaks on both sides
    floor_window_frac: float = 1 / 32   # local floor: running median over this share of the span
    trend_window_frac: float = 1 / 4    # slow trend taken out before FCME (0 = off)
    dc_guard_hz: float = 2e3        # bins this close to the LO are not detected (DC spike;
    dc_guard_bins: float = 3.0      # whichever is wider: the residue after DC removal spreads ~3 bins)
    start_frac: float = 0.10        # FCME starts from this share of the quietest bins (low: a wide
                                    # signal can fill most of the span, e.g. Wi-Fi 16.6 of 20 MHz)
    rejoin_medium: bool = True      # also rejoin the two halves of a medium-width OFDM signal (one_ofdm)
    welch_overlap_k: float = 0.95   # independent averages per Welch average (Hann, 50 % overlap)


@dataclass
class Detection:
    f_lo_hz: float
    f_hi_hz: float
    f_center_hz: float              # power-weighted centre
    bandwidth_hz: float             # between the edges (edge_snr_db)
    peak_dbfs: float                # strongest bin (dBFS per bin)
    snr_db: float                   # strongest bin over the local floor
    n_bins: int
    spur: bool = False              # at one of the HackRF's own carriers (receiver profile)
    wide: bool = False              # one wideband signal (merged across notches / DC gap)
    at_edge: bool = False           # touches the edge of the span: it may continue beyond

    def to_dict(self) -> dict:
        return asdict(self)


def threshold_factor(pfa: float, k_eff: float, n_held: int = 1) -> float:
    """Power ratio over the noise mean that averaged noise exceeds with probability pfa.

    n_held > 1: the spectrum is a peak-hold (bin-wise maximum) of n_held frames. The noise
    in each bin is then the largest of n Gamma(K) draws: it sits higher and spreads less.
    FCME's floor is the mean of the held noise bins, so the factor is the held noise's
    (1 - pfa) quantile, Q((1 - pfa)^(1/n)), over its mean E[max] (both from Gamma(K))."""
    k = max(k_eff, 1.0)
    if n_held <= 1:
        return float(gamma.ppf(1 - pfa, a=k, scale=1 / k))
    q = gamma.ppf((1 - pfa) ** (1 / n_held), a=k, scale=1 / k)
    u = (np.arange(400) + 0.5) / 400
    mean_max = float(np.mean(gamma.ppf(u ** (1 / n_held), a=k, scale=1 / k)))
    return float(q / mean_max)


@lru_cache(maxsize=64)
def held_rise_db(k_eff: float, n_held: int) -> float:
    """How far a peak-hold of n_held spectra lifts the noise: 10 log10 E[max of n Gamma(K)]."""
    k, u = max(k_eff, 1.0), (np.arange(400) + 0.5) / 400
    return float(10 * np.log10(np.mean(gamma.ppf(u ** (1 / n_held), a=k, scale=1 / k)))) if n_held > 1 else 0.0


def fcme(x: np.ndarray, factor: float, start_frac: float = 0.25, valid: np.ndarray | None = None,
         max_iter: int = 30) -> tuple[float, np.ndarray]:
    """FCME on linear powers x. Returns (noise mean, mask of the noise bins).
    `valid` marks bins that may be used at all (e.g. not the DC bins)."""
    valid = np.ones(len(x), bool) if valid is None else valid
    xs = np.sort(x[valid])
    clean = x <= xs[max(1, int(len(xs) * start_frac)) - 1]
    clean &= valid
    for _ in range(max_iter):
        mu = float(x[clean].mean())
        new = (x <= factor * mu) & valid
        if np.array_equal(new, clean):
            break
        clean = new
    return float(x[clean].mean()), clean


def shape_for(profile: dict | None, frame: SpectrumFrame) -> np.ndarray | None:
    """The receiver's floor shape (dB, per bin of this frame), if the profile has
    the frame's sample rate. Frames from other receivers or rates: None."""
    if not profile:
        return None
    df = frame.freqs_hz[1] - frame.freqs_hz[0]
    fs = df * len(frame.freqs_hz)
    s = next((s for s in profile.get("span_shape", []) if abs(s["fs_hz"] - fs) < 0.01 * fs), None)
    if s is None:
        return None
    off = (frame.freqs_hz - frame.center_freq_hz) / fs
    return np.interp(off, s["offset_frac"], s["shape_db"])


def wide_regions(flat_db: np.ndarray, valid: np.ndarray, factor: float, cfg: "DetectorConfig",
                 window: int, df: float = 0.0, clean: np.ndarray | None = None) -> np.ndarray:
    """Bins of wide signals (at least half the trend window) whose inside stands clearly
    (min_snr_db) over the floor just outside their edges. Small notches inside (Wi-Fi's
    empty centre subcarrier, the DC gap at the LO) are closed. A tilted floor's high side
    is not one: it rises gradually, so inside and just outside differ little.
    clean: the noise bins, when the floor is already known (flat_db is then relative to it)."""
    known = clean is not None
    if not known:
        _, clean = fcme(10 ** (flat_db / 10), factor, cfg.start_frac, valid)
    sig = valid & ~clean
    if not sig.any():
        return np.zeros(len(flat_db), bool)
    sig = binary_closing(sig, structure=np.ones(max(3, window // 8)))
    lab, n = label(sig)
    out = np.zeros(len(flat_db), bool)
    edge = max(3, window // 4)
    for k in range(1, n + 1):
        idx = np.flatnonzero(lab == k)
        a, b = idx[0], idx[-1]
        if b - a + 1 < window // 2:
            continue
        trim = (b - a + 1) // 10
        inner = flat_db[a + trim:b - trim + 1]
        outside = np.r_[np.arange(max(0, a - edge), a), np.arange(b + 1, min(len(flat_db), b + 1 + edge))]
        outside = outside[clean[outside]] if len(outside) else outside
        if len(outside) == 0:             # fills the span: compare with the quietest bins
            ref = 0.0 if known else np.percentile(flat_db[valid], 5)
        else:
            ref = np.median(flat_db[outside])
        if np.median(inner) - ref >= cfg.min_snr_db:
            # near the span's edge there is no "outside" on that side: it runs to the edge
            # (only if the bins between it and the edge are not noise)
            vi = np.flatnonzero(valid)
            mostly_signal = lambda part: len(part) == 0 or part.mean() < 0.2
            if a - vi[0] <= edge and mostly_signal(clean[vi[0]:a]):
                a = 0
            if vi[-1] - b <= edge and mostly_signal(clean[b + 1:vi[-1] + 1]):
                b = len(flat_db) - 1
            out[a:b + 1] = True
    return out


def local_floor(p_db: np.ndarray, clean: np.ndarray, window: int) -> np.ndarray:
    """Floor per bin from the noise bins only: gaps (signals) are filled by
    interpolation, then a running median follows slow changes."""
    idx = np.arange(len(p_db))
    filled = np.interp(idx, idx[clean], p_db[clean]) if clean.any() else p_db.copy()
    return median_filter(filled, size=max(3, window | 1), mode="nearest")


def _flatten(frame: SpectrumFrame, cfg: DetectorConfig, shape_db: np.ndarray | None,
             lo_hz: float | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(power dB, the same without the receiver shape, usable bins)."""
    f, p_db = frame.freqs_hz, frame.power_dbfs.astype(float)
    valid = ~np.isnan(p_db)
    p_db = np.where(valid, p_db, np.nanmedian(p_db))
    if lo_hz is not None:
        valid &= np.abs(f - lo_hz) > max(cfg.dc_guard_hz, cfg.dc_guard_bins * (f[1] - f[0]))
    return p_db, p_db - shape_db if shape_db is not None else p_db, valid


def _estimate(flat_db: np.ndarray, valid: np.ndarray, factor: float, cfg: DetectorConfig,
              df: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Noise from one spectrum: (floor per bin, noise bins, bins of wide signals)."""
    n = len(flat_db)
    trend, wide = np.zeros_like(flat_db), np.zeros(n, bool)
    if cfg.trend_window_frac > 0:
        w = max(5, int(n * cfg.trend_window_frac))
        wide = wide_regions(flat_db, valid, factor, cfg, w, df)
        base = np.where(valid, flat_db, np.median(flat_db))
        keep = valid & ~wide
        if wide.any() and keep.sum() >= 8:      # the trend comes from around wide signals, not from them
            idx = np.arange(n)
            base = np.interp(idx, idx[keep], flat_db[keep])
        trend = uniform_filter1d(percentile_filter(base, 25, size=w, mode="nearest"), size=max(3, w // 4),
                                 mode="nearest")
        trend -= np.median(trend)
    _, clean = fcme(10 ** ((flat_db - trend) / 10), factor, cfg.start_frac, valid)
    return local_floor(flat_db, clean, int(n * cfg.floor_window_frac)), clean, wide


def noise_floor(frame: SpectrumFrame, cfg: DetectorConfig, shape_db: np.ndarray | None = None,
                lo_hz: float | None = None) -> np.ndarray:
    """Noise level per bin (dB, receiver shape removed) of ONE spectrum, before any peak-hold."""
    _, flat_db, valid = _flatten(frame, cfg, shape_db, lo_hz)
    factor = threshold_factor(cfg.pfa, max(1.0, frame.n_averages * cfg.welch_overlap_k))
    return _estimate(flat_db, valid, factor, cfg, frame.freqs_hz[1] - frame.freqs_hz[0])[0]


def one_ofdm(sm: np.ndarray, left: tuple[int, int], right: tuple[int, int], run: int) -> bool:
    """Are two neighbouring pieces the halves of ONE OFDM signal, split at its empty centre carrier?
    What tells them from two stations: both halves equally wide and equally strong, FLAT on top (FM is
    bell-shaped), and a notch no wider than one missing carrier leaves (2 of 26 carrier spacings of a
    half for 802.11; the spectrum's own smearing narrows it). Two separate flat signals of the same width
    and level, closer than ~8 % of their width, look the same: that case cannot be decided here."""
    wl, wr = left[1] - left[0] + 1, right[1] - right[0] + 1
    if min(wl, wr) < MEDIUM_MIN_BINS or max(wl, wr) > MEDIUM_WIDTH_RATIO * min(wl, wr):
        return False
    if run > max(3, MEDIUM_NOTCH_FRAC * max(wl, wr)):
        return False
    med = []
    for a, b in (left, right):
        t = (b - a + 1) // 8
        inner = sm[a + t:b - t + 1]
        med.append(float(np.median(inner)))
        if med[-1] - np.percentile(inner, 10) > MEDIUM_FLAT_DB:
            return False
    return abs(med[0] - med[1]) <= MEDIUM_LEVEL_DB


def detect(frame: SpectrumFrame, cfg: DetectorConfig | None = None, shape_db: np.ndarray | None = None,
           spurs_hz: list[float] = (), lo_hz: float | None = None, n_held: int = 1,
           floor_db: np.ndarray | None = None) -> tuple[list[Detection], dict]:
    """Detections in one spectrum, plus the intermediate results (for plots and the notebook).

    shape_db: receiver floor shape to divide out (shape_for()); lo_hz: where the DC
    spike sits (None: no DC exclusion, e.g. scans); spurs_hz: the HackRF's own carriers.
    floor_db: the noise per bin already known (noise_floor() of single spectra, lifted by held_rise_db);
    None: estimated from this spectrum."""
    cfg = cfg or DetectorConfig()
    f = frame.freqs_hz
    df = f[1] - f[0]
    p_db, flat_db, valid = _flatten(frame, cfg, shape_db, lo_hz)
    k_eff = max(1.0, frame.n_averages * cfg.welch_overlap_k)
    factor = threshold_factor(cfg.pfa, k_eff, n_held)
    if floor_db is None:
        floor_db, clean, wide = _estimate(flat_db, valid, factor, cfg, df)
    else:
        # Fine-tune: the lowest of several floors sits ~0.1 dB low. If the held spectrum still has
        # noise bins, they say by how much; if it has none, the estimate is far off and is ignored.
        mu = 10 * np.log10(fcme(10 ** ((flat_db - floor_db) / 10), factor, cfg.start_frac, valid)[0])
        if abs(mu) <= FLOOR_TUNE_DB:
            floor_db = floor_db + mu
        rel = flat_db - floor_db
        clean = valid & (rel <= 10 * np.log10(factor))
        wide = np.zeros(len(f), bool)
        if cfg.trend_window_frac > 0:
            wide = wide_regions(rel, valid, factor, cfg, max(5, int(len(f) * cfg.trend_window_frac)), df, clean)
    snr = np.where(valid, flat_db - floor_db, 0.0)
    thr_db = max(10 * np.log10(factor), cfg.min_snr_db)

    # Cores above thr_db, grown to their edges (edge_snr_db), then merged
    above_edge = snr >= cfg.edge_snr_db
    det: list[list[int]] = []
    i, n = 0, len(f)
    while i < n:
        if snr[i] >= thr_db:
            a = i
            while a > 0 and above_edge[a - 1]:
                a -= 1
            b = i
            while b + 1 < n and above_edge[b + 1]:
                b += 1
            if det and (a - det[-1][1]) * df <= cfg.merge_gap_hz + df:
                det[-1][1] = max(det[-1][1], b)
            else:
                det.append([a, b])
            i = b + 1
        else:
            i += 1

    # Neighbours whose skirts touch come out as one detection: split at deep dips.
    sm = np.convolve(snr, np.ones(3) / 3, mode="same")

    def split(a: int, b: int) -> list[list[int]]:
        if b - a < 4:
            return [[a, b]]
        seg = sm[a:b + 1]
        best, best_depth = None, cfg.split_db
        for m in range(1, len(seg) - 1):
            if seg[m] <= seg[m - 1] and seg[m] <= seg[m + 1]:
                depth = min(seg[:m].max(), seg[m + 1:].max()) - seg[m]
                if depth >= best_depth:
                    best, best_depth = m, depth
        if best is None:
            return [[a, b]]
        return split(a, a + best - 1) + split(a + best + 1, b)

    det = [p for a, b in det for p in split(a, b)]
    # One wide signal is one detection: inside a wide region, join neighbouring pieces
    # separated by a NOTCH (OFDM's empty centre subcarrier, the DC gap at the LO, ripple):
    # the low part between them is narrow next to the pieces and both sides have a similar
    # level. Two stations whose skirts touch have a broad valley between them: kept apart.
    wide_lab, _ = label(wide)
    det.sort()
    merged_det: list[list[int]] = []
    for a, b in det:
        if merged_det:
            pa, pb = merged_det[-1]
            k = wide_lab[(a + b) // 2]
            same_wide = bool(k and k == wide_lab[(pa + pb) // 2])
            if same_wide or cfg.rejoin_medium:
                left, right = sm[pa:pb + 1], sm[a:b + 1]
                lvl_l, lvl_r = np.median(left), np.median(right)
                low = min(lvl_l, lvl_r) - 3.0
                valley = np.flatnonzero(np.r_[sm[pa:b + 1] < low] | ~valid[pa:b + 1])
                # the low run that contains the gap between the two pieces
                gap_mid = pb + 1 - pa
                run = 0
                if len(valley):
                    lab_v, _ = label(np.isin(np.arange(b - pa + 1), valley))
                    lv = lab_v[min(gap_mid, len(lab_v) - 1)] or lab_v[max(gap_mid - 1, 0)]
                    run = int((lab_v == lv).sum()) if lv else 0
                # narrow next to the LARGER piece: a sliver beside a wide signal joins it; two
                # similar stations with a broad valley between them stay apart
                if (same_wide and run <= 0.1 * max(pb - pa + 1, b - a + 1) and abs(lvl_l - lvl_r) <= 6.0) or \
                        (cfg.rejoin_medium and one_ofdm(sm, (pa, pb), (a, b), max(run, a - pb - 1))):
                    merged_det[-1] = [pa, max(pb, b)]
                    continue
        merged_det.append([a, b])
    det = merged_det
    first_valid, last_valid = np.flatnonzero(valid)[[0, -1]] if valid.any() else (0, len(f) - 1)
    out = []
    for a, b in det:
        seg = slice(a, b + 1)
        w = 10 ** (p_db[seg] / 10)
        k = a + int(np.argmax(snr[seg]))
        fc = float(np.sum(f[seg] * w) / np.sum(w))
        spur = any(abs(fc - s) <= max(3 * df, 2e3) for s in spurs_hz)
        is_wide = bool(wide[(a + b) // 2])
        if is_wide:     # the peak of a noise-like wide signal is a random spike: report its mean level
            k = a + int(np.argmin(np.abs(snr[seg] - np.median(snr[seg]))))
        out.append(Detection(f_lo_hz=float(f[a] - df / 2), f_hi_hz=float(f[b] + df / 2), f_center_hz=fc,
                             bandwidth_hz=float((b - a + 1) * df), peak_dbfs=round(float(p_db[k]), 1),
                             snr_db=round(float(snr[k]), 1), n_bins=b - a + 1, spur=spur, wide=is_wide,
                             at_edge=bool(a <= first_valid + 1 or b >= last_valid - 1)))
    info = {"flat_db": flat_db, "floor_db": floor_db, "clean": clean, "snr_db": snr, "valid": valid,
            "threshold_db": thr_db, "statistical_threshold_db": 10 * np.log10(factor), "k_eff": k_eff,
            "floor_dbfs": float(np.median(floor_db)), "wide": wide}
    return out, info
