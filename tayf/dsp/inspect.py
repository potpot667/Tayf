"""Signal Inspector: measure one signal from its I/Q.

Steps:
  1. channelize: shift the signal to 0 Hz and decimate to a narrow channel around it
     (sample rate >= 3x its width), so everything after works on that signal alone;
  2. spectrum of the channel: noise level from its quietest bins, centre (power-
     weighted), occupied bandwidth (99 % of the signal power, the ITU definition),
     -26 dB bandwidth, channel power and SNR;
  3. bursts: the envelope against the noise level (on at +6 dB, off at +3 dB):
     count, lengths, gaps, repeat period, duty cycle; or "continuous";
  4. instantaneous frequency (the phase step between samples): shows FM and FSK
     directly; its histogram during bursts shows the FSK levels;
  5. symbol rate and constellation, only where they make sense: a linear digital
     signal (PSK/QAM) has a spectral line at its symbol rate in |x|^2; then the
     signal is resampled at the symbol instants and its residual rotation removed.
     Constant-envelope signals (FM, FSK) have no such line: no constellation.

Strength is in dBFS (relative to the ADC's full scale); dBm needs calibration.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from fractions import Fraction

import numpy as np
from scipy import fft as sp_fft
from scipy import ndimage

from . import fast
from .detect import fcme, threshold_factor
from .preprocess import INSPECTOR_V1, cut
from scipy import signal as sps

OTHER_MIN_DB = 6.0              # a neighbour in the channel must stand this far over the noise
OTHER_MAX_BELOW_DB = 30.0       # ... and be within this of our signal's peak (else: our own sidelobes)
AM_MIN_CARRIER = 0.25           # AM check: share of power in the carrier line ...
AM_MIN_DEPTH = 0.1              # ... and envelope swing (sine-equivalent depth)
MIN_CHANNEL_HZ = INSPECTOR_V1.min_width_hz  # narrowest channel kept (tones, narrow bursts)
ON_DB, OFF_DB = 6.0, 3.0        # burst detection on the envelope (over the noise)
ENV_WIN = 4                     # envelope smoothing (channel samples; the channel is >= 3x the signal's width)
MIN_RUN = 3                     # bursts or gaps shorter than this many samples are noise
CONST_ENV_CV = 0.15             # |x| varying less than this (std/mean) = constant envelope (FM, FSK)
MAX_POINTS = 2000               # longest array sent to the dashboard per view
SCATTER_POINTS = 4000           # raw I/Q scatter: points per view
SPAN_FRAC = 0.45                # of the sample rate: the part of the capture trusted (HackRF filter edges)
NOISE_LIKE_FLATNESS = 0.5       # noise-like (OFDM-like): spectrum this flat inside its OBW ...
NOISE_LIKE_CV = 0.4             # ... envelope spread (std/mean of |x|) at least this (noise: 0.52) ...
NOISE_LIKE_CARRIER = 0.1        # ... and no carrier line
PACKET_SMOOTH_S = 8e-6          # noise-like signals: envelope smoothed / gaps closed below this (packets, not fades)
MIN_SYMBOLS_TOTAL = 200         # a symbol-rate hint needs at least this many symbols in the capture
SYMBOL_MIN_SNR_DB = 12.0        # ... and this SNR
PHASE_MIN_SHARPNESS = 2.0       # phase-state hint only when one order's line is clearly sharper
EDGE_FRAC = 0.35                # signal reaching this far into the analysed channel (|f| / fs_channel) ...
WIDER_RATIO = 1.3               # ... or an OBW this many times the requested width = wider than asked
PACKETIZE_RATIO = 5.0           # pulses merging >= 5x under ~8 us smoothing = fading inside packets
FSK_MIN_DWELL = 0.7             # share of on-time near an FSK level for an FSK hint (analog FM sweeps between its extremes)
NOISE_BURST_RATIO = 3.0         # timed bursts must be at least this many times more frequent than noise's own
FOUND_SNR_DB = 6.0              # below this (and no clear bursts) there is no reliable signal
FOUND_BURST_DB = 10.0           # ... a bursty signal counts if its pulses stand this far over the noise
# --- fixes of 2026-12-25 (notebook 05, section 22) ---
CALM_LOOKS = (64, 32, 16, 8, 4)  # (and 2 for strong signals: FINE_DB)
                                # envelope averaging tried, in independent noise samples: the calmest that hides nothing wins
SILENT_MAX = 0.05               # ... "hides nothing": at most this share of a burst is silent on the 4-sample envelope
MAIN_DB = 20.0                  # bursts this far below the strongest do not decide the averaging
CONTRAST_DB = 6.0               # bursts must stand this far over what is left between them (the 6 dB presence rule, in time)
PACKET_CONTRAST_DB = 10.0       # activity this far over what lies between it is never called continuous
FINE_DB = 15.0                  # activity this strong hides no gap in noise: 2 looks are enough to see one
CLEAR_LEN = 1.5                 # bursts and gaps must be this many averaging windows long (shorter ones are stretched by it)
BLIP_LEN, BLIP_DB = 1.5, 1.5    # a burst is real if it is this much longer, or this many dB stronger, than noise's own blips
KEYED_SILENCE = 0.3             # a signal silent for this share of the time is keyed, not continuous
ON_ONLY_BELOW = 0.9             # on-time share below which the spectrum is measured only while on
SPLIT_DB = 6.0                  # touching signals are cut at a dip this deep (as the detector's split rule)
NEIGHBOUR_MAX_BELOW_DB = 12.0   # peaks further below ours than this are not cut away (a keyed carrier's side lobe is 13 dB down)
COMB_LINES, COMB_JITTER = 4, 0.1 # this many humps, evenly spaced within 10 % = the lines of one signal (FM with a tone)
INSIDE_DB = 6.0                 # channel "noise" this far over the capture's own floor = selection inside a signal
BW26_PEAK_DB = 29.0             # the -26 dB points are measurable only if the peak stands this far over the noise
RATE_PER_OBW = (0.55, 1.1)      # a PSK/QAM symbol rate over its 99 % bandwidth is ~0.6 (roll-off 1) to ~1 (roll-off 0)
CONST_ENV_SNR_DB = 12.0         # constant-envelope test from this SNR (the symbol-rate search starts there too)
MIN_SYMBOLS_PER_PULSE = 20      # a symbol-rate line needs many symbols inside each pulse (else it is the pulse train)
SYMBOL_LINE_DB = 15.0           # |x|^2 line over its surroundings to count as a symbol rate


@dataclass(frozen=True)
class Fixes:
    """Switches of the 2026-12-25 fixes; LEGACY (all off) is the Inspector validated in notebook 05, sections 2-17."""
    activity_first: bool = True     # find the activity, measure only while on; calm envelope; each burst judged by itself
    split_neighbours: bool = True   # cut at the dip between touching signals; say when a stronger one lies outside the width
    narrow_width: bool = True       # a selection inside a wide signal is reported as such, not as "nothing here"
    flag_bw26: bool = True          # say when the -26 dB bandwidth cannot be measured
    own_envelope: bool = True       # constant-envelope test on the signal's own band, noise removed


LEGACY = Fixes(False, False, False, False, False)


@dataclass
class Bursts:
    continuous: bool
    count: int = 0
    duty: float = 1.0
    length_ms: dict = field(default_factory=dict)    # min / median / max
    gap_ms: dict = field(default_factory=dict)
    period_ms: float | None = None                    # median start-to-start
    on_power_dbfs: float | None = None                # power while on (the average includes the gaps)
    packets: int = 0                                  # frames: groups of pulses split by long silences (key fobs)
    packet_ms: dict = field(default_factory=dict)     # lengths of COMPLETE frames only
    packet_period_ms: float | None = None             # start to start, frames whose start was captured
    frames_complete: int = 0                          # frames with both ends inside the capture
    frames_partial: int = 0                           # frames cut by the start or end of the capture
    stray_pulses: int = 0                             # isolated pulses between frames (noise spikes, not frames)
    pulses_per_frame: float | None = None             # median, complete frames
    unit: str = "pulse"                               # "pulse" (keyed carrier) or "packet" (noise-like, e.g. Wi-Fi)


@dataclass
class Inspection:
    f_center_hz: float
    offset_hz: float                # centre minus the frequency we were asked to look at
    obw_hz: float                   # 99 % occupied bandwidth
    bw26_hz: float                  # -26 dB bandwidth
    power_dbfs: float               # signal power in the channel (noise removed)
    noise_dbfs_hz: float            # noise density around it
    snr_db: float                   # signal power over the noise in the occupied bandwidth
    fs_channel_hz: float
    duration_s: float
    bursts: Bursts
    fsk_levels_hz: list[float]      # instantaneous-frequency clusters during bursts (FSK hint)
    symbol_rate_hz: float | None    # from the |x|^2 spectral line (linear modulations)
    constellation_order: int | None  # residual-rotation fit: 2 (BPSK-like) or 4 (QPSK-like), a hint
    notes: list[str]
    views: dict                     # downsampled arrays for the dashboard
    carrier_fraction: float = 0.0   # share of the signal's power in its strongest single line (a carrier)
    am_depth: float | None = None   # AM-like signals: modulation depth (sine-equivalent peak, 0-1)
    am_audio_hz: float | None = None  # ... and the audio tone, when one tone dominates the envelope
    signal_found: bool = True       # False: nothing reliable at the requested frequency (no measurements, no hints)
    hints: list = field(default_factory=list)   # uncertain interpretations: {name, value, basis}
    symbol_line_db: float | None = None          # strength of the |x|^2 line behind the symbol-rate hint
    width_warning: str | None = None             # set when the signal is wider than the requested width
    span_warning: str | None = None              # set when the signal runs past the captured span
    bw_confidence: str = "good"                  # "good", "approximate" (weak) or "lower bound" (only part seen)
    noise_like: bool = False                     # flat, noise-like envelope, no carrier (OFDM-like): packets, no symbols
    spectral_flatness: float | None = None       # inside the OBW: 1 = flat (noise, OFDM), lower = peaked
    envelope_spread: float | None = None         # std/mean of |x| while on (constant envelope ~0, noise ~0.52)
    snr_avg_db: float | None = None              # SNR averaged over the capture, silences included (snr_db: while on)
    on_share: float | None = None                # share of the capture the signal is on
    bw26_reliable: bool = True                   # False: the -26 dB points are in the noise (or only part was seen)
    neighbour_hz: float | None = None            # a stronger signal's peak outside the chosen width (same scale as f_center_hz)

    # Edges of the 99 % occupied bandwidth, absolute: 0.5 % of the power lies below f_lo_hz, 0.5 % above f_hi_hz.
    # Not f_center_hz -/+ half the width: the centre is the power's centre of mass, lopsided signals differ.
    f_lo_hz: float | None = None
    f_hi_hz: float | None = None

    def to_dict(self) -> dict:
        d = {f: getattr(self, f) for f in self.__dataclass_fields__}     # the views hold tens of thousands of numbers: not copied one by one
        d["bursts"] = asdict(self.bursts)
        return d


def _thin(a: np.ndarray, n: int = MAX_POINTS) -> np.ndarray:
    return a[:: max(1, len(a) // n)][:n]


def _minmax(t: np.ndarray, ys: list, n: int) -> tuple:
    """Decimate for drawing without losing short events: each bucket gives its min and
    its max (drawn as a vertical stroke). Plain decimation (every k-th sample) would
    skip most of a pulse train and could even show a false (aliased) pattern."""
    if len(t) <= n:
        return t[:], ys
    k = int(np.ceil(len(t) / (n // 2)))
    m = len(t) // k * k
    tt = np.repeat(t[:m:k], 2)
    out = []
    for y in ys:
        r = y[:m].reshape(-1, k)
        out.append(np.column_stack([r.min(axis=1), r.max(axis=1)]).ravel())
    return tt, out


class _Times:
    """np.arange(a, b) / fs * 1e3, computed only where it is read."""

    def __init__(self, a: int, b: int, fs: float):
        self.a, self.b, self.fs = a, b, fs

    def __len__(self) -> int:
        return self.b - self.a

    def __getitem__(self, k: slice) -> np.ndarray:
        lo, hi, st = k.indices(len(self))
        return np.arange(self.a + lo, self.a + hi, st) / self.fs * 1e3


def time_views(series: dict, t0_s: float | None = None, t1_s: float | None = None, n: int = MAX_POINTS) -> dict:
    """Envelope, I/Q and instantaneous frequency between t0 and t1 (seconds into the
    capture), at full resolution when few samples are in view, min/max-decimated otherwise.
    Used for the full view and for zooming in (down to single channel samples)."""
    fs = series["fs"]
    N = len(series["env"])
    a = 0 if t0_s is None else int(np.clip(round(t0_s * fs), 0, N - 2))
    b = N if t1_s is None else int(np.clip(round(t1_s * fs), a + 2, N))
    t = _Times(a, b, fs)
    te, (env,) = _minmax(t, [series["env"][a:b]], n)
    tq, (i, q) = _minmax(t, [series["yb"][a:b].real, series["yb"][a:b].imag], n)
    inst = series["inst"][a:min(b, len(series["inst"]))]
    tf, (fhz,) = _minmax(_Times(a, a + len(inst), fs), [inst], n)
    return {
        "t0_ms": round(a / fs * 1e3, 6), "t1_ms": round(b / fs * 1e3, 6), "full_ms": round(N / fs * 1e3, 6),
        "decimated": bool(len(t) > n), "sample_us": round(1e6 / fs, 3),
        "envelope": {"t_ms": te.round(6).tolist(), "db": np.round(10 * np.log10(np.asarray(env, float) + 1e-30), 2).tolist(),
                     "on_db": series["on_db"]},
        "iq": {"t_ms": tq.round(6).tolist(), "i": i.round(5).tolist(), "q": q.round(5).tolist()},
        "inst_freq": {"t_ms": tf.round(6).tolist(), "hz": np.round(fhz, 1).tolist()},
        # raw I/Q scatter: (I, Q) pairs of the signal's own band in this time window, no
        # synchronisation (rotation from a frequency offset shows as rings / smears)
        "scatter": _scatter(series["yb"][a:b], SCATTER_POINTS),
    }


def _scatter(z: np.ndarray, n: int) -> dict:
    step = max(1, len(z) // n)
    p = z[::step][:n]
    return {"i": p.real.round(5).tolist(), "q": p.imag.round(5).tolist(), "every": step}


def channelize(x: np.ndarray, fs: float, offset_hz: float, width_hz: float) -> tuple[np.ndarray, float]:
    """Shift offset_hz to 0 Hz and decimate so the channel is >= 3x the signal's width.

    Done in the frequency domain: one FFT of the whole capture, keep the bins around
    the signal (that is the shift), inverse FFT of just those (that is the decimation).
    Much faster than mixing + a long decimation filter on millions of samples; the
    outer 10 % of the kept band is tapered so the cut does not ring."""
    return cut(x, fs, offset_hz, INSPECTOR_V1, width_hz=width_hz)


def _channel(x: np.ndarray, fs: float, offset_hz: float, width_hz: float) -> tuple[np.ndarray, float]:
    """channelize(); a signal so wide that nothing is cut away is only shifted (to the same FFT bin), without two FFTs."""
    if fs // max(INSPECTOR_V1.ratio * width_hz, INSPECTOR_V1.min_width_hz) <= 1:
        return fast.shift(x, round(offset_hz / fs * len(x)) / len(x)), fs
    return channelize(x, fs, offset_hz, width_hz)


def own_signal(f: np.ndarray, sig: np.ndarray, width_hz: float) -> np.ndarray:
    """Of the signal bins in the channel, keep the pieces that reach into the requested
    width (with 50 % margin) around 0 Hz. One signal can be several pieces (an FM
    comb of Bessel lines, the two tones of FSK, OOK side-lobes); a neighbour in a
    crowded band lies wholly outside and must not be added into the measurement."""
    lab, n = ndimage.label(sig)
    if n <= 1:
        return sig
    window = np.abs(f) <= max(0.75 * width_hz, 2 * (f[1] - f[0]))
    keep = np.unique(lab[window & (lab > 0)])
    return np.isin(lab, keep)


def _is_comb(f: np.ndarray, up: np.ndarray) -> bool:
    """True if the humps marked in `up` are evenly spaced: the lines of one periodic modulation. Two neighbours give
    two humps, and the humps of speech or music fall at uneven places."""
    lab, n = ndimage.label(up)
    if n < COMB_LINES:
        return False
    gaps = np.diff([f[a.start:a.stop].mean() for (a,) in ndimage.find_objects(lab)])
    return bool(gaps.std() < COMB_JITTER * gaps.mean())


def split_neighbours(f: np.ndarray, p: np.ndarray, noise: float, mine: np.ndarray, width_hz: float):
    """Touching signals: keep what belongs to the chosen width -> (bins kept, cuts in Hz, stronger neighbour in Hz or None).

    On each side the strongest peak OUTSIDE the chosen width is compared with the strongest inside. With a dip at least
    SPLIT_DB below both between them they are two signals: cut there. An outside peak that is stronger with no such dip
    means the chosen band is only that neighbour's skirt: nothing can be cut, but it must be said. When both sides have
    such a peak the choice sits between two parts of one signal (the tones of FSK): left alone."""
    df = f[1] - f[0]
    w = max(1, int(round(width_hz / 20 / df)))
    ps = ndimage.uniform_filter1d(np.where(mine, p, noise), w, mode="nearest")
    half, r = width_hz / 2, 10 ** (SPLIT_DB / 10)
    inside = np.abs(f) <= half
    cuts, skirt = [], []
    if inside.sum() < 5 or not mine.any():
        return mine, [], None
    for sgn in (-1, 1):
        out = np.flatnonzero(mine & (sgn * f > half))
        if not len(out):
            continue
        k = out[np.argmax(ps[out])]                              # the strongest peak outside, on this side
        if ps[k] < r * noise or ps[k] < ps[inside].max() * 10 ** (-NEIGHBOUR_MAX_BELOW_DB / 10):
            continue
        path = np.flatnonzero((sgn * f >= -half / 2) & (sgn * f <= sgn * f[k]))     # from inside the choice to that peak
        d = path[np.argmin(ps[path])]
        own = inside & (sgn * f < sgn * f[d])
        if own.any() and ps[own].max() >= r * ps[d] and ps[k] >= r * ps[d]:
            seen = (sgn * f >= -half) & (sgn * f <= sgn * f[k])
            if _is_comb(f, (ps > r * ps[d]) & seen):
                continue                                         # the evenly spaced lines of one signal, not two signals
            cuts.append((sgn, float(f[d]), float(f[k]), bool(ps[k] > ps[own].max())))
        elif ps[k] >= r * ps[np.abs(f) <= half / 2].max():
            skirt.append(float(f[k]))
    keep = mine.copy()
    for sgn, fd, _, _ in cuts:
        keep &= sgn * f < sgn * fd
    if not (keep & inside).any():
        return mine, [], None
    strong = [fk for _, _, fk, s in cuts if s]
    return keep, [fd for _, fd, _, _ in cuts], (skirt[0] if len(skirt) == 1 else None) if skirt else (strong[0] if strong else None)


def _wider_signal(x: np.ndarray, fs: float, offset_hz: float, level: float) -> tuple[float, float | None]:
    """(noise density of the whole capture, width of the signal the selection lies in, or None): the stretch around
    offset_hz where the smoothed spectrum stays within INSIDE_DB of the selection's own level."""
    f, p = fast.welch(x, fs, 2048)
    f, p = np.fft.fftshift(f), np.fft.fftshift(p)
    ok = np.abs(f) < SPAN_FRAC * fs
    f, p = f[ok], p[ok]
    floor, _ = fcme(p, threshold_factor(1e-3, 0.95 * (2 * len(x) / 2048 - 1)), 0.1)
    up = p > max(floor * 2, level * 10 ** (-INSIDE_DB / 10))
    up = _fill_runs(up, False, 4)                       # OFDM's empty centre, dips between Bessel lines
    k = int(np.argmin(np.abs(f - offset_hz)))
    if not up[k]:
        return floor, None
    lab, _ = ndimage.label(up)
    b = np.flatnonzero(lab == lab[k])
    return floor, float((b[-1] - b[0] + 1) * (f[1] - f[0]))


def _bandwidths(f: np.ndarray, p: np.ndarray, noise: float, sig: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """(centre, 99 % OBW, -26 dB BW, signal power, lower edge, upper edge of the OBW) from a channel PSD (linear, per Hz).
    Only the bins FCME judged to be signal count: summing (power - noise) over every
    bin would add up the noise's own fluctuations and inflate the bandwidth."""
    df = f[1] - f[0]
    s = np.where(sig, np.clip(p - noise, 0, None), 0.0)
    total = s.sum()
    if total <= 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    c = np.cumsum(s) / total
    lo, hi = np.interp([0.005, 0.995], c, f)
    centre = float(np.sum(f * s) / total)
    pk = np.where(sig, p, 0.0)
    above = np.where(sig & (p >= pk.max() * 10 ** (-26 / 10)))[0]
    bw26 = float((above[-1] - above[0] + 1) * df)
    return centre, float(hi - lo), bw26, float(total * df), float(lo), float(hi)


def _mavg(x: np.ndarray, w: int) -> np.ndarray:
    """Moving average over w samples, centred; linear time whatever w is (a direct
    convolution with a 1 ms window at 20 MS/s took ~50 s per inspection)."""
    return fast.mavg(x, w)


def _fill_runs(mask: np.ndarray, value: bool, min_len: int) -> np.ndarray:
    """Flip runs of `value` shorter than min_len that lie between runs of the other value
    (value=False: close short gaps; value=True: remove short blips). Linear time; the same
    result as binary closing/opening for 1-D runs away from the ends."""
    if min_len <= 1 or not mask.any() or mask.all():
        return mask
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)       # runs of True: [start, end)
    out = mask.copy()
    if value:                                   # short True runs
        for a, b in zip(starts, ends):
            if b - a < min_len:
                out[a:b] = False
    else:                                       # short False runs between True runs
        for a, b in zip(ends[:-1], starts[1:]):
            if b - a < min_len:
                out[a:b] = True
    return out


def _band_filter(fa: np.ndarray, cutoff: float) -> np.ndarray:
    """The signal's band: flat to the cutoff, then a cosine roll-off to 2x (a sharp edge would ring)."""
    return np.where(fa <= cutoff, 1.0, np.where(fa < 2 * cutoff, np.cos(np.pi / 2 * (fa - cutoff) / cutoff) ** 2, 0.0))


def _band(n: int, fs: float, cutoff: float, centre: float = 0.0, lo: float = -np.inf, hi: float = np.inf) -> tuple[np.ndarray, float]:
    """(_band_filter around `centre` on the n FFT bins, its noise bandwidth in Hz); 0 outside lo < f < hi. Computed only where it is not 0."""
    H, df, total = np.zeros(n, np.float32), fs / n, 0.0
    w = min(2 * cutoff, fs / 2)
    a, b = int(np.ceil((centre - w) / df)), int(np.floor((centre + w) / df)) + 1
    b = min(b, a + n)
    fa, fb = int(np.ceil((centre - cutoff) / df)) + 1, int(np.floor((centre + cutoff) / df))      # flat between these bins
    inside = lo <= -fs / 2 and hi >= fs / 2
    for i, j, flat in ((a, min(max(fa, a), b), False), (min(max(fa, a), b), max(min(fb, b), min(max(fa, a), b)), True), (max(min(fb, b), min(max(fa, a), b)), b, False)):
        for i in range(i, j, 1 << 20):
            z = min(j, i + (1 << 20))
            if flat and i >= 0 and z <= n // 2 and (inside or (lo < i * df and z * df < hi)):       # all ones, nothing cut
                H[i:z] = 1.0
                total += z - i
                continue
            if flat and z <= 0 and i >= -(n // 2) and (inside or (lo < i * df and z * df < hi)):
                H[n + i:n + z] = 1.0
                total += z - i
                continue
            k = np.arange(i, z)
            h = np.ones(len(k)) if flat else _band_filter(np.abs(k * df - centre), cutoff)
            if not inside:
                f = (k * df + fs / 2) % fs - fs / 2
                h[(f <= lo) | (f >= hi)] = 0.0
            total += float(np.dot(h, h))
            q = k[0] % n
            m = min(len(k), n - q)                    # past the last bin it goes on at the first
            H[q:q + m], H[:len(k) - m] = h[:m], h[m:]
    return H, total / n * fs


def _noise_burst_rate(fsc: float, cutoff: float, noise: float, w_sm: int, noise_power: float, min_run: int) -> float:
    """Bursts per second that noise ALONE produces with these settings (density `noise` per Hz,
    the same band filter, smoothing, threshold and gap rules). Simulated on <= 0.1 s."""
    n = int(min(max(0.05 * fsc, 1 << 14), 2_000_000))
    rng = np.random.default_rng(12345)
    z = np.sqrt(noise * fsc / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    Z = sp_fft.fft(z, workers=-1) * _band_filter(np.abs(np.fft.fftfreq(n, 1 / fsc)), cutoff)
    env = _mavg(np.abs(sp_fft.ifft(Z, workers=-1)) ** 2, w_sm)
    b, _ = _bursts(env, fsc, noise_power, min_run=min_run, frames=False)
    return b.count / (n / fsc)


def _bursts(env: np.ndarray, fs_env: float, noise_power: float, min_run: int = MIN_RUN,
            frames: bool = True, slow_rule: bool = True) -> tuple[Bursts, np.ndarray]:
    on_thr, off_thr = noise_power * 10 ** (ON_DB / 10), noise_power * 10 ** (OFF_DB / 10)
    # Hysteresis without a loop: every stretch above +3 dB that reaches +6 dB somewhere is "on"
    n = len(env)
    s, e = fast.runs(env > off_thr)
    hit = fast.over_runs(np.maximum, env, s, e) > on_thr
    s, e = s[hit], e[hit]
    # Edges at half power (-3 dB) of each burst's own level, not near the noise:
    # a strong burst's edges ramp down over several samples (filter transition), and a
    # threshold just above the noise would make every burst look longer.
    if len(s):
        # the burst's level: a high percentile, so a region that spans several bursts and
        # the gaps between them is still judged by the bursts
        level = np.array([_p90(env[a:b]) for a, b in zip(s, e)])
        s, e = fast.runs(env >= fast.paint(n, s, e, (level / 2).astype(env.dtype), np.inf))
    # Blips and dips shorter than the envelope can resolve are noise, not bursts or gaps:
    # close gaps shorter than min_run (inside bursts), remove blips shorter than min_run
    s, e = fast.fill_runs(s, e, min_run)
    n_on = int((e - s).sum())
    duty = n_on / n
    on_power = round(float(10 * np.log10(fast.over_runs(np.add, env, s, e, np.float64).sum() / n_on + 1e-30)), 1) if n_on else None
    if duty > 0.97 or (slow_rule and _slowly_on(env, fs_env, off_thr)):
        return Bursts(True, 0, duty, on_power_dbfs=on_power), np.ones(n, bool)
    return _burst_stats(fast.paint(n, s, e), env, fs_env, min_run, frames)


def _p90(v: np.ndarray) -> float:
    """np.percentile(v, 90)"""
    q = 0.9 * (len(v) - 1)
    k = int(q)
    if k + 1 >= len(v):
        return float(v.max())
    a = np.partition(v, (k, k + 1))
    return float(a[k]) + (float(a[k + 1]) - float(a[k])) * (q - k)


def _slowly_on(env: np.ndarray, fs_env: float, off_thr: float) -> bool:
    """Continuous or not is judged on a 1 ms average: a weak continuous signal flickers
    around the threshold sample by sample, but its average stays clearly above the noise."""
    return bool((_mavg(env, max(1, int(1e-3 * fs_env))) > off_thr).mean() > 0.97)


def _burst_stats(on: np.ndarray, env: np.ndarray, fs_env: float, min_run: int, frames: bool = True) -> tuple[Bursts, np.ndarray]:
    """Lengths, gaps, period and frames of the bursts in an on/off mask."""
    starts, ends = fast.runs(on)
    n_on = int((ends - starts).sum())
    duty = n_on / len(on)
    on_power = round(float(10 * np.log10(fast.over_runs(np.add, env, starts, ends, np.float64).sum() / n_on + 1e-30)), 1) if n_on else None
    # ignore a burst cut by the start or end of the capture when measuring lengths
    full = [(a, b) for a, b in zip(starts, ends) if a > 0 and b < len(on)]
    ms = lambda v: round(float(v) / fs_env * 1e3, 3)
    stat = lambda a: {"min": ms(np.min(a)), "median": ms(np.median(a)), "max": ms(np.max(a))} if len(a) else {}
    lengths = [b - a for a, b in full]
    gaps = [s - e for e, s in zip(ends[:-1], starts[1:])]
    period = ms(np.median(np.diff(starts))) if len(starts) > 2 else None
    # Frames: groups of pulses separated by silences much longer than the typical gap
    # (a key fob: ~1 ms pulses in frames of hundreds of ms, 10+ ms apart).
    packets, packet_len, packet_period = 0, {}, None
    n_complete = n_partial = n_stray = 0
    ppf = None
    if frames and len(gaps) >= 2:
        long_gap = max(5 * np.median(gaps), 2 * min_run)
        splits = [i + 1 for i, g in enumerate(gaps) if g > long_gap]
        if splits:
            bounds = [0] + splits + [len(starts)]
            groups = list(zip(bounds[:-1], bounds[1:]))                       # pulse index ranges
            sizes = np.array([b - a for a, b in groups])
            # an isolated pulse or two between frames of many pulses is a noise spike, not a frame
            # (judged against the largest group: with two blips and one frame the median is a blip)
            stray = sizes < 3 if sizes.max() >= 10 else np.zeros(len(groups), bool)
            n_stray = int(sizes[stray].sum())
            frames = [(starts[a], ends[b - 1], b - a) for (a, b), st in zip(groups, stray) if not st]
            # a frame closer to the capture's start or end than a frame gap may have been cut there
            whole = [(a, b, k) for a, b, k in frames if a >= long_gap and len(on) - b >= long_gap]
            packets, n_complete = len(frames), len(whole)
            n_partial = packets - n_complete
            packet_len = stat([b - a for a, b, _ in whole])
            ppf = float(np.median([k for *_, k in whole])) if whole else None
            started = [a for a, _, _ in frames if a >= long_gap]              # starts that were captured
            packet_period = ms(np.median(np.diff(started))) if len(started) >= 2 else None
            if n_stray:                                                       # pulse statistics without them
                keep = [i for (a, b), st in zip(groups, stray) if not st for i in range(a, b)]
                lengths = [ends[i] - starts[i] for i in keep if starts[i] > 0 and ends[i] < len(on)]
                kept = set(keep)
                gaps = [starts[i + 1] - ends[i] for i in keep[:-1] if i + 1 in kept]
    return Bursts(False, int(len(starts)) - n_stray, duty, stat(lengths), stat(gaps), period, on_power,
                  packets, packet_len, packet_period, n_complete, n_partial, n_stray, ppf), on


def _calm_bursts(pw: np.ndarray, fs: float, noise_bw: float, noise_power: float, min_run: int, frames: bool = True):
    """Burst search on an envelope as calm as the signal allows -> (Bursts, on, averaging in samples).

    Averaging K independent noise samples makes noise cross +6 dB with probability ~exp(-K (3 - ln 4)):
    1 in 25 looks at K = 2 (the old 4-sample average), 1 in 400 000 at K = 8. But too much averaging
    hides short pulses and gaps. So the calmest envelope is taken that hides nothing:
      - what it calls "on" is not silent on a K = 4 envelope (a fade of the signal rarely reaches the noise, a gap does);
      - no stretch that a K = 8 envelope calls loud is missing from it (counted by energy: a faint blip does not decide);
      - the main bursts (within MAIN_DB of the strongest) and their gaps are at least CLEAR_LEN times its own averaging long.
    If none fits, the one that hides least."""
    looks = lambda k: max(ENV_WIN if k <= 4 else 1, int(np.ceil(k * fs / noise_bw)))
    made = {}

    def smooth(w):                                    # the same averaging is asked for more than once
        if w not in made:
            made[w] = _mavg(pw, w)
        return made[w]
    fine = np.percentile(smooth(looks(4))[::max(1, looks(4) // 2)], 99) >= noise_power * 10 ** (FINE_DB / 10)
    silent = smooth(looks(2 if fine else 4)) < noise_power * 10 ** (OFF_DB / 10)
    e8 = smooth(looks(8))
    ls, le = fast.runs(e8 > noise_power * 10 ** (ON_DB / 10))
    loud_e = fast.over_runs(np.add, e8, ls, le, np.float64)
    total = float(loud_e.sum())
    keyed = silent.mean() > KEYED_SILENCE            # silent a large share of the time: on/off keying, however fast
    best = None
    for k in CALM_LOOKS + ((2,) if fine else ()):
        w = looks(k)
        if w > len(pw) // 4:
            continue
        env = smooth(w)
        b, on = _bursts(env, fs, noise_power, min_run=max(min_run, w // 2), frames=frames, slow_rule=False)
        # "continuous because its 1 ms average never reaches the noise" is for weak or fading signals, not for
        # strong packets over a faint background
        if not keyed and not b.continuous and not (on.any() and env[on].mean() >= 10 ** (PACKET_CONTRAST_DB / 10) * env[~on].mean()):
            if _slowly_on(env, fs, noise_power * 10 ** (OFF_DB / 10)):
                b, on = Bursts(True, 0, b.duty, on_power_dbfs=b.on_power_dbfs), np.ones(len(env), bool)
        n_on = int(on.sum())
        # loud stretches with no burst at all in them (the reference's own blur reaches past every edge: not a miss)
        hit = fast.over_runs(np.logical_or, on, ls, le).astype(bool)
        missed = float(loud_e[~hit].sum()) / total if total > 0 else 0.0
        # noise makes a weak burst look silent now and then: about 2 (noise / burst power)^2 of it (6 % at 8 dB, 0.8 % at 12 dB)
        hidden = max(0.0, (silent & on).sum() / n_on - 2 * (noise_power / float(pw[on].mean())) ** 2) if n_on else 0.0
        unresolved = 0.0
        if n_on and not b.continuous:
            bs, be = fast.runs(on)
            pk = fast.over_runs(np.maximum, env, bs, be)
            main = pk >= pk.max() * 10 ** (-MAIN_DB / 10)
            ln, gp = (be - bs)[main], bs[main][1:] - be[main][:-1]
            short = np.percentile(ln, 10) < CLEAR_LEN * w or (len(gp) > 0 and np.percentile(gp, 10) < CLEAR_LEN * w)
            unresolved = SILENT_MAX if short else 0.0
        cost = max(missed, hidden) + unresolved
        if best is None or cost < best[0]:
            best = (cost, b, on, w)
        if cost <= SILENT_MAX and not unresolved:
            break
    if best is None:                                  # hardly any samples: the old envelope
        b, on = _bursts(_mavg(pw, ENV_WIN), fs, noise_power, min_run=min_run, frames=frames)
        return b, on, ENV_WIN
    return best[1:]


def _drop_noise_bursts(on: np.ndarray, env: np.ndarray, fs: float, H, noise: float, w: int, noise_power: float, min_run: int):
    """Judge every burst by itself: one that is not clearly longer or stronger than what noise alone produces in as long a
    capture with the same settings is dropped (the old check compared the NUMBER of bursts and threw clean long packets away with the blips)."""
    n = int(min(max(len(on), 1 << 14), 2_000_000))
    rng = np.random.default_rng(12345)
    z = (np.sqrt(noise * fs / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))).astype(np.complex64)
    e = _mavg(fast.power(sp_fft.ifft(sp_fft.fft(z) * H(n))), w)
    b, o = _bursts(e, fs, noise_power, min_run=min_run, frames=False)
    if b.continuous or not o.any():
        return on, 0
    os_, oe = fast.runs(o)
    longest, strongest = (oe - os_).max(), e[o].max()
    s, t = fast.runs(on)
    if not len(s):
        return on, 0
    bad = (t - s <= BLIP_LEN * longest) & (fast.over_runs(np.maximum, env, s, t) <= strongest * 10 ** (BLIP_DB / 10))
    return fast.paint(len(on), s[~bad], t[~bad]), int(bad.sum())


def _spectrum_while_on(y: np.ndarray, fs: float, on: np.ndarray, nfft_max: int):
    """Spectrum of the stretches that hold activity -> (f, density, independent averages, scale), or None.

    Hann windows with 75 % overlap weigh every sample equally, so the energy of a burst is counted exactly once whatever
    its position; `scale` turns the mean density of the chosen stretches into the density WHILE ON. No sample is cut or
    glued, so no artificial edges appear in the spectrum."""
    d = np.flatnonzero(np.diff(np.r_[False, on, False].astype(np.int8)))
    a, z = d[::2], d[1::2]
    typical = lambda ln: np.sort(ln)[np.searchsorted(np.cumsum(np.sort(ln)), ln.sum() / 2)]      # half of the on-time is in longer ones
    L = typical(z - a)
    keep = (a[1:] - z[:-1]) > 3 * L                      # a pulse train (short gaps) is one stretch
    L = typical(z[np.r_[keep, True]] - a[np.r_[True, keep]])
    n_on = int(on.sum())
    nfft = int(np.clip(2 ** np.floor(np.log2(max(min(L, n_on / 4), 1))), 64, nfft_max))
    if len(y) < 2 * nfft:
        return None
    hop, win = nfft // 4, np.hanning(nfft + 1)[:-1].astype(np.float32)
    c = np.r_[0, np.cumsum(on)]
    st = np.arange(0, len(y) - nfft + 1, hop)
    pick = c[st + nfft] - c[st] > 0
    st = st[pick]
    if not len(st):
        return None
    p = np.zeros(nfft)
    for i in range(0, len(st), 2048):
        seg = y[st[i:i + 2048, None] + np.arange(nfft)]
        p += (np.abs(sp_fft.fft(seg * win, axis=1, workers=-1)) ** 2).sum(0)
    p /= len(st) * fs * np.sum(win ** 2)
    k_eff = max(1.0, 0.52 * len(st))                     # independent averages of Hann windows at 75 % overlap
    return np.fft.fftfreq(nfft, 1 / fs), p, k_eff, len(st) * hop / n_on


def _fsk_levels(inst_f: np.ndarray, on: np.ndarray, width_hz: float) -> list[float]:
    """Clusters of the instantaneous frequency while the signal is on (2 or more = FSK hint)."""
    v = inst_f[on[: len(inst_f)]]
    if len(v) < 50:
        return []
    lim = max(width_hz / 2, 1.0)
    hist, edges = np.histogram(np.clip(v, -lim, lim), bins=64, range=(-lim, lim))
    hist = np.convolve(hist, [1, 2, 1], mode="same")
    peaks, _ = sps.find_peaks(hist, height=0.15 * hist.max(), distance=6, prominence=0.1 * hist.max())
    levels = [round(float((edges[i] + edges[i + 1]) / 2), 1) for i in peaks]
    # levels closer than a quarter of the signal's width are one level smeared by noise
    if not (len(levels) >= 2 and min(np.diff(levels)) > 0.25 * width_hz):
        return levels[:1]
    # FSK DWELLS on its levels (a whole symbol each); analog FM with tone-like audio also
    # piles up at its two extremes (a sine's arcsine distribution) but keeps sweeping between
    # them: require most of the on-time near a level (FM <= ~0.66, 2-FSK >= ~0.8 on synthetic data)
    lv = np.asarray(levels)
    near = np.min(np.abs(v[:, None] - lv[None, :]), axis=1) < 0.2 * np.min(np.diff(lv))
    return levels if near.mean() >= FSK_MIN_DWELL else levels[:1]


def _carrier_fraction(f: np.ndarray, p: np.ndarray, noise: float, mine: np.ndarray, sig_power: float) -> float:
    """Share of the signal's power in its strongest line (+-3 bins: the window's main lobe).
    AM, OOK/ASK and weak-index FM have a carrier; PSK/QAM, FSK with balanced data do not."""
    if sig_power <= 0 or not mine.any():
        return 0.0
    k = int(np.argmax(np.where(mine, p, 0)))
    sl = slice(max(k - 3, 0), k + 4)
    return float(min(1.0, np.sum(np.maximum(p[sl] - noise, 0)) * (f[1] - f[0]) / sig_power))


def _am(yb: np.ndarray, fs: float, noise_power: float) -> tuple[float, float | None]:
    """Modulation depth and audio tone from the envelope of a carrier.

    For AM, |x| = A (1 + m s(t)). Its spread around the mean, minus the spread the
    noise alone causes (variance ~ noise power / 2 at good SNR), gives m * rms(s);
    for a sine s, rms = 1/sqrt(2), so m = sqrt(2) * std / mean (a sine-equivalent depth).
    The audio tone is reported only when one line holds most of the envelope's power."""
    a = np.abs(yb)
    mean = a.mean()
    var = max(a.var() - noise_power / 2, 0.0)
    depth = float(np.sqrt(2 * var) / (mean + 1e-20))
    ac = a - mean
    spec = np.abs(np.fft.rfft(ac * np.hanning(len(ac)))) ** 2
    f = np.fft.rfftfreq(len(ac), 1 / fs)
    spec[f < 20] = 0                                    # slow fading is not audio
    k = int(np.argmax(spec))
    tone = spec[max(k - 3, 0):k + 4].sum() / (spec.sum() + 1e-30)
    return depth, (float(f[k]) if tone > 0.5 else None)


def _symbol_rate(y: np.ndarray, fs: float, obw: float) -> tuple[float, float] | None:
    """The spectral line of |y|^2 at the symbol rate (linear modulations only)."""
    n = 1 << int(np.ceil(np.log2(len(y))))
    a, b = int(np.floor(0.25 * obw * n / fs)) + 1, int(np.ceil(min(1.3 * obw, 0.45 * fs) * n / fs))      # the bins between
    if b - a < 8:
        return None
    band = _envelope_lines(y, n, a, b)
    k = int(np.argmax(band))
    line_db = 20 * np.log10(band[k] / (np.median(band) + 1e-20))
    return (float((a + k) * fs / n), float(line_db)) if line_db > SYMBOL_LINE_DB else None


def _envelope_lines(y: np.ndarray, n: int, a: int, b: int) -> np.ndarray:
    """Bins a to b of the (Hann) spectrum of |y|^2 without its mean, n points."""
    e = fast.power(y)
    e -= e.mean(dtype=np.float64).astype(e.dtype)
    m = len(e)

    def f(i, j):
        e[i:j] *= (0.5 - 0.5 * np.cos(2 * np.pi / (m - 1) * np.arange(i, j))).astype(e.dtype)
    fast.pieces(f, m)
    return np.abs(sp_fft.rfft(e, n)[a:b])


def _line_db_at(y: np.ndarray, fs: float, f0: float) -> float | None:
    """Strength of the |y|^2 spectral line at f0 over its surroundings (+-20 % of f0), in dB."""
    if len(y) < 4096:
        return None
    n = 1 << int(np.ceil(np.log2(len(y))))
    lo = max(0, int(0.8 * f0 * n / fs) - 1)
    spec = _envelope_lines(y, n, lo, min(n // 2 + 1, int(1.2 * f0 * n / fs) + 4))
    f = (lo + np.arange(len(spec))) * fs / n
    near = (np.abs(f - f0) < 0.2 * f0) & (np.abs(f - f0) > 3 * fs / n)
    if near.sum() < 8:
        return None
    k = np.argmin(np.abs(f - f0))
    return float(20 * np.log10(spec[max(k - 2, 0):k + 3].max() / (np.median(spec[near]) + 1e-20)))


def _constellation(y: np.ndarray, fs: float, rs: float) -> tuple[np.ndarray, int, float]:
    """Sample at the symbol instants, then remove the residual frequency and phase.

    M-th power method: raising M-PSK symbols to the power M removes the data, leaving
    a pure tone at M x the residual frequency. The M (2 or 4) whose tone is sharpest
    is the order hint, and the tone's position gives the residual frequency."""
    sps_target = 8
    frac = Fraction(sps_target * rs / fs).limit_denominator(200)
    z = sps.resample_poly(y, frac.numerator, frac.denominator)
    phase = int(np.argmax([np.mean(np.abs(z[k::sps_target]) ** 2) for k in range(sps_target)]))
    pts = z[phase::sps_target]
    pts = pts / (np.sqrt(np.mean(np.abs(pts) ** 2)) + 1e-20)
    n = 1 << int(np.ceil(np.log2(len(pts)) + 2))
    best, best_ratio, best_f = 2, 0.0, 0.0
    ratios = {}
    for m in (2, 4):
        spec = np.abs(np.fft.fft(pts ** m, n))
        k = int(np.argmax(spec))
        ratio = spec[k] / (np.mean(spec) + 1e-20)
        ratios[m] = ratio
        if ratio > best_ratio:
            best, best_ratio, best_f = m, ratio, np.fft.fftfreq(n)[k] / m      # cycles per symbol
    pts = pts * np.exp(-2j * np.pi * best_f * np.arange(len(pts)))
    # what is left: a slow phase wander, followed with a running average of the M-th power
    ph = np.unwrap(np.angle(sps.lfilter(np.ones(64) / 64, 1, pts ** best))) / best
    pts = pts * np.exp(-1j * ph)
    # how much sharper the winning order's line is than the other's (1 = no preference)
    return pts, best, float(best_ratio / (ratios[6 - best] + 1e-20))


def inspect(x: np.ndarray, fs: float, offset_hz: float, width_hz: float, f_tuned_hz: float = 0.0,
            fixes: Fixes = Fixes(), _on_only: bool = True, _made: tuple | None = None) -> Inspection:
    """Measure the signal at `offset_hz` (relative to the I/Q's centre), about `width_hz` wide."""
    y, fsc = _made[0] if _made else _channel(x, fs, offset_hz, width_hz)
    dec = int(round(fs / fsc))
    notes = []
    # 2. spectrum of the channel
    nfft = int(min(4096, max(256, 2 ** np.floor(np.log2(len(y) / 8)))))
    f, p = _made[1] if _made else fast.welch(y, fsc, nfft)
    made = ((y, fsc), (f, p), _made[2] if _made else fast.fft(y))
    f, p = np.fft.fftshift(f), np.fft.fftshift(p)
    # analysed: inside the channel's untapered part AND inside the trusted part of the capture
    # (bins beyond the span's edge are filter roll-off, or wrapped around from the other side)
    in_span = np.abs(f + offset_hz) < SPAN_FRAC * fs
    flat = in_span & (np.abs(f) < (0.4 if dec > 1 else 0.5) * fsc)
    f, p = f[flat], p[flat]
    k_eff = max(1.0, 0.95 * (2 * len(y) / nfft - 1))  # Welch segments (50 % overlap)
    # Activity first: search the CHOSEN band for bursts; if the signal is on only part of the time, measure its
    # spectrum only there (averaged over the silences, a 10 ms packet in 0.5 s loses 17 dB and "is not there")
    on_scale, act_share = 1.0, 1.0
    if fixes.activity_first and _on_only:
        n0, _ = fcme(p, threshold_factor(1e-3, k_eff), 0.1)
        H0, bw0 = _band(len(y), fsc, max(width_hz / 2, 500.0), 0.0, -SPAN_FRAC * fs - offset_hz, SPAN_FRAC * fs - offset_hz)
        if bw0 > 0:
            pw0 = fast.power(fast.fft(made[2] * H0, inverse=True))
            run0 = max(MIN_RUN, int(2 * fsc / max(width_hz, 1e3)))
            b0, on0, w0 = _calm_bursts(pw0, fsc, bw0, n0 * bw0, run0, frames=False)
            if not b0.continuous and on0.any():
                on0, _ = _drop_noise_bursts(on0, _mavg(pw0, w0), fsc, lambda m: _band(m, fsc, max(width_hz / 2, 500.0))[0],
                                            n0, w0, n0 * bw0, max(run0, w0 // 2))
            # a steady signal just under the threshold also has "loud" moments, but no silence between them
            if not b0.continuous and 0 < on0.mean() < ON_ONLY_BELOW and pw0[on0].mean() >= 10 ** (CONTRAST_DB / 10) * pw0[~on0].mean():
                got = _spectrum_while_on(y, fsc, on0, nfft)
                if got is not None:
                    fo, po, ko, on_scale = got
                    fo, po = np.fft.fftshift(fo), np.fft.fftshift(po)
                    ok = (np.abs(fo + offset_hz) < SPAN_FRAC * fs) & (np.abs(fo) < (0.4 if dec > 1 else 0.5) * fsc)
                    f, p, k_eff, act_share, nfft = fo[ok], po[ok], ko, float(on0.mean()), len(fo)
    # the detector's noise estimate, inside the channel (start low: a wide signal can fill most of it)
    noise, clean = fcme(p, threshold_factor(1e-3, k_eff), 0.1)
    mine = own_signal(f, ~clean, width_hz)
    neighbour, cuts = None, []
    if fixes.split_neighbours:
        mine, cuts, neighbour = split_neighbours(f, p, noise, mine, width_hz)
        if cuts:
            notes.append("A neighbour touches this signal: cut at the dip between them (" + ", ".join(f"{1e-6 * (f_tuned_hz + offset_hz + q):.4f}" for q in cuts)
                         + " MHz)." + (" The neighbour is the stronger one." if neighbour is not None else ""))
    # other signals: pieces outside ours that stand clear of the noise (single-bin
    # FCME false alarms, ~pfa x bins of them, are not signals)
    # ... and that are not far weaker than ours (a signal's own skirts and sidelobes, e.g. the
    # comb of a pulse train, lie tens of dB down and are excluded from its measurement anyway)
    peak = p[mine].max() if mine.any() else 0.0
    if (~clean & ~mine & (p > noise * 10 ** (OTHER_MIN_DB / 10)) & (p > peak * 10 ** (-OTHER_MAX_BELOW_DB / 10))).any():
        notes.append("Other signals share this channel; only the one at the requested frequency is measured.")
    centre, obw, bw26, sig_power, edge_lo, edge_hi = _bandwidths(f, p, noise, mine)
    peak_own = float(p[mine].max()) if mine.any() else 0.0
    # Wider than the width asked for: the signal reaches the edge of what is analysed, or
    # its occupied bandwidth is well over the request. Only a slice of it is seen (an FM
    # station through a 20 kHz window swings in and out and looks bursty or digital), so
    # bandwidths are lower bounds and no modulation hint is given.
    too_narrow = bool(dec > 1 and mine.any() and
                      (np.abs(f[mine]).max() >= EDGE_FRAC * fsc or obw > WIDER_RATIO * width_hz))
    # Past the captured span: the signal reaches an analysed edge that is the span's own edge.
    df_ = f[1] - f[0]
    lo_is_span = f[0] + offset_hz <= -SPAN_FRAC * fs + 2 * df_
    hi_is_span = f[-1] + offset_hz >= SPAN_FRAC * fs - 2 * df_
    # judged on the occupied bandwidth's edges (a stray noise bin near the edge must not count)
    margin = max(2 * df_, 0.015 * fs)
    beyond_span = bool(mine.any() and obw > 0 and ((lo_is_span and centre - obw / 2 <= f[0] + margin) or
                                                   (hi_is_span and centre + obw / 2 >= f[-1] - margin)))
    on_skirt = neighbour is not None and not cuts           # the choice is only the edge of a stronger signal
    partial = too_narrow or beyond_span or on_skirt
    if obw >= 0.8 * fsc and dec > 1:
        notes.append("The signal fills most of the channel: the bandwidths may be underestimated.")
    noise_in_obw = noise * max(obw, fsc / nfft)
    sig_power = sig_power * on_scale                     # while on (1.0 for a steady signal)
    snr = 10 * np.log10(sig_power / noise_in_obw) if sig_power > 0 else -np.inf
    # 3. bursts, on the envelope of the signal's own band only (a narrow signal then
    #    competes with little noise; its edges can't be sharper than ~1/bandwidth anyway)
    cutoff = max(0.8 * obw, 2 * fsc / len(y), 500.0)
    # flat to the cutoff, then a cosine roll-off to 2x: a sharp edge would ring between bursts.
    # Filtered around the centre, then the centre is moved to 0 Hz (one FFT of the channel serves both searches)
    H, band_hz = _band(len(y), fsc, cutoff, centre)
    yb = fast.shift(fast.fft(made[2] * H, inverse=True), centre / fsc)     # the signal's band only, centred at 0 Hz
    pw = fast.power(yb)
    env = _mavg(pw, ENV_WIN)
    noise_power = noise * 3 * cutoff                   # noise power in that band (flat 2x cutoff + roll-off)
    if fixes.activity_first:
        band_bw = band_hz                              # exact, also where the filter passes the channel's edge
        noise_power = noise * band_bw
    # Noise-like (OFDM-like: Wi-Fi, LTE, DVB-T): a flat spectrum, an envelope spread like
    # noise's, no carrier. Its envelope fades within each packet (many subcarriers adding up),
    # so pulse logic would chop one packet into hundreds of "pulses": smooth over about one
    # OFDM symbol and close gaps shorter than PACKET_SMOOTH_S instead, and do not group frames.
    carrier = _carrier_fraction(f, p, noise, mine, sig_power / on_scale)
    band = mine & (np.abs(f - centre) <= obw / 2)
    q = np.clip(p[band] - noise, 1e-30, None)
    flatness = float(np.exp(np.mean(np.log(q))) / np.mean(q)) if band.sum() >= 8 else None
    rough_on = env > noise_power * 4
    a_on = np.abs(yb[rough_on]) if rough_on.sum() > 100 else np.abs(yb)
    spread = float(a_on.std() / (a_on.mean() + 1e-20))
    noise_like = bool(flatness is not None and flatness >= NOISE_LIKE_FLATNESS and spread >= NOISE_LIKE_CV
                      and carrier < NOISE_LIKE_CARRIER and obw >= 100e3)
    min_run = max(MIN_RUN, int(fsc / cutoff))
    env_b, w_sm = env, ENV_WIN
    packetized = False
    if noise_like:
        w_sm = max(ENV_WIN, int(PACKET_SMOOTH_S / 2 * fsc))
        env_b = env if fixes.activity_first else _mavg(pw, w_sm)
        min_run = max(min_run, int(PACKET_SMOOTH_S * fsc))
    if fixes.activity_first:
        # the calm envelope; first without knowing what the signal is, then its envelope spread is judged on the
        # true on-time only (noise blips and burst edges made real BLE packets look "OFDM-like")
        base_run = max(MIN_RUN, int(fsc / cutoff))
        bursts, on, w_sm = _calm_bursts(pw, fsc, band_bw, noise_power, base_run)
        if on.sum() > 100 and not bursts.continuous:
            core = ndimage.binary_erosion(on, iterations=1) if on.sum() < 1000 else on
            a_on = np.abs(yb[core]) if core.sum() > 50 else np.abs(yb[on])
            spread = float(a_on.std() / (a_on.mean() + 1e-20))
        noise_like = bool(flatness is not None and flatness >= NOISE_LIKE_FLATNESS and spread >= NOISE_LIKE_CV
                          and carrier < NOISE_LIKE_CARRIER and obw >= 100e3)
        min_run = base_run
        if noise_like and not bursts.continuous:
            min_run = max(base_run, int(PACKET_SMOOTH_S * fsc))
            bursts, on, w_sm = _calm_bursts(pw, fsc, band_bw, noise_power, min_run, frames=False)
    else:
        # the envelope cannot change faster than ~1/(2 x cutoff): shorter gaps are noise
        bursts, on = _bursts(env_b, fsc, noise_power, min_run=min_run, frames=not noise_like)
    if on_scale != 1.0 and bursts.continuous:            # on all the time after all: measure the whole capture
        return inspect(x, fs, offset_hz, width_hz, f_tuned_hz, fixes, _on_only=False, _made=made)
    if noise_like:
        bursts.unit = "packet"
    # Fragmentation test (data-driven, for wide signals not caught by the noise-like check, e.g.
    # real Wi-Fi mixing OFDM and DSSS packets): if smoothing the envelope over ~one OFDM symbol
    # merges the "pulses" into at least 5x fewer bursts, the fine structure was fading inside
    # packets, so report packets. Real pulse trains (key fobs: ~1 ms gaps) are not merged.
    elif not bursts.continuous and bursts.count > 20 and obw >= 100e3:
        w2 = max(ENV_WIN, int(PACKET_SMOOTH_S / 2 * fsc))
        mr2 = max(min_run, int(PACKET_SMOOTH_S * fsc))
        b2, on2 = _bursts(_mavg(pw, w2), fsc, noise_power, min_run=mr2, frames=False)
        if b2.count and bursts.count >= PACKETIZE_RATIO * b2.count:
            notes.append(f"The envelope fades many times inside each burst ({bursts.count} short pulses merge into "
                         f"{b2.count} bursts when smoothed over {PACKET_SMOOTH_S * 1e6:.0f} us): activity is "
                         "measured per packet.")
            bursts, on, w_sm, min_run = b2, on2, w2, mr2
            bursts.unit = "packet"
            packetized = True
    # Are these bursts real, or the noise crossing the threshold? Run the same burst detection
    # on noise alone (same density, filter, smoothing and threshold) and compare the rates. A weak
    # signal once gave "23 434 pulses" of ~1 us: exactly what the noise there produces.
    bursts_timed = True
    if fixes.activity_first and not bursts.continuous and on.any():
        env_w = _mavg(pw, w_sm)
        run_w = max(min_run, w_sm // 2)
        kept, n_bad = _drop_noise_bursts(on, env_w, fsc, lambda m: _band(m, fsc, cutoff)[0], noise, w_sm, noise_power, run_w)
        if n_bad and not kept.any():
            bursts_timed = False
            notes.append(f"Burst timing not measurable: the {n_bad} bursts found are neither longer nor stronger than what noise "
                         "alone produces with the same settings.")
            bursts = Bursts(False, 0, float(on.mean()), unit=bursts.unit)
        elif n_bad:
            unit = bursts.unit
            bursts, on = _burst_stats(kept, env_w, fsc, run_w, frames=not (noise_like or packetized))
            bursts.unit = unit
    elif not bursts.continuous and bursts.count:
        rate = bursts.count / (len(y) / fsc)
        noise_rate = _noise_burst_rate(fsc, cutoff, noise, w_sm, noise_power, min_run)
        if rate < NOISE_BURST_RATIO * noise_rate:
            bursts_timed = False
            notes.append(f"Burst timing not measurable: {rate:.0f} bursts/s found, but noise alone at this level "
                         f"crosses the threshold {noise_rate:.0f} times/s with the same settings. The signal is "
                         "too weak for its bursts to be timed; raise the gain or move closer.")
            bursts = Bursts(False, 0, float(on.mean()), unit=bursts.unit)
    if snr < 10:
        notes.append(f"Weak signal ({snr:.0f} dB SNR): bandwidth and burst timing are less reliable.")
    # 4. instantaneous frequency (Hz from the centre), on the signal's own band: outside
    #    it there is only noise, which would scramble the phase steps
    inst = fast.phase_steps(yb) * np.float32(fsc / (2 * np.pi))
    inst = _mavg(inst, ENV_WIN)
    levels = _fsk_levels(inst, on, max(obw, 1e3))
    inside_warning = None
    # 5. symbol rate + constellation (linear modulations only)
    # (the symbol rate reads only |x|^2, so the channel is moved to the signal's centre later, for the constellation)
    only_on = not bursts.continuous and on.sum() > 1000
    ys, centred = (y[on] if only_on else y), False
    if not fixes.own_envelope:
        mag = np.abs(ys)
        const_env = mag.std() / (mag.mean() + 1e-20) < CONST_ENV_CV and snr > 15
    else:
        # on the signal's own band (the channel is up to 3x wider and adds noise and neighbours that make any envelope
        # look uneven), and without the part of the spread that noise explains: std^2 ~ N / 2 for a constant |x|
        n_in = noise * band_hz
        own = yb
        if cuts:                                         # a touching neighbour was cut away: keep it out of here too
            H, own_hz = _band(len(y), fsc, cutoff, centre, np.nextafter(f[mine].min(), -np.inf), np.nextafter(f[mine].max(), np.inf))
            n_in = noise * own_hz
            own = fast.shift(fast.fft(made[2] * H, inverse=True), centre / fsc)
            ys, centred = (own[on] if only_on else own), True
        own_env = np.abs(own[on]) if only_on else np.abs(own)
        cv = np.sqrt(max(0.0, float(own_env.var()) - n_in / 2)) / (float(own_env.mean()) + 1e-20)
        # beside a strong steady carrier even a small swing is AM (a sine of depth m gives std/mean = m / sqrt 2)
        limit = AM_MIN_DEPTH / np.sqrt(2) if bursts.continuous and carrier >= AM_MIN_CARRIER else CONST_ENV_CV
        const_env = bool(cv < limit and snr >= CONST_ENV_SNR_DB)
    # AM-like: a continuous carrier whose envelope swings (more than noise would make
    # it). Its |x|^2 has a line at the audio tone, which must not be read as a symbol rate.
    am_depth = am_audio = None
    if bursts.continuous and not const_env and carrier >= AM_MIN_CARRIER and not partial:
        depth, audio = _am(yb, fsc, noise_power)
        if depth >= AM_MIN_DEPTH:
            am_depth, am_audio = round(depth, 3), (None if audio is None else round(audio, 1))
    # On/off keying (OOK/ASK): bursts of a carrier. Its pulse train puts lines in |x|^2 that
    # are not a symbol rate; the information is in the pulse timing.
    ook = bool(not bursts.continuous and bursts.count >= 3 and carrier >= AM_MIN_CARRIER and not partial)
    if fixes.activity_first and len(levels) > 1:         # two dwelt-on frequencies: packets of FSK, not a keyed carrier
        ook = False
    found = bool(mine.any() and (snr >= FOUND_SNR_DB or (
        bursts_timed and not bursts.continuous and bursts.on_power_dbfs is not None
        and bursts.on_power_dbfs - 10 * np.log10(noise_power) >= FOUND_BURST_DB)))
    # an envelope that fades inside its bursts (multicarrier-like) gives no trustworthy symbol line
    line = None if (const_env or am_depth is not None or ook or not found or partial or noise_like or packetized
                    or snr < SYMBOL_MIN_SNR_DB) else _symbol_rate(ys, fsc, max(obw, 1e3))
    rs, line_db = line if line else (None, None)
    if rs is not None and fixes.own_envelope and not RATE_PER_OBW[0] <= rs / max(obw, 1.0) <= RATE_PER_OBW[1]:
        notes.append(f"A |x|^2 line at {rs / 1e3:.1f} kHz was ignored: a PSK/QAM signal {obw / 1e3:.0f} kHz wide has a symbol rate of about "
                     f"{0.6 * obw / 1e3:.0f} to {obw / 1e3:.0f} kBd (FM stereo's 19 kHz pilot, for example, makes such lines).")
        rs = line_db = None
    if rs is not None and not bursts.continuous and (~on).sum() >= 4096:
        # a real symbol-rate line exists only while the signal is on; one that is also there in
        # the gaps comes from the receiver (spurs beating together), not from symbols
        off_db = _line_db_at(y[~on], fsc, rs)
        if off_db is not None and off_db > SYMBOL_LINE_DB - 3:
            notes.append(f"A |x|^2 line at {rs / 1e3:.1f} kHz was ignored: it is also there between the bursts "
                         f"({off_db:.0f} dB), so it comes from the receiver (e.g. spurs beating), not from symbols.")
            rs = line_db = None
    if rs is not None and rs * len(ys) / fsc < MIN_SYMBOLS_TOTAL:     # too few symbols to trust the line
        notes.append(f"A |x|^2 line at {rs:.0f} Hz was ignored: the capture holds only about "
                     f"{rs * len(ys) / fsc:.0f} symbols at that rate (needs {MIN_SYMBOLS_TOTAL}).")
        rs = line_db = None
    if rs is not None:
        # a real symbol rate gives many symbols inside each pulse; a few means the line is the pulses' own rhythm
        span_s = (bursts.length_ms.get("median", 0) / 1e3) if not bursts.continuous else len(ys) / fsc
        if rs * span_s < MIN_SYMBOLS_PER_PULSE:
            notes.append(f"A |x|^2 line at {rs:.0f} Hz was ignored: only {rs * span_s:.0f} symbols would fit in a "
                         "pulse, so it comes from the pulse pattern, not from symbols.")
            rs = line_db = None
    const, order, sharp = (None, None, None)
    if not found:
        pass
    elif ook:
        notes.append(f"On/off keyed (OOK/ASK-like): pulses of a carrier ({100 * carrier:.0f} % of the power in one "
                     "line). The information is in the pulse timing (lengths, gaps, frames), so there is no "
                     "constellation; a bit slicer comes in Phase 5.")
    elif am_depth is not None:
        notes.append(f"AM-like: a steady carrier ({100 * carrier:.0f} % of the power) whose envelope swings by "
                     f"{100 * am_depth:.0f} %" + (f" at {am_audio:.0f} Hz" if am_audio else "") +
                     ". The information is in the envelope (audio), not in symbols, so there is no constellation. "
                     "(A hint: continuous ASK looks similar; the classifier decides.)")
    elif noise_like:
        notes.append(f"Noise-like wideband signal (OFDM-like): flat spectrum (flatness {flatness:.2f}), envelope "
                     f"spread {spread:.2f} (noise ≈ 0.52), no carrier. Its information is spread over many "
                     "subcarriers, so there is no single symbol rate or constellation to show; activity is "
                     "measured per packet.")
    elif rs:
        if not centred:
            yc = fast.shift(y, centre / fsc)
            ys = yc[on] if only_on else yc
        const, order, sharp = _constellation(ys, fsc, rs)
        if sharp < PHASE_MIN_SHARPNESS:            # no clear preference: no phase-state hint, no constellation
            notes.append(f"Phase states unclear (the 2nd- and 4th-power lines differ only {sharp:.1f}x): "
                         "no constellation shown.")
            const, order = None, None
    elif const_env:
        notes.append("Constant envelope (FM, FSK, GMSK…): the information is in the frequency, so there is no "
                     "constellation to show; see the instantaneous frequency.")
    else:
        notes.append("No symbol-rate line in |x|^2 (analog, OFDM, noise-like or too weak): no constellation.")
    if not found:
        notes[:] = [f"No reliable signal here: nothing in the requested {width_hz / 1e3:.1f} kHz stands "
                    f"{FOUND_SNR_DB:.0f} dB over the noise ({10 * np.log10(noise):.1f} dBFS/Hz), and no clear bursts. "
                    f"A signal weaker than about {10 * np.log10(noise * max(width_hz, 1.0)) + FOUND_SNR_DB:.1f} dBFS "
                    "(in that width) would be missed. No measurements or modulation hints are given. "
                    "For a short transmission, use Arm capture."]
        levels, am_depth, am_audio = [], None, None
    if not found and fixes.narrow_width and dec > 1:
        # "noise" far over the capture's own noise: the chosen width is filled by a signal wider than all that was analysed
        floor, wide = _wider_signal(x, fs, offset_hz, noise)
        over = 10 * np.log10(noise / floor)
        if over >= INSIDE_DB:
            inside_warning = (f"The {width_hz / 1e3:g} kHz you chose lie inside a wider signal: everything here is {over:.0f} dB over the "
                              "noise of the rest of the capture, so there is no edge to measure from. "
                              + (f"It looks about {wide / 1e3:.0f} kHz wide: choose at least that." if wide else "Choose a wider width."))
            notes[:] = [inside_warning]
    # Hints: interpretations that may be wrong, each with what it rests on
    hints = []
    width_warning = inside_warning
    span_warning = None
    if found and too_narrow and not on_skirt:            # (a stronger neighbour is the better explanation)
        width_warning = (f"The signal is wider than the {width_hz / 1e3:g} kHz you chose (it fills at least "
                         f"{obw / 1e3:.0f} kHz of what was analysed): only a slice of it was measured. "
                         "Choose a wider width; until then bandwidths are lower bounds and no modulation hint is given.")
        notes.insert(0, width_warning)
    if found and on_skirt:
        w = (f"A stronger neighbour at {(f_tuned_hz + offset_hz + neighbour) / 1e6:.4f} MHz covers the {width_hz / 1e3:g} kHz you chose, with no "
             "dip between them: these measurements belong mostly to the neighbour. Select it, or choose a narrower width around your signal.")
        width_warning = w if width_warning is None else width_warning + " " + w
        notes.insert(0, w)
    if found and beyond_span:
        span_warning = (f"The signal runs past the edge of what the radio captured (±{SPAN_FRAC * fs / 1e6:.1f} MHz "
                        f"around {f_tuned_hz / 1e6:.3f} MHz): only {obw / 1e6:.2f} MHz of it was seen. Retune to "
                        "centre it or raise the sample rate; until then bandwidths are lower bounds and no "
                        "modulation hint is given.")
        notes.insert(0, span_warning)
    if found and not partial:
        if noise_like:
            hints.append({"name": "Keying", "value": "noise-like wideband (OFDM-like)",
                          "basis": f"flat spectrum ({flatness:.2f}), envelope spread {spread:.2f} (noise ≈ 0.52), "
                                   f"no carrier ({100 * carrier:.0f} %)"})
        if ook:
            hints.append({"name": "Keying", "value": "on/off (OOK/ASK-like)",
                          "basis": f"bursts of a carrier ({100 * carrier:.0f} % of the power in one line)"})
        elif am_depth is not None:
            hints.append({"name": "Keying", "value": "AM-like",
                          "basis": f"steady carrier, envelope swing {100 * am_depth:.0f} %"})
        elif const_env:
            hints.append({"name": "Keying", "value": "constant envelope (FM/FSK/GMSK)",
                          "basis": f"|x| varies < {100 * CONST_ENV_CV:.0f} % (std/mean)"})
        if len(levels) > 1:
            hints.append({"name": "Frequency levels", "value": f"{len(levels)} (FSK-like)",
                          "basis": "clusters of the instantaneous frequency while on"})
        if rs:
            hints.append({"name": "Symbol rate", "value": f"{rs:.1f} Bd",
                          "basis": f"|x|^2 line {line_db:.0f} dB over its surroundings (needs > {SYMBOL_LINE_DB:.0f})"})
        if order:
            hints.append({"name": "Phase states", "value": f"{order} ({'QPSK' if order == 4 else 'BPSK'}-like)",
                          "basis": f"the {order}th-power line is {sharp:.1f}x sharper than the other order's"})
    # views for the dashboard (downsampled)
    nseg = 128
    nper = min(256, max(32, len(y) // nseg))
    fspec, cols = fast.columns(y, fsc, nper, max(1, (len(y) // nper) // nseg), nseg)
    cols = np.fft.fftshift(cols, axes=0)
    series = {"fs": fsc, "env": env, "yb": yb, "inst": inst, "on": on, "on_db": round(10 * np.log10(noise_power) + ON_DB, 2)}
    views = {
        "spectrum": {"f_hz": _thin(f + offset_hz + f_tuned_hz, 512).tolist(),
                     "db": _thin(10 * np.log10(p + 1e-30), 512).round(2).tolist(),
                     "noise_db": round(10 * np.log10(noise), 2)},
        "spectrogram": {"db": np.round(10 * np.log10(cols.T + 1e-30), 1).tolist(),
                        "f_lo_hz": float(fspec.min() + offset_hz + f_tuned_hz), "f_hi_hz": float(fspec.max() + offset_hz + f_tuned_hz),
                        "t_s": float((len(y) - 1) / fsc)},
        "time": time_views(series),
        "constellation": None if const is None else {"i": _thin(const.real).round(3).tolist(), "q": _thin(const.imag).round(3).tolist()},
    }
    if not found:
        bursts, centre = Bursts(False, 0, 0.0), 0.0
    # -26 dB points exist only if the spectrum is seen 26 dB down and a little more, over the noise
    peak_db = 10 * np.log10(max(peak_own, 1e-30) / noise)
    bw26_ok = not fixes.flag_bw26 or (peak_db >= BW26_PEAK_DB and not partial)
    if found and not bw26_ok:
        notes.append(f"-26 dB bandwidth not reliable: " + ("only part of the signal was measured." if partial else
                     f"the spectrum's peak is only {peak_db:.0f} dB over the noise (needs {BW26_PEAK_DB:.0f}), so the -26 dB points are lost in it. "
                     "Use the 99 % bandwidth."))
    on_share = 1.0 if bursts.continuous else float(on.mean())
    snr_avg = snr if not np.isfinite(snr) else snr + 10 * np.log10(max(act_share, 1e-9))
    r = Inspection(f_center_hz=float(f_tuned_hz + offset_hz + centre), offset_hz=float(centre),
                      obw_hz=round(obw, 1) if found else None, bw26_hz=round(bw26, 1) if found else None,
                      power_dbfs=round(float(10 * np.log10(sig_power * act_share + 1e-30)), 1) if found else None,
                      noise_dbfs_hz=round(float(10 * np.log10(noise)), 1), snr_db=round(float(snr), 1) if np.isfinite(snr) else None,
                      fs_channel_hz=fsc, duration_s=round(len(y) / fsc, 3), bursts=bursts, fsk_levels_hz=levels,
                      symbol_rate_hz=None if rs is None else round(rs, 1), constellation_order=order,
                      notes=notes, views=views, carrier_fraction=round(carrier, 3),
                      am_depth=am_depth, am_audio_hz=am_audio, signal_found=found, hints=hints, width_warning=width_warning,
                      span_warning=span_warning,
                      bw_confidence="lower bound" if partial else ("approximate" if snr < 10 else "good"),
                      noise_like=noise_like and found, spectral_flatness=None if flatness is None else round(flatness, 2),
                      envelope_spread=round(spread, 2),
                      symbol_line_db=None if line_db is None else round(line_db, 1),
                      snr_avg_db=round(float(snr_avg), 1) if np.isfinite(snr_avg) else None, on_share=round(on_share, 4) if found else None,
                      bw26_reliable=bool(bw26_ok), neighbour_hz=None if neighbour is None or not found else round(float(f_tuned_hz + offset_hz + neighbour), 1),
                      f_lo_hz=round(float(f_tuned_hz + offset_hz + edge_lo), 1) if found else None,
                      f_hi_hz=round(float(f_tuned_hz + offset_hz + edge_hi), 1) if found else None)
    # The channel I/Q (centred on the requested frequency) is kept for saving, not in to_dict
    r.channel, r.channel_center_hz, r.series = y, f_tuned_hz + offset_hz, series
    return r
