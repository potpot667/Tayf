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

from .detect import fcme, threshold_factor
from scipy import signal as sps

OTHER_MIN_DB = 6.0              # a neighbour in the channel must stand this far over the noise
OTHER_MAX_BELOW_DB = 30.0       # ... and be within this of our signal's peak (else: our own sidelobes)
AM_MIN_CARRIER = 0.25           # AM check: share of power in the carrier line ...
AM_MIN_DEPTH = 0.1              # ... and envelope swing (sine-equivalent depth)
MIN_CHANNEL_HZ = 20e3           # narrowest channel kept (tones, narrow bursts)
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
MIN_SYMBOLS_PER_PULSE = 20      # a symbol-rate line needs many symbols inside each pulse (else it is the pulse train)
SYMBOL_LINE_DB = 15.0           # |x|^2 line over its surroundings to count as a symbol rate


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

    def to_dict(self) -> dict:
        return asdict(self)


def _thin(a: np.ndarray, n: int = MAX_POINTS) -> np.ndarray:
    return a[:: max(1, len(a) // n)][:n]


def _minmax(t: np.ndarray, ys: list, n: int) -> tuple:
    """Decimate for drawing without losing short events: each bucket gives its min and
    its max (drawn as a vertical stroke). Plain decimation (every k-th sample) would
    skip most of a pulse train and could even show a false (aliased) pattern."""
    if len(t) <= n:
        return t, ys
    k = int(np.ceil(len(t) / (n // 2)))
    m = len(t) // k * k
    tt = np.repeat(t[:m:k], 2)
    out = []
    for y in ys:
        r = y[:m].reshape(-1, k)
        out.append(np.column_stack([r.min(axis=1), r.max(axis=1)]).ravel())
    return tt, out


def time_views(series: dict, t0_s: float | None = None, t1_s: float | None = None, n: int = MAX_POINTS) -> dict:
    """Envelope, I/Q and instantaneous frequency between t0 and t1 (seconds into the
    capture), at full resolution when few samples are in view, min/max-decimated otherwise.
    Used for the full view and for zooming in (down to single channel samples)."""
    fs = series["fs"]
    N = len(series["env"])
    a = 0 if t0_s is None else int(np.clip(round(t0_s * fs), 0, N - 2))
    b = N if t1_s is None else int(np.clip(round(t1_s * fs), a + 2, N))
    t = np.arange(a, b) / fs * 1e3
    te, (env,) = _minmax(t, [series["env"][a:b]], n)
    tq, (i, q) = _minmax(t, [series["yb"][a:b].real, series["yb"][a:b].imag], n)
    inst = series["inst"][a:min(b, len(series["inst"]))]
    tf, (fhz,) = _minmax(t[:len(inst)], [inst], n)
    return {
        "t0_ms": round(a / fs * 1e3, 6), "t1_ms": round(b / fs * 1e3, 6), "full_ms": round(N / fs * 1e3, 6),
        "decimated": bool(len(t) > n), "sample_us": round(1e6 / fs, 3),
        "envelope": {"t_ms": te.round(6).tolist(), "db": np.round(10 * np.log10(env + 1e-30), 2).tolist(),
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
    n = len(x)
    want = max(3 * width_hz, MIN_CHANNEL_HZ)
    dec = max(1, int(fs // want))
    m = n // dec
    X = sp_fft.fft(x, workers=-1)
    k0 = int(round(offset_hz / fs * n))
    idx = (k0 + np.arange(-(m // 2), m - m // 2)) % n
    taper = sps.windows.tukey(m, 0.2) if dec > 1 else 1.0     # whole capture: nothing is cut
    Y = np.fft.ifftshift(X[idx] * taper)
    y = sp_fft.ifft(Y, workers=-1) * (m / n)
    return y.astype(np.complex64), fs / dec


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


def _bandwidths(f: np.ndarray, p: np.ndarray, noise: float, sig: np.ndarray) -> tuple[float, float, float, float]:
    """(centre, 99 % OBW, -26 dB BW, signal power) from a channel PSD (linear, per Hz).
    Only the bins FCME judged to be signal count: summing (power - noise) over every
    bin would add up the noise's own fluctuations and inflate the bandwidth."""
    df = f[1] - f[0]
    s = np.where(sig, np.clip(p - noise, 0, None), 0.0)
    total = s.sum()
    if total <= 0:
        return 0.0, 0.0, 0.0, 0.0
    c = np.cumsum(s) / total
    lo, hi = np.interp([0.005, 0.995], c, f)
    centre = float(np.sum(f * s) / total)
    pk = np.where(sig, p, 0.0)
    above = np.where(sig & (p >= pk.max() * 10 ** (-26 / 10)))[0]
    bw26 = float((above[-1] - above[0] + 1) * df)
    return centre, float(hi - lo), bw26, float(total * df)


def _mavg(x: np.ndarray, w: int) -> np.ndarray:
    """Moving average over w samples, centred; linear time whatever w is (a direct
    convolution with a 1 ms window at 20 MS/s took ~50 s per inspection)."""
    return ndimage.uniform_filter1d(np.asarray(x, dtype=np.float64), size=max(1, int(w)), mode="nearest")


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
            frames: bool = True) -> tuple[Bursts, np.ndarray]:
    on_thr, off_thr = noise_power * 10 ** (ON_DB / 10), noise_power * 10 ** (OFF_DB / 10)
    # Hysteresis without a loop: every stretch above +3 dB that reaches +6 dB somewhere is "on"
    lab, _ = ndimage.label(env > off_thr)
    hit = np.unique(lab[env > on_thr])
    on = np.isin(lab, hit[hit > 0])
    # Edges at half power (-3 dB) of each burst's own level, not near the noise:
    # a strong burst's edges ramp down over several samples (filter transition), and a
    # threshold just above the noise would make every burst look longer.
    lab, nb = ndimage.label(on)
    if nb:
        # the burst's level: a high percentile, so a region that spans several bursts and
        # the gaps between them is still judged by the bursts
        level = ndimage.labeled_comprehension(env, lab, np.arange(1, nb + 1), lambda v: np.percentile(v, 90),
                                              float, 0.0)
        cut = np.r_[0.0, level / 2][lab]
        on &= env >= cut
    # Blips and dips shorter than the envelope can resolve are noise, not bursts or gaps
    on = _fill_runs(on, False, min_run)      # close gaps shorter than min_run (inside bursts)
    on = _fill_runs(on, True, min_run)       # remove blips shorter than min_run
    duty = float(on.mean())
    on_power = round(float(10 * np.log10(env[on].mean() + 1e-30)), 1) if on.any() else None
    # Continuous or not is judged on a 1 ms average: a weak continuous signal flickers
    # around the threshold sample by sample, but its average stays clearly above the noise.
    w = max(1, int(1e-3 * fs_env))
    slow = _mavg(env, w)
    if duty > 0.97 or (slow > off_thr).mean() > 0.97:
        return Bursts(True, 0, duty, on_power_dbfs=on_power), np.ones(len(env), bool)
    edges = np.diff(on.astype(int))
    starts, ends = np.where(edges == 1)[0] + 1, np.where(edges == -1)[0] + 1
    if on[0]:
        starts = np.r_[0, starts]
    if on[-1]:
        ends = np.r_[ends, len(on)]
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
    e = np.abs(y) ** 2
    e = e - e.mean()
    n = 1 << int(np.ceil(np.log2(len(e))))
    spec = np.abs(np.fft.rfft(e * np.hanning(len(e)), n))
    f = np.fft.rfftfreq(n, 1 / fs)
    band = (f > 0.25 * obw) & (f < 1.3 * obw) & (f < 0.45 * fs)
    if band.sum() < 8:
        return None
    k = np.argmax(np.where(band, spec, 0))
    line_db = 20 * np.log10(spec[k] / (np.median(spec[band]) + 1e-20))
    return (float(f[k]), float(line_db)) if line_db > SYMBOL_LINE_DB else None


def _line_db_at(y: np.ndarray, fs: float, f0: float) -> float | None:
    """Strength of the |y|^2 spectral line at f0 over its surroundings (+-20 % of f0), in dB."""
    if len(y) < 4096:
        return None
    e = np.abs(y) ** 2
    e = e - e.mean()
    n = 1 << int(np.ceil(np.log2(len(e))))
    spec = np.abs(np.fft.rfft(e * np.hanning(len(e)), n))
    f = np.fft.rfftfreq(n, 1 / fs)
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


def inspect(x: np.ndarray, fs: float, offset_hz: float, width_hz: float, f_tuned_hz: float = 0.0) -> Inspection:
    """Measure the signal at `offset_hz` (relative to the I/Q's centre), about `width_hz` wide."""
    y, fsc = channelize(x, fs, offset_hz, width_hz)
    dec = int(round(fs / fsc))
    notes = []
    # 2. spectrum of the channel
    nfft = int(min(4096, max(256, 2 ** np.floor(np.log2(len(y) / 8)))))
    f, p = sps.welch(y, fsc, nperseg=nfft, return_onesided=False, scaling="density", detrend=False)
    f, p = np.fft.fftshift(f), np.fft.fftshift(p)
    # analysed: inside the channel's untapered part AND inside the trusted part of the capture
    # (bins beyond the span's edge are filter roll-off, or wrapped around from the other side)
    in_span = np.abs(f + offset_hz) < SPAN_FRAC * fs
    flat = in_span & (np.abs(f) < (0.4 if dec > 1 else 0.5) * fsc)
    f, p = f[flat], p[flat]
    k_eff = max(1.0, 0.95 * (2 * len(y) / nfft - 1))  # Welch segments (50 % overlap)
    # the detector's noise estimate, inside the channel (start low: a wide signal can fill most of it)
    noise, clean = fcme(p, threshold_factor(1e-3, k_eff), 0.1)
    mine = own_signal(f, ~clean, width_hz)
    # other signals: pieces outside ours that stand clear of the noise (single-bin
    # FCME false alarms, ~pfa x bins of them, are not signals)
    # ... and that are not far weaker than ours (a signal's own skirts and sidelobes, e.g. the
    # comb of a pulse train, lie tens of dB down and are excluded from its measurement anyway)
    peak = p[mine].max() if mine.any() else 0.0
    if (~clean & ~mine & (p > noise * 10 ** (OTHER_MIN_DB / 10)) & (p > peak * 10 ** (-OTHER_MAX_BELOW_DB / 10))).any():
        notes.append("Other signals share this channel; only the one at the requested frequency is measured.")
    centre, obw, bw26, sig_power = _bandwidths(f, p, noise, mine)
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
    partial = too_narrow or beyond_span
    if obw >= 0.8 * fsc and dec > 1:
        notes.append("The signal fills most of the channel: the bandwidths may be underestimated.")
    noise_in_obw = noise * max(obw, fsc / nfft)
    snr = 10 * np.log10(sig_power / noise_in_obw) if sig_power > 0 else -np.inf
    # 3. bursts, on the envelope of the signal's own band only (a narrow signal then
    #    competes with little noise; its edges can't be sharper than ~1/bandwidth anyway)
    cutoff = max(0.8 * obw, 2 * fsc / len(y), 500.0)
    yc = (y * np.exp(-2j * np.pi * centre / fsc * np.arange(len(y), dtype=np.float64))).astype(np.complex64)
    Y = sp_fft.fft(yc, workers=-1)                     # the signal centred at 0 Hz
    fa = np.abs(np.fft.fftfreq(len(y), 1 / fsc))
    # flat to the cutoff, then a cosine roll-off to 2x: a sharp edge would ring between bursts
    Y *= _band_filter(fa, cutoff)
    yb = sp_fft.ifft(Y, workers=-1).astype(np.complex64)   # the signal's band only, centred at 0 Hz
    env = _mavg(np.abs(yb) ** 2, ENV_WIN)
    noise_power = noise * 3 * cutoff                   # noise power in that band (flat 2x cutoff + roll-off)
    # Noise-like (OFDM-like: Wi-Fi, LTE, DVB-T): a flat spectrum, an envelope spread like
    # noise's, no carrier. Its envelope fades within each packet (many subcarriers adding up),
    # so pulse logic would chop one packet into hundreds of "pulses": smooth over about one
    # OFDM symbol and close gaps shorter than PACKET_SMOOTH_S instead, and do not group frames.
    carrier = _carrier_fraction(f, p, noise, mine, sig_power)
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
        env_b = _mavg(np.abs(yb) ** 2, w_sm)
        min_run = max(min_run, int(PACKET_SMOOTH_S * fsc))
    # the envelope cannot change faster than ~1/(2 x cutoff): shorter gaps are noise
    bursts, on = _bursts(env_b, fsc, noise_power, min_run=min_run, frames=not noise_like)
    if noise_like:
        bursts.unit = "packet"
    # Fragmentation test (data-driven, for wide signals not caught by the noise-like check, e.g.
    # real Wi-Fi mixing OFDM and DSSS packets): if smoothing the envelope over ~one OFDM symbol
    # merges the "pulses" into at least 5x fewer bursts, the fine structure was fading inside
    # packets, so report packets. Real pulse trains (key fobs: ~1 ms gaps) are not merged.
    elif not bursts.continuous and bursts.count > 20 and obw >= 100e3:
        w2 = max(ENV_WIN, int(PACKET_SMOOTH_S / 2 * fsc))
        mr2 = max(min_run, int(PACKET_SMOOTH_S * fsc))
        b2, on2 = _bursts(_mavg(np.abs(yb) ** 2, w2), fsc, noise_power, min_run=mr2, frames=False)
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
    if not bursts.continuous and bursts.count:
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
    inst = np.angle(yb[1:] * np.conj(yb[:-1])) * fsc / (2 * np.pi)
    inst = _mavg(inst, ENV_WIN)
    levels = _fsk_levels(inst, on, max(obw, 1e3))
    # 5. symbol rate + constellation (linear modulations only)
    ys = yc[on] if not bursts.continuous and on.sum() > 1000 else yc
    mag = np.abs(ys)
    const_env = mag.std() / (mag.mean() + 1e-20) < CONST_ENV_CV and snr > 15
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
    found = bool(mine.any() and (snr >= FOUND_SNR_DB or (
        bursts_timed and not bursts.continuous and bursts.on_power_dbfs is not None
        and bursts.on_power_dbfs - 10 * np.log10(noise_power) >= FOUND_BURST_DB)))
    # an envelope that fades inside its bursts (multicarrier-like) gives no trustworthy symbol line
    line = None if (const_env or am_depth is not None or ook or not found or partial or noise_like or packetized
                    or snr < SYMBOL_MIN_SNR_DB) else _symbol_rate(ys, fsc, max(obw, 1e3))
    rs, line_db = line if line else (None, None)
    if rs is not None and not bursts.continuous and (~on).sum() >= 4096:
        # a real symbol-rate line exists only while the signal is on; one that is also there in
        # the gaps comes from the receiver (spurs beating together), not from symbols
        off_db = _line_db_at(yc[~on], fsc, rs)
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
    # Hints: interpretations that may be wrong, each with what it rests on
    hints = []
    width_warning = None
    span_warning = None
    if found and too_narrow:
        width_warning = (f"The signal is wider than the {width_hz / 1e3:g} kHz you chose (it fills at least "
                         f"{obw / 1e3:.0f} kHz of what was analysed): only a slice of it was measured. "
                         "Choose a wider width; until then bandwidths are lower bounds and no modulation hint is given.")
        notes.insert(0, width_warning)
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
    t = np.arange(len(y)) / fsc
    nseg = 128
    fspec, tspec, sxx = sps.spectrogram(y, fsc, nperseg=min(256, max(32, len(y) // nseg)), return_onesided=False, detrend=False,
                                        noverlap=0, mode="psd")
    sxx = np.fft.fftshift(sxx, axes=0)
    cols = sxx[:, :: max(1, sxx.shape[1] // nseg)][:, :nseg]
    series = {"fs": fsc, "env": env, "yb": yb, "inst": inst, "on_db": round(10 * np.log10(noise_power) + ON_DB, 2)}
    views = {
        "spectrum": {"f_hz": _thin(f + offset_hz + f_tuned_hz, 512).tolist(),
                     "db": _thin(10 * np.log10(p + 1e-30), 512).round(2).tolist(),
                     "noise_db": round(10 * np.log10(noise), 2)},
        "spectrogram": {"db": np.round(10 * np.log10(cols.T + 1e-30), 1).tolist(),
                        "f_lo_hz": float(fspec.min() + offset_hz + f_tuned_hz), "f_hi_hz": float(fspec.max() + offset_hz + f_tuned_hz),
                        "t_s": float(t[-1])},
        "time": time_views(series),
        "constellation": None if const is None else {"i": _thin(const.real).round(3).tolist(), "q": _thin(const.imag).round(3).tolist()},
    }
    if not found:
        bursts, centre = Bursts(False, 0, 0.0), 0.0
    r = Inspection(f_center_hz=float(f_tuned_hz + offset_hz + centre), offset_hz=float(centre),
                      obw_hz=round(obw, 1) if found else None, bw26_hz=round(bw26, 1) if found else None,
                      power_dbfs=round(float(10 * np.log10(sig_power + 1e-30)), 1) if found else None,
                      noise_dbfs_hz=round(float(10 * np.log10(noise)), 1), snr_db=round(float(snr), 1) if np.isfinite(snr) else None,
                      fs_channel_hz=fsc, duration_s=round(len(y) / fsc, 3), bursts=bursts, fsk_levels_hz=levels,
                      symbol_rate_hz=None if rs is None else round(rs, 1), constellation_order=order,
                      notes=notes, views=views, carrier_fraction=round(carrier, 3),
                      am_depth=am_depth, am_audio_hz=am_audio, signal_found=found, hints=hints, width_warning=width_warning,
                      span_warning=span_warning,
                      bw_confidence="lower bound" if partial else ("approximate" if snr < 10 else "good"),
                      noise_like=noise_like and found, spectral_flatness=None if flatness is None else round(flatness, 2),
                      envelope_spread=round(spread, 2),
                      symbol_line_db=None if line_db is None else round(line_db, 1))
    # The channel I/Q (centred on the requested frequency) is kept for saving, not in to_dict
    r.channel, r.channel_center_hz, r.series = y, f_tuned_hz + offset_hz, series
    return r
