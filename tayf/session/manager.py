"""Session manager: exactly one active session (recording, live or scan).

It owns the source and the radio, so two parts of the app can never fight over
the HackRF. Everything downstream asks the manager for frames.
"""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..core.models import IQBlock, SpectrumFrame, SweepFrame, utc_now
from ..paths import DATA_DIR
from ..store.layout import Layout, parse_session
from ..core.models import ReceiverSettings
from ..core.sigmf_io import SigMFRecording, add_ids, to_complex, write_recording
from ..dsp.dc import remove_dc
from ..core.quality import measure_quality
from ..dsp.evidence import activity_slots
from ..dsp.preprocess import CLASSIFIER_V1, INSPECTOR_V1
from ..ml import outcome
from ..ml.outcome import ProcessingError
from ..dsp.engine import CLIP_DETECT_PCT, DetectionEngine, block_len, detect_recording, step_len
from ..dsp.inspect import inspect as inspect_signal, time_views
from ..dsp.trigger import BurstTrigger, TriggerConfig
from ..dsp.health import measure_health
from ..dsp.audio import guess_mode, station_frequency
from ..dsp.spectrum import overview_rows, spectrum_frame
from ..receiver.agc import AGC
from ..receiver.check import fit_for, run_check
from ..receiver.profile import load_profile
from ..sources.live import LiveSource
from ..sources.radio import LNA_STEPS, SAMPLE_RATES, VGA_STEPS, Gains, HackRFRadio, SimRadio, snap_gain
from ..sources.recording import RecordingSource
from ..sources.sweep import HackRFSweep, SimSweep, SweepSource, check_range
from ..store import source as raw_source
from ..store.db import Store
from ..store.history import origin_of
from ..store.stations import Stations
from .listen import Listener, in_range

CLIP_MEMORY_S = 3.0                 # receiver status remembers clipping this long
MAX_SAMPLES_PER_FRAME = 262_144     # caps the DISPLAY's CPU per frame at high sample rates (detection has its own accounting)
NFFT_CHOICES = (256, 512, 1024, 2048, 4096, 8192, 16384)



@dataclass
class Playback:
    playing: bool = False       # recording: playing; live: display running
    speed: float = 1.0          # recordings only; 1.0 = real time
    nfft: int = 2048
    fps: float = 20.0
    dc_remove: bool = True


@dataclass
class ActiveSession:
    id: int
    mode: str
    source: RecordingSource | LiveSource | SweepSource
    recording_id: int | None = None
    playback: Playback = field(default_factory=Playback)
    overview: tuple[np.ndarray, np.ndarray] | None = None
    preset_id: str | None = None        # scan: the band preset it started from


class SessionManager:
    def __init__(self, store: Store, data_dir: str | Path = DATA_DIR):
        self.store = store
        self.layout = Layout(data_dir)            # where recordings and captures go (store/layout.py)
        self.stations = Stations(self.layout.root / "stations.json")       # FM names heard while listening
        self.last_saved: dict | None = None     # the most recent recording made from live
        self.checking = False                   # a Receiver Check is changing the gains
        self.agc: AGC | None = None             # automatic gain control (live), None = off
        self.profile_dir = self.layout.receiver
        # Inspections of the current session: kept (with their I/Q in a temporary folder)
        # until the session ends; the user saves the ones worth keeping (into the data session's captures/).
        self.tmp_dir = self.layout.tmp
        self._insp: dict[str, dict] = {}                  # key -> {"r", "iq", "health", "session", ...}
        self._clear_tmp()
        # Detection (tayf.dsp.engine): its own FFT, DC removal and sample accounting; live it follows the
        # radio's stream in its own thread, recordings are also searched completely (offline job)
        self.detect_on = True
        self.classify_on = True                 # modulation estimate on every inspection (tayf.ml.classify)
        # load the frozen model in the background now: loading it takes ~3 s, which would otherwise
        # land on the first inspection
        threading.Thread(target=self._warm_classifier, name="classifier-warmup", daemon=True).start()
        self.engine = DetectionEngine()
        self.offline: dict | None = None        # the complete search of the open recording
        self._pending_closed: list[dict] = []   # recordings: finished playback tracks, saved when the session ends
        self.closed_tracks: list[dict] = []     # summaries of finished tracks (also saved to the database)
        self._seen_cache: dict[int, dict] = {}  # track id -> seen before? (history, for the Signals table)
        self.boxes: list[dict] = []             # the latest frame's detections, with track IDs
        self.det_rev = 0                        # bumps when boxes/tracks change
        self._det_cost_s = 0.0
        self._det_last_t = 0.0
        self._profile: dict | None = None
        self.last_inspection: dict | None = None
        self._series: dict[str, dict] = {}       # full-resolution time series of recent inspections (zoom)
        self._n_insp = 0
        self.arm_job: dict | None = None         # triggered capture (Arm capture)
        self.active: ActiveSession | None = None
        self.health: dict = {}
        self.rev = 0                    # bumps on every change, so paused views refresh
        self._lock = threading.RLock()
        store.end_open_sessions()

    # --- lifecycle ------------------------------------------------------
    def open_recording(self, recording_id: int) -> ActiveSession:
        row = self.store.recording(recording_id)
        if row is None:
            raise KeyError(f"No recording with id {recording_id}")
        with self._lock:
            self.close()
            source = RecordingSource(row["meta_path"])
            if source.recording.recording_id is None:        # its header could not be written: the database keeps the ID
                add_ids(source.recording.meta, row["uid"])
            sid = self.store.start_session("recording", source.settings, recording_id)
            self.active = ActiveSession(sid, "recording", source, recording_id)
            self._changed()
            return self.active

    def open_live(self, radio: str = "hackrf", center_hz: float = 100e6, sample_rate_hz: float = 2e6,
                  amp: bool = False, lna_db: int = 16, vga_db: int = 20,
                  antenna_id: str | None = None, offset_tuning: bool = True) -> ActiveSession:
        if sample_rate_hz not in SAMPLE_RATES:
            raise ValueError(f"sample_rate_hz must be one of {SAMPLE_RATES}")
        with self._lock:
            self.close()
            device = SimRadio() if radio == "sim" else HackRFRadio()
            gains = Gains(bool(amp), snap_gain(lna_db, LNA_STEPS), snap_gain(vga_db, VGA_STEPS))
            try:
                source = LiveSource(device, center_hz, sample_rate_hz, gains, antenna_id, offset_tuning)
            except Exception:
                device.close()
                raise
            source.start()
            sid = self.store.start_session("live", source.settings)
            self.active = ActiveSession(sid, "live", source, playback=Playback(playing=True))
            self.agc = None
            self._changed()
            threading.Thread(target=self._detect_live, args=(self.active,), name="live-detector", daemon=True).start()
            return self.active

    def open_scan(self, radio: str = "hackrf", f_lo_hz: float = 87e6, f_hi_hz: float = 109e6,
                  bin_hz: float = 25e3, amp: bool = False, lna_db: int = 32, vga_db: int = 30,
                  antenna_id: str | None = None, preset_id: str | None = None) -> ActiveSession:
        with self._lock:
            check_range(f_lo_hz, f_hi_hz, bin_hz)
            self.close()
            source = self._make_sweep(radio, f_lo_hz, f_hi_hz, bin_hz,
                                      Gains(bool(amp), snap_gain(lna_db, LNA_STEPS), snap_gain(vga_db, VGA_STEPS)),
                                      antenna_id)
            sid = self.store.start_session("scan", source.settings)
            self.active = ActiveSession(sid, "scan", source, playback=Playback(playing=True),
                                        preset_id=preset_id)
            self._changed()
            return self.active

    @staticmethod
    def _make_sweep(radio, f_lo, f_hi, bin_hz, gains, antenna_id) -> SweepSource:
        cls = SimSweep if radio == "sim" else HackRFSweep
        source = cls(f_lo, f_hi, bin_hz, gains, antenna_id)
        source.start()                      # raises if the HackRF is missing or busy
        return source

    def close(self) -> None:
        self.disarm()
        self.listen_stop("The session was closed")
        self.listener = None
        if self.offline:
            self.offline["cancel"].set()
        with self._lock:
            if self.active:
                if self.active.mode == "live":
                    self.stop_recording()
                self.active.source.close()
                self.store.end_session(self.active.id)
                self._end_tracks(self.active)
                self._drop_unsaved()
                self.active = None
                self.health = {}
                self.agc = None
                self._changed()

    # --- listening ----------------------------------------------------------
    listener: Listener | None = None            # the last one, also after it ended (its reason is shown)

    def listen_start(self, f_hz: float, mode: str | None = None, bw_hz: float | None = None, squelch: bool = True, follow: bool = False) -> dict:
        """Sound of one signal, continuously, until stopped. Live: from now on. Recording: from the play
        position, at normal speed, and playback starts with it. When something of the same kind is being
        heard already, it moves there without stopping.
        follow: the sound follows the tuning; a frequency outside the range for a moment is no error then."""
        with self._lock:
            a = self._require()
            if a.mode == "scan":
                raise RuntimeError("A scan has no I/Q to listen to: use \"Open live here\" on the signal first")
            mode = mode or guess_mode(f_hz, bw_hz)
            rec = a.mode == "recording"
            f_hz, now = station_frequency(f_hz, mode), self.listener
            if now and now.ended is None and now.mode == mode and now.squelch == squelch and not (rec and not a.playback.playing):
                s = a.source.settings
                if not follow and not in_range(f_hz, mode, s.sample_rate_hz, s.center_freq_hz):
                    raise RuntimeError(f"{f_hz / 1e6:.3f} MHz is outside the received range: tune closer to it")
                if abs(f_hz - now.f_hz) >= 1:
                    self._note_station(now.status())
                    now.move(f_hz)
                    self._changed()
                return now.status()
            if rec and a.source.position >= a.source.recording.n_samples:
                a.source.seek(0)
            new = Listener(a.source, rec, f_hz, mode, squelch, a.playback, self._changed)
            job = self.offline
            if rec and job and job["state"] == "running":
                new.ready = lambda: job.get("waiting") or job["state"] != "running"
            new.start()                             # raises when it cannot work; the old one then goes on
            old, self.listener = self.listener, new
            if old:
                old.on_end = None
                old.stop()
            if rec:
                a.playback.speed, a.playback.playing = 1.0, True
            self._changed()
            return new.status()

    def _listen_status(self) -> dict | None:
        if not self.listener:
            return None
        st = self.listener.status()
        self._note_station(st)
        return st

    def _note_station(self, st: dict) -> None:
        """Remember what a station says about itself (real signals only)."""
        a, now = self.active, self.listener
        if a and now and st.get("station") and origin_of(a.source.settings.hardware) == "real":
            when = now.time_at(now.audible) if a.mode == "recording" else utc_now()
            self.stations.note(st["f_hz"], st["station"], when.astimezone().isoformat(timespec="seconds"))

    def listen_stop(self, reason: str = "Stopped") -> None:
        self.stations.flush()
        if self.listener:
            self.listener.stop(reason)

    def _changed(self) -> None:
        self.rev += 1

    # --- detection + tracking ---------------------------------------------
    def _end_tracks(self, a: ActiveSession) -> None:
        self.tracker.close_all()
        self._save_closed(a)
        if self._pending_closed:                # a recording that was played: one sighting per signal
            job = self.offline
            full = job["result"]["tracks"] if job and job["state"] == "done" else None
            self.store.add_candidate_summaries(a.id, self._origin(a), full if full is not None else self._pending_closed, a.recording_id)
            self._pending_closed = []
        self.offline = None
        self._seen_cache = {}
        self.engine.reset()
        self.boxes = []
        self._profile = None                    # reloaded on next use (it may have been re-measured)
        self.det_rev += 1

    @property
    def tracker(self):
        return self.engine.tracker

    @property
    def det_cfg(self):
        return self.engine.cfg

    def _load_profile(self) -> dict:
        if self._profile is None:
            self._profile = load_profile(self.profile_dir) or {}
        return self._profile

    def _publish(self, a: ActiveSession, boxes: bool = True) -> None:
        """The engine's latest result becomes what the dashboard shows."""
        self._save_closed(a)
        if boxes:
            self.boxes = self.engine.boxes
            self.det_floor_dbfs = self.engine.floor_dbfs
        self.det_rev += 1
        self._det_cost_s = self.engine.cost_s
        self._det_last_t = time.monotonic()

    def _is_hackrf(self, a: ActiveSession) -> bool:
        # The measured floor shape only fits I/Q spectra from this HackRF (not scans: hackrf_sweep
        # stitches its own segments; not other receivers' files).
        return a.mode != "scan" and "HackRF" in (a.source.settings.hardware or "")

    def _detect_block(self, a: ActiveSession, block: IQBlock) -> None:
        """Recordings: every sample playback advances over (not only what the display draws)."""
        if self.detect_on:
            self.engine.at_setting(a.source.settings)
            self.engine.process_block(block, self._load_profile(), self._is_hackrf(a))
            self._publish(a)

    def _detect_view(self, a: ActiveSession, block: IQBlock) -> None:
        """Paused or seeked view: boxes for these samples only, no tracking, nothing counted."""
        if self.detect_on and len(block) >= self.engine.nfft:
            n = block_len(block.sample_rate_hz, self.engine.nfft)
            b = IQBlock(block.samples[:n], block.sample_rate_hz, block.center_freq_hz, block.start_time, block.start_index)
            self.engine.process_frame(self.engine.frame(b), self._load_profile(), self._is_hackrf(a), track=False)
            self._publish(a)

    def _detect_sweep(self, a: ActiveSession, frame: SpectrumFrame) -> None:
        """Scans: spectra are all there is (already averages of whole sweeps). Skips frames when
        detection is expensive (very fine bins) to keep the CPU free."""
        if self.detect_on and time.monotonic() - self._det_last_t >= min(1.0, 3 * self._det_cost_s):
            self.engine.process_frame(frame, self._load_profile(), has_lo=False, hold=False)
            self._publish(a)

    def _detect_live(self, a: ActiveSession) -> None:
        """Live detection thread: follows the radio's stream on its own, whatever the display does
        (paused, slow, no browser open). When the PC cannot keep up it skips ahead to the newest
        samples; how many is counted (engine.coverage), never hidden."""
        src, pos = a.source, None
        while self.active is a:
            fs = src.sample_rate_hz
            if not self.detect_on or not fs:
                pos = None
                time.sleep(0.05)
                continue
            setting = src.settings
            block, nxt, skipped = src.take(pos, step_len(fs, self.engine.nfft))
            if block is None:
                pos = nxt
                time.sleep(0.005)
                continue
            half = self.engine.nfft // 2                       # overlap the next block, as inside a block
            spectra = self.engine.prepare(block)               # the heavy part, without holding the session
            with self._lock:
                if self.active is not a:
                    return
                cov = self.engine.coverage
                e0 = cov.examined
                self.engine.at_setting(setting)
                self.engine.process(spectra, self._load_profile(), self._is_hackrf(a))
                if pos is not None and not skipped:            # the overlap was counted with the last block
                    cov.received -= half
                    cov.examined = max(e0, cov.examined - half)
                cov.received += skipped
                self._publish(a, boxes=a.playback.playing)
            pos = nxt - half
            time.sleep(0.001)

    # --- complete search of a recording ------------------------------------------
    def start_offline_detection(self) -> dict:
        """Search the open recording from its first to its last sample in the background, independent of
        playback (tayf.dsp.engine.detect_recording)."""
        with self._lock:
            a = self._require()
            if a.mode != "recording":
                raise RuntimeError("Only a recording can be searched completely")
            if self.offline and self.offline["state"] == "running":
                return self.offline_status()
            job = self.offline = {"state": "running", "progress": 0.0, "result": None, "error": None, "cancel": threading.Event()}
            profile = self._load_profile()
            cfg, nfft, rec = replace(self.engine.cfg), self.engine.nfft, a.source.recording

        def progress(p):
            job.update(progress=p)
            while self.listener and self.listener.ended is None and not job["cancel"].is_set():
                job["waiting"] = True                    # sound needs the PC in real time: the search waits
                time.sleep(0.05)
            job["waiting"] = False

        def run():
            try:
                r = detect_recording(rec, cfg, nfft, profile, progress, job["cancel"].is_set)
                job.update(result=r, state=r["state"])
            except Exception as e:                       # reported, never mistaken for "no signals"
                job.update(state="error", error=str(e))
        threading.Thread(target=run, name="offline-detector", daemon=True).start()
        return self.offline_status()

    def offline_status(self, tracks: bool = False) -> dict:
        job = self.offline
        if job is None:
            return {"state": "idle"}
        r = job["result"]
        out = {"state": job["state"], "progress": round(job["progress"], 3), "error": job["error"],
               "signals": len(r["tracks"]) if r else None, "coverage": r["coverage"] if r else None}
        return {**out, "result": r} if tracks else out

    def _origin(self, a: ActiveSession) -> str:
        return origin_of(a.source.settings.hardware)

    def _save_closed(self, a: ActiveSession) -> None:
        """Closed tracks -> light summaries in the database (D7), for history."""
        closed = self.tracker.take_closed()
        if closed:
            self.closed_tracks = (self.closed_tracks + closed)[-500:]
            if a.mode == "recording":           # written once, at the end (from the complete search if it is done)
                self._pending_closed += closed
                return
            self.store.add_candidate_summaries(a.id, self._origin(a), closed, a.recording_id)

    def _seen(self, a: ActiveSession, tr: dict) -> dict:
        """Seen in an earlier session? Looked up once per track (cached)."""
        if tr["id"] not in self._seen_cache:
            self._seen_cache[tr["id"]] = self.store.seen_before(
                tr["f_center_hz"], max(tr["bandwidth_hz"], tr["max_bandwidth_hz"]), self._origin(a), a.id)
        return self._seen_cache[tr["id"]]

    # --- Signal Inspector ---------------------------------------------------
    def inspect(self, track_id: int | None = None, f_hz: float | None = None, bw_hz: float | None = None,
                seconds: float = 1.0, save: bool = False) -> dict:
        """Take I/Q around a signal (live: `seconds` of fresh reception; recordings: at
        the play position) and measure it (tayf.dsp.inspect). Runs without holding the
        session lock during the capture, so the display keeps going."""
        if not 0.05 <= seconds <= 10:
            raise ValueError("seconds must be between 0.05 and 10")
        with self._lock:
            a = self._require()
            if a.mode == "scan":
                raise RuntimeError("A scan has no I/Q: use \"Open live here\" on the signal, then inspect it")
            track = None
            if track_id is not None:
                track = next((t for t in self.tracker.table() if t["id"] == track_id), None)
                if track is None:
                    raise KeyError(f"No signal #{track_id} right now")
                f_hz = track["f_center_hz"]
                bw_hz = max(track["bandwidth_hz"], track["max_bandwidth_hz"])
            if f_hz is None:
                raise ValueError("Give a track or a frequency")
            bw_hz = max(bw_hz or 10e3, 1e3)
            src, mode, settings = a.source, a.mode, a.source.settings
            if mode == "recording":                  # inside one segment: a retune or gain change must not be measured across
                rec, fs = src.recording, settings.sample_rate_hz
                seg = rec.settled_segment_at(min(src.position, rec.n_samples - 1))
                n = min(int(seconds * fs), seg["end"] - seg["start"])
                start = max(seg["start"], min(src.position, seg["end"] - n))
                settings = rec.settings_at(start)
                block = rec.read(start, n)
            bw_hz = self._check_in_span(f_hz, bw_hz, settings.center_freq_hz, settings.sample_rate_hz)
        if mode == "live":
            try:
                block = src.capture(seconds)
            except RuntimeError as e:                # the samples never came: no statement about the signal
                raise ProcessingError("capture", e) from e
            settings = block.settings                # a retune or gain change meanwhile restarted the capture
        return self._measure(a, block, f_hz, bw_hz, settings, track_id, track, save)

    @staticmethod
    def _check_in_span(f_hz: float, bw_hz: float, center_hz: float, fs: float) -> float:
        """The centre must lie in the captured span; a band reaching past its edge is still
        inspected (wide signals: Wi-Fi, LTE), the Inspector then warns that only part was seen.
        Returns the width clamped to the span."""
        if abs(f_hz - center_hz) > 0.45 * fs:
            raise RuntimeError(f"{f_hz / 1e6:.4f} MHz is outside the current span: tune to it first")
        return min(bw_hz, 0.9 * fs)

    def _measure(self, a: ActiveSession, block: IQBlock, f_hz: float, bw_hz: float, settings, track_id=None,
                 track=None, save: bool = False, extra: dict | None = None) -> dict:
        """Run the Signal Inspector on a block of I/Q and keep the result in this session's
        history (with its time series for zooming and its I/Q in a temporary folder). It is
        saved permanently only on request (save_inspection), and only if a signal was found."""
        bw_hz = self._check_in_span(f_hz, bw_hz, block.center_freq_hz, block.sample_rate_hz)
        quality = measure_quality(block)                 # on the raw samples, before DC removal
        x = remove_dc(block.samples)
        try:
            ins = inspect_signal(x, block.sample_rate_hz, f_hz - block.center_freq_hz, bw_hz,
                                 f_tuned_hz=block.center_freq_hz)
        except ValueError:                               # the request does not fit the capture
            raise
        except Exception as e:
            raise ProcessingError("measurement", e) from e
        r = ins.to_dict()
        with self._lock:
            self._n_insp += 1
            key = f"i{self._n_insp}"
            self._series[key] = ins.series
            for old in list(self._series)[:-4]:          # keep the last few (memory)
                del self._series[old]
        r.update({"track_id": track_id, "requested_hz": f_hz, "requested_bw_hz": bw_hz, "mode": a.mode,
                  "time": block.start_time.isoformat(), "settings": settings.to_dict(), "track": track,
                  "series_key": key, **(extra or {})})
        r.update({"observation_id": None, "saved": False, "history": None, "iq_path": None})
        mod = self._classify(a, x, block, ins, bw_hz)
        if {"NBFM", "WBFM", "carrier"} & set(mod.get("verified") or []):      # proven FM or a bare carrier: "AM-like" is settled
            r["hints"] = [h for h in r["hints"] if h["value"] != "AM-like"]
            r["notes"] = [n for n in r["notes"] if not n.startswith("AM-like")]
        r["acquisition"] = quality
        r["preprocessing"] = {"dc": "mean of the capture removed",
                              "inspector": {**INSPECTOR_V1.as_dict(), "rate_hz": ins.fs_channel_hz},
                              "classifier": None if not mod.get("preprocessing") else
                              {**CLASSIFIER_V1.as_dict(), **mod["preprocessing"]}}
        r["outcome"] = outcome.build(r, mod, quality)    # separate answers (schema 2) ...
        r["modulation"] = {k: v for k, v in mod.items() if k not in ("windows", "distances", "preprocessing")}  # ... beside the old one
        entry = {"r": r, "iq": None, "health": self.health if a.mode == "live" else None,
                 "session": a.id, "origin": self._origin(a)}
        if ins.signal_found:
            # history as it WOULD be (nothing written yet) + the I/Q kept until the session ends
            m = {k: v for k, v in r.items() if k not in ("views", "track", "settings", "series_key", "history")}
            r["history"] = self.store.preview_history(entry["origin"], m, r["settings"])
            entry["iq"] = self._write_iq(self.tmp_dir / f"insp_{a.id}_{key}", ins, block.start_time, a.mode)
            # the untouched samples too: the channel's edges are faded by its filter, so measuring it again with
            # another width reads the noise too low. From a recording they exist already: note where.
            if a.mode == "live" and block.raw_adc:
                entry["raw"] = self._write_raw(self.tmp_dir / f"insp_{a.id}_{key}_raw", block, settings)
                entry["source"] = raw_source.describe(SigMFRecording.open(entry["raw"]), 0, len(block), "live capture")
                if block.in_recording:               # a recording was running: the same samples, with all around them
                    entry["source"]["in_recording"] = block.in_recording
            elif a.mode == "recording":
                rec = a.source.recording
                entry["parent"] = {"file": rec.name, "sample_start": int(block.start_index), "sample_count": len(block)}
                if rec.filtered:                     # a saved capture is not raw: go back to what it was cut from
                    entry["parent"].update(filtered=True, recording_id=rec.recording_id)
                    entry["source"], entry["source_note"] = raw_source.behind_capture(self.store, self.layout, rec, block.start_index, len(block))
                else:
                    entry["source"] = raw_source.describe(rec, block.start_index, block.start_index + len(block), "recording")
            r["source"] = entry.get("source")
        with self._lock:
            self._insp[key] = entry
            for old in [k for k, e in self._insp.items() if not e["r"].get("saved")][:-30]:
                self._forget(old)                             # at most 30 unsaved per session
            self.last_inspection = r
        if save and ins.signal_found:                    # API option: keep it right away
            r.update(self.save_inspection(key))
        return r

    @staticmethod
    def _warm_classifier() -> None:
        try:
            from ..ml import ood
            from ..ml.classify import MODEL_NAME, load_model
            load_model()
            ood.load(MODEL_NAME)
        except Exception:                            # a missing / broken model shows up at inspection time
            pass

    def _classify(self, a: ActiveSession, x, block: IQBlock, ins, width_hz: float) -> dict:
        """Modulation estimate (tayf.ml.classify) for an inspected signal; never breaks the inspection."""
        def bare(decision, basis, status, reason=None):           # same keys as tayf.ml.classify results
            return {"decision": decision, "status": status, "basis": basis, "evidence": "none", "votes": {},
                    "mean_proba": {}, "families": [], "n_windows": 0, "n_valid": 0, "level": None, "mod_family": None,
                    "family_conf": None, "family_agreement": None, "ood": None, "checks": [], "verified": [], "ms": {}, "reason": reason}
        if not self.classify_on:
            return bare(None, "modulation estimate switched off", "off", "switched_off")
        if not ins.signal_found:
            return bare(None, "no reliable signal found by the Inspector", "no_signal", "not_present")
        # a DC spike sits at the centre only in raw ADC samples (live, or raw recordings); saved
        # captures are already channelized (cf32) around the signal
        try:
            from ..ml.classify import classify_capture
            self._load_profile()
            rec = a.source.recording if getattr(a.source, "kind", None) == "recording" else None
            raw = rec is None or rec.datatype in ("ci8", "cu8", "ci16_le")
            return classify_capture(x, block.sample_rate_hz, block.center_freq_hz, ins.f_center_hz, ins.obw_hz,
                                    signal_found=True, noise_like=bool(ins.noise_like), profile=self._profile,
                                    raw_lo=raw, width_hz=width_hz,
                                    active=activity_slots(ins.series["env"], ins.series["on_db"], ins.series["fs"], ins.bursts.continuous))
        except Exception as e:                       # a classifier failure must not lose the measurement
            return {**bare("Unknown", f"classifier error: {e}", "error", "classifier_error"), "error_type": type(e).__name__}

    @staticmethod
    def _write_raw(base, block: IQBlock, settings) -> Path:
        s = replace(settings, center_freq_hz=block.center_freq_hz, sample_rate_hz=block.sample_rate_hz)
        p = write_recording(base, block.samples, s, "ci8", block.start_time, "Raw samples of a live capture")
        if block.gaps_known:
            m = json.loads(p.read_text())
            m["global"]["tayf:discontinuities"] = list(block.gaps)
            p.write_text(json.dumps(m, indent=2))
        return p

    @staticmethod
    def _write_iq(base, ins, start_time, mode: str):
        s = ReceiverSettings(center_freq_hz=ins.channel_center_hz, sample_rate_hz=ins.fs_channel_hz)
        return write_recording(base, ins.channel, s, "cf32_le", start_time,
                               f"Tayf inspection: {ins.f_center_hz / 1e6:.4f} MHz, OBW {ins.obw_hz / 1e3:.1f} kHz, "
                               f"SNR {ins.snr_db:.1f} dB ({mode})")

    def inspections(self) -> list[dict]:
        """This session's inspections, newest first (light: no plots)."""
        with self._lock:
            a = self.active
            rows = [(k, e) for k, e in self._insp.items() if a is not None and e["session"] == a.id]
        out = []
        for k, e in reversed(rows):
            r = e["r"]
            out.append({"key": k, "time": r["time"], "f_hz": r["f_center_hz"] if r["signal_found"] else r["requested_hz"],
                        "obw_hz": r["obw_hz"], "snr_db": r["snr_db"], "found": r["signal_found"],
                        "activity": None if not r["signal_found"] else ("continuous" if r["bursts"]["continuous"] else
                                    f"{r['bursts']['count']} {r['bursts'].get('unit', 'pulse')}s"),
                        "hint": r["hints"][0]["value"] if r["hints"] else None, "saved": r.get("saved", False),
                        "modulation": (r.get("modulation") or {}).get("decision"),
                        "modulation_status": (r.get("modulation") or {}).get("status"),
                        "observation_id": r.get("observation_id"), "outcome": outcome.brief(r.get("outcome")),
                        "status": (r.get("history") or {}).get("status"), "trigger": bool(r.get("trigger"))})
        return out

    def inspection(self, key: str) -> dict:
        with self._lock:
            e = self._insp.get(key)
        if e is None:
            raise KeyError("No such inspection in this session")
        return e["r"]

    def save_inspection(self, key: str, note: str | None = None) -> dict:
        """Keep an inspection permanently: observation in the database (matched to its signal
        profile: new / known / changed) and its I/Q moved to data/observations."""
        with self._lock:
            e = self._insp.get(key)
        if e is None:
            raise KeyError("No such inspection in this session (it ends with the session)")
        r = e["r"]
        if r.get("saved"):
            return {"observation_id": r["observation_id"], "iq_path": r["iq_path"], "history": r["history"], "saved": True}
        if not r["signal_found"] or e["iq"] is None:
            raise ValueError("Nothing to save: no signal was found in this inspection")
        m = {k: v for k, v in r.items() if k not in ("views", "track", "settings", "series_key", "history",
                                                     "observation_id", "saved", "iq_path")}
        if note:
            m["note"] = note
        oid, hist = self.store.save_observation(e["session"], e["origin"], m, r["settings"], e["health"])
        src = SigMFRecording.open(e["iq"]).meta_path
        sid = self.layout.current()
        dst = self.layout.capture_base(datetime.fromisoformat(r["time"]), r.get("f_center_hz") or r["requested_hz"], oid, sid)
        for ext in (".sigmf-data", ".sigmf-meta"):
            src.with_suffix(ext).replace(dst.with_name(dst.name + ext))
        meta = dst.with_name(dst.name + ".sigmf-meta")
        self.layout.describe_capture(meta, r, e.get("origin"), oid, sid)
        self._link_source(e, meta, oid, sid)
        self.store.set_observation_source(oid, e.get("source"), e.get("source_note") or (None if e.get("source") else "The capture was not made of raw samples"))
        self.store.set_observation_iq(oid, str(meta.resolve()))
        r.update({"observation_id": oid, "saved": True, "iq_path": str(meta), "history": {**hist, "saved": True}})
        e["iq"] = meta
        return {"observation_id": oid, "iq_path": str(meta), "history": r["history"], "saved": True}

    def _link_source(self, e: dict, meta: Path, oid: int, sid: str | None) -> None:
        """Keep the raw samples of a live capture beside it (captures/raw/), or name the recording it came from."""
        m = json.loads(meta.read_text())
        if e.get("raw"):
            dst = meta.parent / "raw" / (meta.name.removesuffix(".sigmf-meta") + "_raw.sigmf-meta")
            dst.parent.mkdir(parents=True, exist_ok=True)
            for ext in (".sigmf-data", ".sigmf-meta"):
                Path(e["raw"]).with_suffix(ext).replace(dst.with_suffix(ext))
            raw = json.loads(dst.read_text())
            raw["global"].update({**self.layout.session_tags(sid, "raw capture"), "tayf:observation_id": oid,
                                  "tayf:antenna_id": m["global"].get("tayf:antenna_id"),
                                  "core:description": f"Raw samples of capture #{oid} (full span, unfiltered)"})
            dst.write_text(json.dumps(raw, indent=2))
            self.store.add_recording(SigMFRecording.open(dst))
            e["raw"] = None
            m["global"]["tayf:raw"] = f"raw/{dst.name}"
        elif e.get("parent"):
            m["global"]["tayf:parent"] = e["parent"]
        if e.get("source"):
            m["global"]["tayf:source"] = e["source"]
        meta.write_text(json.dumps(m, indent=2))

    def _forget(self, key: str) -> None:
        e = self._insp.pop(key, None)
        if e and not e["r"].get("saved"):
            for f in (e["iq"], e.get("raw")):
                for ext in (".sigmf-data", ".sigmf-meta") if f is not None else ():
                    Path(f).with_suffix(ext).unlink(missing_ok=True)

    def _drop_unsaved(self) -> None:
        for k in list(self._insp):
            self._forget(k)

    def _clear_tmp(self) -> None:
        """Unsaved inspections from an earlier run (the app was closed mid-session)."""
        if self.tmp_dir.exists():
            for f in self.tmp_dir.glob("insp_*"):
                f.unlink(missing_ok=True)

    def inspect_view(self, key: str, t0_ms: float, t1_ms: float) -> dict:
        """Envelope, I/Q and instantaneous frequency of a recent inspection between t0 and t1 (zoom)."""
        with self._lock:
            series = self._series.get(key)
        if series is None:
            raise KeyError("That inspection is no longer in memory: inspect again")
        return time_views(series, t0_ms / 1e3, t1_ms / 1e3)

    # --- triggered capture (Arm capture) -------------------------------------
    def arm(self, f_hz: float, bw_hz: float = 20e3, threshold_db: float = 10.0, pre_ms: float = 50.0,
            post_ms: float = 200.0, max_s: float = 3.0, timeout_s: float = 30.0, repeat: bool = False) -> dict:
        """Wait for a burst at f_hz (live: from now on; recordings: searching forward from
        the play position), capture it with pre/post time and inspect it. Runs in the
        background; arm_status() reports progress and the result.

        repeat=True ("keep waiting"): after each capture the trigger re-arms at once and the
        capture is measured in the background, so the next burst is not missed; every capture
        goes to this session's inspection list (nothing is saved). No timeout: it runs until
        disarm(), a retune / gain or rate change, or (recordings) the end of the file."""
        if not (0 <= pre_ms <= 1000 and 0 <= post_ms <= 5000 and 0.01 <= max_s <= 10 and 1 <= timeout_s <= 600):
            raise ValueError("pre 0-1000 ms, post 0-5000 ms, max 0.01-10 s, timeout 1-600 s")
        with self._lock:
            a = self._require()
            if a.mode == "scan":
                raise RuntimeError("A scan has no I/Q: open live first")
            if self.arm_job and self.arm_job["status"]["state"] in ("learning", "armed", "capturing", "measuring"):
                raise RuntimeError("Already armed: cancel first")
            settings = a.source.settings
            if a.mode == "recording":
                rec = a.source.recording
                settings = rec.settings_at(rec.settled_segment_at(min(a.source.position, rec.n_samples - 1))["start"])
            bw_hz = max(bw_hz, 1e3)
            bw_hz = self._check_in_span(f_hz, bw_hz, settings.center_freq_hz, settings.sample_rate_hz)
            fs = settings.sample_rate_hz
            if max_s * fs > 100e6:
                raise ValueError(f"At {fs / 1e6:g} MS/s at most {100e6 / fs:.0f} s can be captured")
            cfg = TriggerConfig(f_hz - settings.center_freq_hz, bw_hz, threshold_db, pre_ms / 1e3, post_ms / 1e3, max_s)
            trig = BurstTrigger(fs, cfg)
            job = {"f_hz": f_hz, "bw_hz": bw_hz, "cancel": threading.Event(), "trigger": trig, "result": None,
                   "error": None, "started": time.monotonic(), "timeout_s": timeout_s, "mode": a.mode,
                   "status": {"state": "learning"}, "repeat": repeat, "captures": [], "pending": 0,
                   "skipped_s": 0.0, "mlock": threading.Lock()}
            self.arm_job = job
        target = self._arm_live if a.mode == "live" else self._arm_recording
        threading.Thread(target=self._arm_run, args=(a, job, target), name="arm-capture", daemon=True).start()
        return self.arm_status()

    def _arm_run(self, a: ActiveSession, job: dict, target) -> None:
        try:
            while True:
                block = target(a, job)
                if block is None:
                    return
                t = job["trigger"]
                extra = {"trigger": {"threshold_db": t.cfg.threshold_db, "peak_db": round(t.peak_db, 1),
                                     "pre_ms": round(1e3 * (t.trigger_index - t.start_index) / t.fs, 1),
                                     "length_ms": round(1e3 * (t.end_index - t.start_index) / t.fs, 1),
                                     "ignored": t.ignored, "waited_s": round(job.get("waited_s", 0), 2),
                                     "at_s": job.get("at_s")}}
                settings = block.settings if a.mode == "live" else a.source.recording.settings_at(block.start_index)
                if not job["repeat"]:
                    job["status"] = {**t.status(), "state": "measuring"}
                    job["result"] = self._measure(a, block, job["f_hz"], job["bw_hz"], settings, extra=extra)
                    job["status"] = {**t.status(), "state": "done"}
                    return
                # keep waiting: measure this one in the background, re-arm at once
                job["pending"] += 1
                threading.Thread(target=self._arm_measure_one, args=(a, job, block, settings, extra),
                                 name="arm-measure", daemon=True).start()
                job["trigger"] = BurstTrigger(t.fs, t.cfg, prior=t)
                job["started"] = time.monotonic()
                job["status"] = job["trigger"].status()
        except Exception as e:                                       # reported to the dashboard
            job["error"] = str(e)
            job["error_stage"] = getattr(e, "stage", "waiting for a burst")
            job["status"] = {**job["trigger"].status(), "state": "error"}

    def _arm_measure_one(self, a: ActiveSession, job: dict, block: IQBlock, settings, extra: dict) -> None:
        """Keep-waiting mode: inspect one capture (one at a time) and list it."""
        with job["mlock"]:
            try:
                r = self._measure(a, block, job["f_hz"], job["bw_hz"], settings, extra=extra)
                job["captures"].append({"key": r["series_key"], "time": r["time"], "signal_found": r["signal_found"],
                                        "f_center_hz": r["f_center_hz"], "snr_db": r["snr_db"],
                                        "length_ms": extra["trigger"]["length_ms"], "peak_db": extra["trigger"]["peak_db"]})
                job["result"] = r                                    # the latest one
            except Exception as e:
                job["captures"].append({"error": str(e), "error_stage": getattr(e, "stage", "measurement"), "length_ms": extra["trigger"]["length_ms"]})
            finally:
                job["pending"] -= 1

    def _arm_live(self, a: ActiveSession, job: dict) -> IQBlock | None:
        """Follow the radio's stream (like LiveSource.capture), feed the trigger, keep raw
        chunks back to the pre-trigger time, return the captured burst."""
        src: LiveSource = a.source
        trig: BurstTrigger = job["trigger"]
        fs = src.sample_rate_hz
        keep = int(trig.cfg.pre_s * fs) + 2 * trig.W
        chunks: list[tuple[int, np.ndarray]] = []                      # (stream index, raw int8)
        st = job.setdefault("live", {})                                 # resumes where the last capture stopped
        pos, valid = st.get("pos"), st.get("valid")
        settings = st.get("settings")
        while True:
            if job["cancel"].is_set():
                job["status"] = {**trig.status(), "state": "cancelled"}
                return None
            if not job["repeat"] and trig.state in ("learning", "armed") and time.monotonic() - job["started"] > job["timeout_s"]:
                job["status"] = {**trig.status(), "state": "timeout"}
                return None
            time.sleep(0.02)
            with src._lock:
                if src.sample_rate_hz != fs or (valid is not None and src._valid_from != valid):
                    raise RuntimeError("The radio was retuned or its gain/rate changed while armed: arm again")
                if pos is None:
                    valid = src._valid_from
                    pos, settings = max(src._total, valid), src.settings
                    continue
                end = src._total
                if end - pos > src._size:
                    if not (job["repeat"] and trig.state in ("learning", "armed")):
                        raise RuntimeError("The capture fell behind the radio (PC too busy)")
                    job["skipped_s"] += (end - pos) / fs                # keep waiting: skip ahead, nothing was on
                    pos, chunks = end, []
                    continue
                raw = src._copy(pos, end) if end > pos else None
            if raw is None:
                continue
            chunks.append((pos, raw))
            state = trig.feed(to_complex(raw, "ci8"), pos)
            pos = end
            job["status"] = trig.status()
            if state == "done":
                break
            if state in ("learning", "armed"):                         # rolling pre-trigger buffer
                while len(chunks) > 1 and chunks[1][0] <= pos - keep:
                    chunks.pop(0)
        job["waited_s"] = time.monotonic() - job["started"]
        job["live"] = {"pos": pos, "valid": valid, "settings": settings}
        first = chunks[0][0]
        raw = np.concatenate([c for _, c in chunks])
        a0 = max(trig.start_index, first)
        x = to_complex(raw[2 * (a0 - first): 2 * (trig.end_index - first)], "ci8")
        with src._lock:
            facts = src.facts(a0, a0 + len(x))
        return IQBlock(x, fs, settings.center_freq_hz, start_index=a0, gaps_known=True, raw_adc=True, settings=settings, **facts)

    def _arm_recording(self, a: ActiveSession, job: dict) -> IQBlock | None:
        """Search the recording forward from the play position for the next burst."""
        src = a.source
        trig: BurstTrigger = job["trigger"]
        fs = src.settings.sample_rate_hz
        total = src.recording.n_samples
        start = job.get("rec_pos", src.position)
        if start < total:
            seg = src.recording.settled_segment_at(start)
            start = max(start, seg["start"])
        step = int(0.1 * fs)
        pos = start
        while pos < total:
            if job["cancel"].is_set():
                job["status"] = {**trig.status(), "state": "cancelled"}
                return None
            n = min(step, total - pos)
            b = src.recording.read(pos, n)
            if src.recording.segment_at(pos + n - 1)["index"] != src.recording.segment_at(start)["index"]:
                raise RuntimeError("The recording was retuned or its gain changed before a burst came")
            state = trig.feed(b.samples, pos)
            job["status"] = {**trig.status(), "searched_s": round((pos + n - start) / fs, 2)}
            pos += n
            if state == "done":
                break
        if trig.state != "done":
            if trig.state == "capturing":                              # burst runs to the end of the file
                trig.end_index, trig.state = total, "done"
            elif job["repeat"] and (job["captures"] or job["pending"]):
                job["status"] = {**trig.status(), "state": "finished", "searched_s": round((total - start) / fs, 2)}
                return None
            else:
                job["status"] = {**trig.status(), "state": "timeout", "searched_s": round((total - start) / fs, 2)}
                job["error"] = "No burst until the end of the recording"
                return None
        job["at_s"] = round(trig.trigger_index / fs, 4)
        job["rec_pos"] = trig.end_index
        trig.start_index = max(trig.start_index, seg["start"])          # the time before the trigger: not from other settings
        return src.recording.read(trig.start_index, trig.end_index - trig.start_index)

    def arm_status(self) -> dict:
        job = self.arm_job
        if job is None:
            return {"state": "idle"}
        status = dict(job["status"])
        if status.get("state") == "done" and job["result"] is None and not job["error"]:
            status["state"] = "measuring"       # the trigger is done, the measurement is not yet
        st = {**status, "f_hz": job["f_hz"], "bw_hz": job["bw_hz"], "mode": job["mode"],
              "elapsed_s": round(time.monotonic() - job["started"], 1), "timeout_s": job["timeout_s"],
              "error": job["error"], "error_stage": job.get("error_stage"), "repeat": job["repeat"]}
        if job["repeat"]:
            st.update({"captured": len(job["captures"]) + job["pending"], "measuring_n": job["pending"],
                       "captures": list(job["captures"]), "skipped_s": round(job["skipped_s"], 2)})
            return st                                                # results are in the session list
        if job["result"] is not None:
            st["result"] = job["result"]
        return st

    def disarm(self) -> dict:
        job = self.arm_job
        if job:
            job["cancel"].set()
        return self.arm_status()

    def history(self, f_hz: float, bw_hz: float) -> dict:
        """What is known about a signal (without inspecting it)."""
        with self._lock:
            a = self._require()
            origin = self._origin(a)
        return self.store.history_for(f_hz, bw_hz, origin)

    def detections(self) -> dict:
        """What the dashboard draws: this frame's boxes and the candidate table."""
        with self._lock:
            tracks = self.tracker.table()[:100]
            if self.active:
                tracks = [{**t, "seen": self._seen(self.active, t)} for t in tracks]
            return {"type": "det", "on": self.detect_on, "boxes": self.boxes, "tracks": tracks,
                    "closed": len(self.closed_tracks), "cost_ms": round(1000 * self._det_cost_s, 1),
                    "coverage": self.engine.coverage.as_dict(), "offline": self.offline_status()}

    # --- recording from live --------------------------------------------
    def start_recording(self, seconds: float | None = None) -> dict:
        """Save everything the radio delivers, raw, as a SigMF recording. seconds: stop by itself."""
        if seconds is not None and not 0.1 <= seconds <= 3600:
            raise ValueError("The recording time must be between 0.1 s and an hour")
        with self._lock:
            a = self._require()
            if a.mode != "live":
                raise RuntimeError("Recording is only available in live mode")
            src = a.source
            sid = self.layout.current()
            base = self.layout.recording_base(utc_now(), src.tuned_hz, sid)
            w = src.start_recording(base, description=f"Recorded live, tuned to {src.tuned_hz / 1e6:.3f} MHz"
                                                       + (f" (session {sid})" if sid else ""), seconds=seconds)
            w.extra_global.update({**self.layout.session_tags(sid, "recording"), "tayf:tuned_hz": src.tuned_hz})
            if not src.antenna_id:                   # say so; never guess it from the folder (it once called an antenna "50 ohm load")
                w.extra_global["tayf:antenna_note"] = "No antenna was chosen in Live"
            if seconds is not None:
                threading.Thread(target=self._stop_at_limit, args=(src, w), name="recording-timer", daemon=True).start()
            self._changed()
            return src.recording_status()

    def _stop_at_limit(self, src: LiveSource, writer) -> None:
        while src._rec is writer:
            if src.limit_reached():
                with self._lock:
                    if src._rec is writer:
                        self.stop_recording()
                return
            time.sleep(0.05)

    def stop_recording(self) -> dict | None:
        """Finish the recording and add it to the recordings list."""
        with self._lock:
            a = self.active
            if a is None or a.mode != "live" or not a.source.recording:
                return None
            meta = a.source.stop_recording()
            rec = SigMFRecording.open(meta)
            rid = self.store.add_recording(rec)
            self.last_saved = {"id": rid, "name": rec.name, "path": str(rec.meta_path),
                               "session": self.layout.session_of(rec.meta_path), "seconds": round(rec.duration_s, 1),
                               "mbytes": round(rec.n_samples * 2 / 1e6, 1),
                               "segments": sum(not c.get("tayf:settling") for c in rec.meta["captures"])}
            self._changed()
            return self.last_saved

    def status(self) -> dict:
        with self._lock:
            a = self.active
            if a is None:
                return {"active": False, "rev": self.rev, "last_saved": self.last_saved}
            src, pb, s = a.source, a.playback, a.source.settings
            st = {
                "active": True, "session_id": a.id, "mode": a.mode, "rev": self.rev,
                "center_freq_hz": s.center_freq_hz, "sample_rate_hz": s.sample_rate_hz,
                "playing": pb.playing, "nfft": pb.nfft, "fps": pb.fps, "dc_remove": pb.dc_remove,
                "settings": s.to_dict(), "health": self.health,
                "detector": {"on": self.detect_on, "min_snr_db": self.det_cfg.min_snr_db,
                             "tracks": len(self.tracker.table()), "closed": len(self.closed_tracks)},
                "listen": self._listen_status(), "stations_rev": self.stations.rev,
            }
            if a.mode == "recording":
                st.update({
                    "recording_id": a.recording_id, "name": src.recording.name,
                    "duration_s": src.duration_s, "position_s": src.position_s, "speed": pb.speed,
                    "comparable": src.recording.comparable,
                    "annotations": src.recording.meta.get("annotations", []),
                })
            elif a.mode == "scan":
                st.update({
                    "name": f"Scan: {src.radio_name}", "radio": "sim" if isinstance(src, SimSweep) else "hackrf",
                    "f_lo_hz": src.f_lo, "f_hi_hz": src.f_hi, "bin_hz": src.bin_hz,
                    "preset_id": a.preset_id, "antenna_id": src.antenna_id,
                    "sweeps": src.sweeps, "sweep_rate": round(src.sweep_rate, 2), "error": src.error,
                    "gains": {"amp": src.gains.amp, "lna_db": src.gains.lna_db,
                              "vga_db": src.gains.vga_db, "total_db": src.gains.total_db},
                })
            else:
                st.update({
                    "name": f"Live: {src.radio.name}", "tuned_hz": src.tuned_hz,
                    "offset_hz": src.offset_hz, "offset_tuning": src.offset_tuning,
                    "antenna_id": src.antenna_id, "overflows": src.overflows,
                    "recording": src.recording_status(), "last_saved": self.last_saved,
                    "checking": self.checking,
                    "agc": {"on": self.agc is not None, "last": self.agc.last_action if self.agc else "",
                            "changes": self.agc.changes if self.agc else 0},
                    "gains": {"amp": src.gains.amp, "lna_db": src.gains.lna_db,
                              "vga_db": src.gains.vga_db, "total_db": src.gains.total_db},
                })
            return st

    # --- receiver check -------------------------------------------------
    def receiver_check(self, profile: dict | None) -> dict:
        """Try a few gain settings on the live stream and suggest one (tayf.receiver.check).
        Runs without holding the session lock, so the display keeps updating meanwhile."""
        with self._lock:
            a = self._require()
            if a.mode != "live":
                raise RuntimeError("The Receiver Check needs live mode")
            if a.source.recording:
                raise RuntimeError("Stop the recording first: every gain step would become a new segment")
            if self.checking:
                raise RuntimeError("A Receiver Check is already running")
            self.checking = True
            self._changed()
            src = a.source
        try:
            return run_check(src, profile)
        finally:
            with self._lock:
                self.checking = False
                self._changed()

    # --- control --------------------------------------------------------
    def control(self, cmd: dict) -> None:
        with self._lock:
            a = self._require()
            pb, src = a.playback, a.source
            if "detect" in cmd:
                self.detect_on = bool(cmd["detect"])
                if not self.detect_on:
                    self.boxes = []
                    self.det_rev += 1
            if "min_snr_db" in cmd:
                v = float(cmd["min_snr_db"])
                if not 2 <= v <= 40:
                    raise ValueError("min_snr_db must be between 2 and 40 dB")
                self.det_cfg.min_snr_db = v
                self.det_cfg.edge_snr_db = min(3.0, v / 2)
            if "nfft" in cmd:
                if int(cmd["nfft"]) not in NFFT_CHOICES:
                    raise ValueError("nfft must be a power of two from 256 to 16384")
                pb.nfft = int(cmd["nfft"])
            if "dc_remove" in cmd:
                pb.dc_remove = bool(cmd["dc_remove"])
            if "playing" in cmd:
                if a.mode == "recording" and cmd["playing"] and src.position >= src.recording.n_samples:
                    src.seek(0)                         # play again from the start
                    if self.listener:
                        self.listener.jump(0)
                pb.playing = bool(cmd["playing"])
            if a.mode == "scan":
                self._control_scan(a, cmd)
            elif a.mode == "recording":
                if "speed" in cmd:
                    pb.speed = float(np.clip(cmd["speed"], 0.05, 64))
                    if pb.speed != 1.0:
                        self.listen_stop("Sound plays only at normal speed (1×)")
                if "seek_s" in cmd:
                    src.seek(float(cmd["seek_s"]))
                    if self.listener:
                        self.listener.jump(src.position)
            else:
                if "sample_rate_hz" in cmd:
                    if float(cmd["sample_rate_hz"]) not in SAMPLE_RATES:
                        raise ValueError(f"sample_rate_hz must be one of {SAMPLE_RATES}")
                    if float(cmd["sample_rate_hz"]) != src.sample_rate_hz:
                        self.stop_recording()   # one recording file has one sample rate
                        src.set_sample_rate(float(cmd["sample_rate_hz"]))
                if "center_hz" in cmd:
                    src.tune(float(cmd["center_hz"]))
                if "offset_tuning" in cmd:
                    src.set_offset_tuning(bool(cmd["offset_tuning"]))
                if "agc" in cmd:
                    self._set_agc(bool(cmd["agc"]))
                if {"amp", "lna_db", "vga_db"} & cmd.keys():
                    self.agc = None             # a manual gain change takes over from the AGC
                    g = src.gains
                    src.set_gains(Gains(bool(cmd.get("amp", g.amp)),
                                        snap_gain(cmd.get("lna_db", g.lna_db), LNA_STEPS),
                                        snap_gain(cmd.get("vga_db", g.vga_db), VGA_STEPS)))
                if "antenna_id" in cmd:
                    src.antenna_id = cmd["antenna_id"] or None
            self._changed()

    def _control_scan(self, a: ActiveSession, cmd: dict) -> None:
        """A new range, bin width or gain means restarting hackrf_sweep."""
        src = a.source
        if "antenna_id" in cmd:
            src.antenna_id = cmd["antenna_id"] or None
        keys = {"f_lo_hz", "f_hi_hz", "bin_hz", "amp", "lna_db", "vga_db"}
        if not keys & cmd.keys():
            return
        g = src.gains
        gains = Gains(bool(cmd.get("amp", g.amp)), snap_gain(cmd.get("lna_db", g.lna_db), LNA_STEPS),
                      snap_gain(cmd.get("vga_db", g.vga_db), VGA_STEPS))
        f_lo, f_hi = float(cmd.get("f_lo_hz", src.f_lo)), float(cmd.get("f_hi_hz", src.f_hi))
        bin_hz = float(cmd.get("bin_hz", src.bin_hz))
        check_range(f_lo, f_hi, bin_hz)
        radio = "sim" if isinstance(src, SimSweep) else "hackrf"
        src.close()
        try:
            a.source = self._make_sweep(radio, f_lo, f_hi, bin_hz, gains, src.antenna_id)
        except RuntimeError:                # go back to the scan that worked
            a.source = self._make_sweep(radio, src.f_lo, src.f_hi, src.bin_hz, src.gains, src.antenna_id)
            raise
        if "preset_id" in cmd:
            a.preset_id = cmd["preset_id"]
        elif {"f_lo_hz", "f_hi_hz"} & cmd.keys():
            a.preset_id = None              # a hand-picked range is no longer the preset

    # --- frames ---------------------------------------------------------
    @staticmethod
    def _sweep_frame(a: ActiveSession, s: SweepFrame | None) -> SpectrumFrame | None:
        if s is None:
            return None
        return SpectrumFrame(s.freqs_hz, s.power_db, s.bin_width_hz, (a.source.f_lo + a.source.f_hi) / 2,
                             s.time, offset_s=a.source.elapsed_s)

    def _samples_per_frame(self, a: ActiveSession) -> int:
        """Samples the display advances per frame (recordings: scaled by speed)."""
        fs = a.source.settings.sample_rate_hz
        speed = a.playback.speed if a.mode == "recording" else 1.0
        return max(a.playback.nfft, int(fs * speed / a.playback.fps))

    # --- automatic gain control -------------------------------------------
    def _set_agc(self, on: bool) -> None:
        if not on:
            self.agc = None
        elif self.agc is None:
            self.agc = AGC(profile=load_profile(self.profile_dir))

    def _agc_step(self, a: ActiveSession) -> None:
        """Called with each live frame's health; the AGC itself decides whether to act."""
        if self.agc is None or self.checking:
            return
        src = a.source
        # The gain rule depends on frequency (front-end noise differs): use the profile
        # fit nearest to where we are tuned, refreshed after a big retune.
        if self.agc.fit_for_hz is None or abs(np.log10(self.agc.fit_for_hz / src.tuned_hz)) > 0.3:
            self.agc.fit = fit_for(self.agc.profile, src.tuned_hz)
            self.agc.fit_for_hz = src.tuned_hz
        new, _ = self.agc.update(time.monotonic(), self.health, src.gains)
        if new is not None:
            src.set_gains(new)
            self._changed()

    def _to_frame(self, a: ActiveSession, block: IQBlock) -> SpectrumFrame:
        block.samples = block.samples[:MAX_SAMPLES_PER_FRAME]
        self.health = measure_health(block)
        # Bursty overload (a router next to the antenna) clips only the frames that catch a
        # packet: remember the last CLIP_MEMORY_S so the receiver status cannot miss it
        # (the AGC still reacts to the current frame only).
        now = time.monotonic()
        hist = getattr(self, "_clip_hist", [])
        hist = [(t, c) for t, c in hist if now - t <= CLIP_MEMORY_S] + [(now, self.health["clip_pct"])]
        self._clip_hist = hist
        clipped = [c for _, c in hist if c > CLIP_DETECT_PCT]
        self.health["clip_recent_pct"] = round(max(c for _, c in hist), 3)
        self.health["clipped_frames_pct"] = round(100 * len(clipped) / len(hist), 1)
        if a.mode == "live":
            self._agc_step(a)
        if a.playback.dc_remove:
            block.samples = remove_dc(block.samples)
        return spectrum_frame(block, a.playback.nfft)

    def next_frame(self) -> SpectrumFrame | None:
        """Advance by one display frame and return its spectrum.
        The display draws at most MAX_SAMPLES_PER_FRAME of the samples it advances over
        (above ~5 MS/s: a part of them). Detection does not depend on it: recordings are
        detected on every sample advanced over, live has its own thread."""
        with self._lock:
            a = self._require()
            if not a.playback.playing:
                return None
            if a.mode == "scan":
                frame = self._sweep_frame(a, a.source.take())
                if frame is not None:
                    self._detect_sweep(a, frame)
                return frame
            n = self._samples_per_frame(a)
            if a.mode == "live":
                n = min(n, MAX_SAMPLES_PER_FRAME)   # live never needs more than it processes
            elif self.listener and self.listener.ended is None:     # the picture follows the sound
                ahead = self.listener.audible - a.source.position
                if ahead > 0.5 * a.source.settings.sample_rate_hz:
                    a.source.position += ahead - n
                elif ahead < a.playback.nfft:
                    return None
                else:
                    n = ahead
            block = a.source.read_block(n)
            if block is None or len(block) < a.playback.nfft:
                if a.mode == "recording":
                    a.playback.playing = False
                    self._changed()
                return None
            if a.mode == "recording":        # live: the detector thread follows the stream itself
                self._detect_block(a, block)
            return self._to_frame(a, block)

    def current_frame(self) -> SpectrumFrame | None:
        """Spectrum at the playhead without moving it (paused or seeked view)."""
        with self._lock:
            a = self._require()
            if a.mode == "scan":
                return self._sweep_frame(a, a.source.latest())
            n = min(self._samples_per_frame(a), MAX_SAMPLES_PER_FRAME)
            if a.mode == "recording":
                block = a.source.read_at(a.source.position_s, n)
            else:
                block = a.source.latest(n)
            if block is None or len(block) < a.playback.nfft:
                return None
            self._detect_view(a, block)
            return self._to_frame(a, block)

    def overview(self, rows: int = 300, nfft: int = 1024) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            a = self._require()
            if a.mode != "recording":
                raise RuntimeError("The overview is only available for recordings")
            if a.overview is None or a.overview[1].shape != (rows, nfft):
                src = a.source
                a.overview = overview_rows(src.read_at, src.duration_s,
                                           src.settings.sample_rate_hz, rows, nfft)
            return a.overview

    def _require(self) -> ActiveSession:
        if self.active is None:
            raise RuntimeError("No active session")
        return self.active
