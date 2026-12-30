"""FastAPI backend: REST for actions and data, WebSocket for the live spectrum stream.

Spectrum frames go over the WebSocket as binary messages:
  float64[4] header = [position_s, first_bin_freq_hz, bin_spacing_hz, rbw_hz]
  float32[nfft]     = power per bin in dBFS
Status updates go over the same socket as JSON text messages.
"""
from __future__ import annotations

import asyncio
import base64
import struct
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..core.models import ReceiverSettings, SpectrumFrame
from ..core.sigmf_io import DATATYPES, SigMFRecording, import_raw
from ..ml.outcome import ProcessingError
from ..session.manager import SessionManager
from ..sources.radio import FREQ_RANGE, LNA_STEPS, SAMPLE_RATES, VGA_STEPS, find_hackrf
from ..sources.sweep import BIN_WIDTHS
from ..receiver.profile import load_profile
from ..store import source as raw_source
from ..store.db import Store
from ..paths import DATA_DIR
from ..store.files import CONDITIONS, HELD_OUT, KEEP, RecordingFiles
from ..store.layout import Layout, make_session_id, parse_session
from .. import presets, synth

WEB_DIR = Path(__file__).resolve().parents[2] / "web"


class AntennaIn(BaseModel):
    id: str
    name: str
    freq_min_hz: float
    freq_max_hz: float
    gain_dbi: float | None = None
    uses: str | None = None
    notes: str | None = None


class ImportIn(BaseModel):
    path: str
    # Needed only for raw files (e.g. hackrf_transfer output) that have no SigMF meta yet.
    center_freq_hz: float | None = None
    sample_rate_hz: float | None = None
    datatype: str = "ci8"
    antenna_id: str | None = None
    amp_on: bool | None = None
    lna_gain_db: float | None = None
    vga_gain_db: float | None = None
    description: str = ""


class OpenIn(BaseModel):
    recording_id: int


class ListenIn(BaseModel):
    f_hz: float
    mode: str | None = None             # "WBFM", "NBFM" or "AM"; None = a guess from the frequency
    bw_hz: float | None = None
    squelch: bool = True
    follow: bool = False                # the sound follows the tuning: out of range for a moment is fine


class LiveIn(BaseModel):
    radio: str = "hackrf"               # "hackrf" or "sim"
    center_hz: float = 98.5e6
    sample_rate_hz: float = 2e6
    amp: bool = False
    lna_db: int = 16
    vga_db: int = 20
    antenna_id: str | None = None
    offset_tuning: bool = True


class ScanIn(BaseModel):
    radio: str = "hackrf"               # "hackrf" or "sim"
    f_lo_hz: float = 87e6
    f_hi_hz: float = 109e6
    bin_hz: float = 25e3
    amp: bool = False
    lna_db: int = 32
    vga_db: int = 30
    antenna_id: str | None = None
    preset_id: str | None = None


class InspectIn(BaseModel):
    track: int | None = None            # a track from the Signals table, or:
    f_hz: float | None = None           # a frequency (and width) to look at
    bw_hz: float | None = None
    seconds: float = 1.0                # live: how long to capture
    save: bool = False                  # also keep it permanently right away (default: session history only)


class ArmIn(BaseModel):
    f_hz: float                         # where to wait for a burst
    bw_hz: float = 20e3                 # band watched (and inspected)
    threshold_db: float = 10.0          # over the band's noise
    pre_ms: float = 50.0                # kept before the trigger
    post_ms: float = 200.0              # quiet time that ends the burst (also kept)
    max_s: float = 3.0                  # longest capture
    timeout_s: float = 30.0             # give up after this long without a trigger (live)
    repeat: bool = False                # keep waiting: re-arm after each capture (until stopped)


class DataSessionIn(BaseModel):
    id: str | None = None               # an existing / full ID (dd-mm-yyyy-place[-note]), or:
    place: str | None = None            # free text, e.g. "living room"
    note: str | None = None             # free text, e.g. "whip under table"
    antenna: str | None = None
    remarks: str | None = None
    anyway: bool = False                # make a second folder although one of today looks like the same sitting


class RecordIn(BaseModel):
    on: bool
    seconds: float | None = None        # stop by itself after this long


class RecordingIn(BaseModel):
    details: dict | None = None         # name, signal, condition, source, distance_m, remarks
    session: str | None = None          # move to this data folder ("" = unsorted)
    antenna_id: str | None = None       # what was on the connector ("" = not known); left out = unchanged


class ControlIn(BaseModel):
    playing: bool | None = None
    nfft: int | None = None
    dc_remove: bool | None = None
    # recordings
    speed: float | None = None
    seek_s: float | None = None
    # live
    center_hz: float | None = None
    sample_rate_hz: float | None = None
    amp: bool | None = None
    lna_db: int | None = None
    vga_db: int | None = None
    offset_tuning: bool | None = None
    antenna_id: str | None = None
    agc: bool | None = None
    detect: bool | None = None
    min_snr_db: float | None = None
    # scan
    f_lo_hz: float | None = None
    f_hi_hz: float | None = None
    bin_hz: float | None = None
    preset_id: str | None = None


def frame_bytes(f: SpectrumFrame) -> bytes:
    df = float(f.freqs_hz[1] - f.freqs_hz[0]) if len(f.freqs_hz) > 1 else 0.0
    header = struct.pack("<4d", f.offset_s, float(f.freqs_hz[0]), df, f.rbw_hz)
    return header + np.asarray(f.power_dbfs, dtype="<f4").tobytes()


def create_app(data_dir: str | Path = DATA_DIR) -> FastAPI:
    data_dir = Path(data_dir).resolve()
    layout = Layout(data_dir)
    layout.test_signals.mkdir(parents=True, exist_ok=True)
    store = Store(data_dir / "tayf.db")

    def scan() -> None:
        for folder in layout.recording_folders():     # first: a file renamed in Explorer is recognised by its ID ...
            store.scan_folder(folder)
        store.prune_missing_recordings()              # ... then what is really gone is forgotten
        store.relink_captures(layout.all_meta_files())

    scan()
    manager = SessionManager(store, data_dir)
    files = RecordingFiles(layout, store, lambda: load_profile(data_dir / "receiver"))

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        manager.close()
        store.close()

    app = FastAPI(title="Tayf", lifespan=lifespan)
    app.state.store, app.state.manager = store, manager

    # --- pages ----------------------------------------------------------
    # The dashboard files change while the app is developed: tell the browser to check for a
    # new version every time (otherwise an old app.js can hide new buttons until a hard reload).
    @app.middleware("http")
    async def no_stale_pages(request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/api/status")
    def status():
        return {"session": manager.status(), "recent_sessions": store.recent_sessions(),
                "data_dir": str(data_dir), "data_session": layout.current()}

    # --- antennas -------------------------------------------------------
    @app.get("/api/antennas")
    def antennas(freq_hz: float | None = None):
        return store.antennas_for(freq_hz) if freq_hz is not None else store.antennas()

    @app.put("/api/antennas")
    def put_antenna(a: AntennaIn):
        if a.freq_min_hz >= a.freq_max_hz:
            raise HTTPException(400, "freq_min_hz must be below freq_max_hz")
        store.upsert_antenna(a.model_dump())
        return store.antennas()

    @app.delete("/api/antennas/{antenna_id}")
    def delete_antenna(antenna_id: str):
        store.delete_antenna(antenna_id)
        return store.antennas()

    # --- recordings -----------------------------------------------------
    @app.get("/api/recordings")
    def recordings():
        scan()
        rows = store.recordings()
        for r in rows:                                       # which data session / folder it lives in
            sid = layout.session_of(r["meta_path"])
            r["session"] = sid
            r["folder"] = sid or ("test signals" if Path(r["meta_path"]).parent == layout.test_signals else "unsorted")
            r.update(files.brief(r["meta_path"]))
        return rows

    @app.get("/api/recordings/choices")
    def recording_choices():
        """What the naming form offers."""
        from ..ml.labels import MOD_CLASSES
        return {"signals": [*MOD_CLASSES, *HELD_OUT, "several"], "conditions": CONDITIONS}

    def _file_action(fn, rid: int):
        """Run a change on a recording's files; not while it is open."""
        try:
            st = manager.status()
            if st.get("mode") == "recording" and st.get("recording_id") == rid:
                raise RuntimeError("This recording is open: go back to Home first")
            return fn()
        except KeyError as e:
            raise HTTPException(404, str(e).strip("'"))
        except ValueError as e:
            raise HTTPException(400, str(e))
        except RuntimeError as e:
            raise HTTPException(409, str(e))

    @app.get("/api/recordings/{rid}")
    def recording_info(rid: int):
        try:
            return files.info(rid)
        except KeyError as e:
            raise HTTPException(404, str(e).strip("'"))

    @app.post("/api/recordings/{rid}/check")
    def check_recording(rid: int, again: bool = False):
        """Good, or record it again? Measured once and kept in the file."""
        try:
            return files.check(rid, again)
        except KeyError as e:
            raise HTTPException(404, str(e).strip("'"))

    @app.patch("/api/recordings/{rid}")
    def update_recording(rid: int, body: RecordingIn):
        """Name and describe a recording, and / or move it to another data folder."""
        out = _file_action(lambda: files.update(rid, body.details, KEEP if body.session is None else body.session or None,
                                                KEEP if body.antenna_id is None else body.antenna_id), rid)
        if (manager.last_saved or {}).get("id") == rid:
            manager.last_saved.update(name=out["file"], session=out["folder"], path=str(files.path(rid)))
            manager._changed()
        return out

    @app.delete("/api/recordings/{rid}")
    def delete_recording(rid: int):
        """To the Recycle Bin."""
        out = _file_action(lambda: files.delete(rid), rid)
        if (manager.last_saved or {}).get("id") == rid:
            manager.last_saved = None
            manager._changed()
        return out

    @app.post("/api/recordings/import")
    def import_recording(body: ImportIn):
        path = Path(body.path.strip().strip('"'))
        if not path.exists():
            raise HTTPException(404, f"File not found: {path}")
        if path.name.endswith((".sigmf-meta", ".sigmf-data")):
            rec = SigMFRecording.open(path)
        else:
            if body.center_freq_hz is None or body.sample_rate_hz is None:
                raise HTTPException(400, "A raw file needs center_freq_hz and sample_rate_hz")
            if body.datatype not in DATATYPES:
                raise HTTPException(400, f"datatype must be one of {list(DATATYPES)}")
            settings = ReceiverSettings(body.center_freq_hz, body.sample_rate_hz,
                                        body.amp_on, body.lna_gain_db, body.vga_gain_db,
                                        body.antenna_id, hardware="HackRF One")
            rec = SigMFRecording.open(import_raw(path, settings, body.datatype,
                                                 description=body.description))
        return {"id": store.add_recording(rec)}

    @app.post("/api/recordings/synthetic")
    def make_synthetic(scene: str = "default"):
        """default: tone + WBFM + OOK at 100 MHz; am: AM at 120.700 MHz (1 kHz tone, 60 % depth)."""
        if scene == "am":
            meta = synth.write_am(layout.test_signals / "synthetic_am")
        elif scene == "wifi":
            meta = synth.write_wifi(layout.test_signals / "synthetic_wifi")
        elif scene == "default":
            meta = synth.write_scene(layout.test_signals / "synthetic_scene")
        else:
            raise HTTPException(400, "scene must be 'default', 'am' or 'wifi'")
        return {"id": store.add_recording(SigMFRecording.open(meta))}

    # --- saved observations -----------------------------------------------------------
    @app.get("/api/observations/{oid}")
    def observation(oid: int):
        """Where an observation's raw samples are, checked against their hash, and what the model said about it.
        Verified labels are not here: they are annotations in the recording and capture files."""
        try:
            out = raw_source.status(store, layout, oid)
        except KeyError as e:
            raise HTTPException(404, str(e).strip("'"))
        o = store.observation(oid)
        return {**out, "prediction": {k: o[f"predicted_{k}"] for k in ("label", "score", "status", "model")}}

    # --- data sessions (folders that recordings and captures go into) ---------------
    @app.get("/api/datasession")
    def data_session():
        cur = layout.current()
        return {"current": layout.session_info(cur) if cur else None, "sessions": layout.list_sessions(),
                "today": __import__("datetime").date.today().strftime("%d-%m-%Y")}

    @app.post("/api/datasession")
    def set_data_session(body: DataSessionIn):
        try:
            sid = body.id or make_session_id(body.place or "", body.note or "")
            parse_session(sid)
            similar = [] if body.anyway or layout.session_dir(sid).exists() else layout.similar_today(sid, body.antenna)
            if similar:
                return JSONResponse({"detail": "Today already has a folder for this place and antenna. One sitting belongs in "
                                               "one folder; the frequency and what you record go into each file's name.",
                                     "similar": similar}, 409)
            info = layout.set_current(sid, body.antenna, body.remarks or "")
        except ValueError as e:
            raise HTTPException(400, str(e))
        manager._changed()
        return {"current": info}

    @app.delete("/api/datasession")
    def clear_data_session():
        layout.set_current(None)
        manager._changed()
        return {"current": None}

    # --- session --------------------------------------------------------
    @app.get("/api/session")
    def session():
        return manager.status()

    @app.post("/api/session")
    def open_session(body: OpenIn):
        try:
            manager.open_recording(body.recording_id)
        except KeyError as e:
            raise HTTPException(404, str(e))
        manager.start_offline_detection()       # the whole file, independent of playback
        return manager.status()

    @app.get("/api/devices")
    def devices():
        """Is a HackRF plugged in? (Not probed while a live session holds it.)"""
        st = manager.status()
        if st.get("mode") in ("live", "scan"):
            return {"hackrf": [], "in_use": True, "radio": st["name"]}
        try:
            found = find_hackrf()
        except Exception as e:                  # SoapySDR missing or broken
            return {"hackrf": [], "in_use": False, "error": str(e)}
        return {"hackrf": found, "in_use": False}

    @app.get("/api/radio/options")
    def radio_options():
        return {"sample_rates": SAMPLE_RATES, "lna_steps": LNA_STEPS, "vga_steps": VGA_STEPS,
                "freq_range": FREQ_RANGE, "bin_widths": BIN_WIDTHS}

    @app.get("/api/presets")
    def band_presets():
        return [b.to_dict() for b in presets.BANDS]

    @app.post("/api/session/live")
    def open_live(body: LiveIn):
        try:
            manager.open_live(**body.model_dump())
        except ValueError as e:
            raise HTTPException(400, str(e))
        except RuntimeError as e:               # no device, device busy
            raise HTTPException(503, f"Could not open the radio: {e}")
        return manager.status()

    @app.post("/api/session/scan")
    def open_scan(body: ScanIn):
        try:
            manager.open_scan(**body.model_dump())
        except ValueError as e:
            raise HTTPException(400, str(e))
        except RuntimeError as e:               # no device, device busy, hackrf_sweep missing
            raise HTTPException(503, f"Could not start the scan: {e}")
        return manager.status()

    @app.get("/api/receiver/profile")
    def receiver_profile():
        """Summary of the receiver profile (notebook 02): how it was measured, and the
        HackRF's own carriers, which the dashboard marks on the spectrum."""
        p = load_profile(data_dir / "receiver")
        if p is None:
            return {"available": False}
        return {"available": True, "condition": p.get("condition"), "created": p.get("created"),
                "internal_carriers": p.get("internal_carriers", [])}

    @app.post("/api/session/check")
    def receiver_check():
        try:
            return manager.receiver_check(load_profile(data_dir / "receiver"))
        except RuntimeError as e:
            raise HTTPException(409, str(e))

    @app.post("/api/session/record")
    def record(body: RecordIn):
        try:
            if body.on:
                manager.start_recording(body.seconds)
            else:
                manager.stop_recording()
        except RuntimeError as e:
            raise HTTPException(409, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))
        return manager.status()

    @app.delete("/api/session")
    def close_session():
        manager.close()
        return manager.status()

    @app.post("/api/session/control")
    def control(body: ControlIn):
        try:
            manager.control(body.model_dump(exclude_none=True))
        except RuntimeError as e:
            raise HTTPException(409, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))
        return manager.status()

    @app.post("/api/session/listen")
    def listen(body: ListenIn):
        try:
            return manager.listen_start(body.f_hz, body.mode, body.bw_hz, body.squelch, body.follow)
        except RuntimeError as e:
            raise HTTPException(409, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.get("/api/stations")
    def stations():
        """FM stations heard so far, with the names and texts they send."""
        return manager.stations.table()

    @app.delete("/api/session/listen")
    def listen_stop():
        manager.listen_stop()
        return {"active": False}

    @app.websocket("/ws/audio")
    async def audio_ws(ws: WebSocket):
        """Sound of the signal being listened to: binary messages = 16-bit mono at 48 kHz; the text message
        {"type": "flush"} = throw away what is buffered (another signal, a seek, a pause)."""
        await ws.accept()
        cur, seq, gen = None, 0, 0
        try:
            while True:
                now = manager.listener
                if now is not None and now.ended is not None:
                    now = None
                if now is not cur:
                    if cur:
                        cur.clients -= 1
                    if now:
                        now.clients += 1
                        seq, gen = max(0, now.seq - 2), now.gen
                    cur = now
                    await ws.send_json({"type": "flush"})
                if cur:
                    if cur.gen != gen:
                        gen, seq = cur.gen, cur.seq
                        await ws.send_json({"type": "flush"})
                    for seq, data in cur.since(seq):
                        await ws.send_bytes(data)
                    await asyncio.sleep(0.015)
                else:
                    await ws.send_json({"type": "idle"})        # also notices a closed browser
                    await asyncio.sleep(0.25)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            if cur:
                cur.clients -= 1

    @app.post("/api/session/inspect")
    def inspect(body: InspectIn):
        try:
            r = manager.inspect(body.track, body.f_hz, body.bw_hz, body.seconds, body.save)
            return JSONResponse(r)              # packed here, not on the thread that sends picture and sound
        except ProcessingError as e:            # a failed step, not a statement about the signal
            return JSONResponse({"detail": str(e), "outcome": e.outcome()}, 409 if e.stage == "capture" else 500)
        except KeyError as e:
            raise HTTPException(404, str(e).strip("'"))
        except ValueError as e:
            raise HTTPException(400, str(e))
        except RuntimeError as e:
            raise HTTPException(409, str(e))

    @app.get("/api/session/inspections")
    def inspections():
        """This session's inspections (kept until the session ends unless saved)."""
        return manager.inspections()

    @app.get("/api/session/inspections/{key}")
    def inspection(key: str):
        try:
            return manager.inspection(key)
        except KeyError as e:
            raise HTTPException(404, str(e).strip("'"))

    @app.post("/api/session/inspections/{key}/save")
    def save_inspection(key: str, body: dict | None = None):
        """Keep this inspection permanently (observation + I/Q, matched to history)."""
        try:
            return manager.save_inspection(key, (body or {}).get("note"))
        except KeyError as e:
            raise HTTPException(404, str(e).strip("'"))
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.get("/api/session/inspect/view")
    def inspect_view(key: str, t0_ms: float, t1_ms: float):
        """Zoom: envelope, I/Q and instantaneous frequency of a recent inspection between t0 and t1."""
        try:
            return manager.inspect_view(key, t0_ms, t1_ms)
        except KeyError as e:
            raise HTTPException(404, str(e).strip("'"))

    @app.post("/api/session/arm")
    def arm(body: ArmIn):
        try:
            return manager.arm(**body.model_dump())
        except ValueError as e:
            raise HTTPException(400, str(e))
        except RuntimeError as e:
            raise HTTPException(409, str(e))

    @app.get("/api/session/arm")
    def arm_status():
        return manager.arm_status()

    @app.delete("/api/session/arm")
    def disarm():
        return manager.disarm()

    @app.get("/api/history")
    def history(f_hz: float, bw_hz: float = 10e3):
        """Earlier observations and detector sightings of the signal at f_hz."""
        try:
            return manager.history(f_hz, bw_hz)
        except RuntimeError as e:
            raise HTTPException(409, str(e))

    @app.get("/api/session/detections")
    def detections():
        return manager.detections()

    @app.get("/api/session/detections/offline")
    def offline_detections():
        """The complete search of the open recording: progress, coverage and every signal found."""
        return manager.offline_status(tracks=True)

    @app.post("/api/session/detections/offline")
    def start_offline_detections():
        """Search it again (e.g. after changing the detector's minimum SNR)."""
        try:
            return manager.start_offline_detection()
        except RuntimeError as e:
            raise HTTPException(409, str(e))

    @app.get("/api/session/overview")
    def overview(rows: int = 300, nfft: int = 1024):
        try:
            times, p = manager.overview(min(rows, 1000), nfft)
        except RuntimeError as e:
            raise HTTPException(409, str(e))
        lo, hi = float(np.percentile(p, 5)) - 3, float(p.max())
        q = np.clip((p - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
        st = manager.status()
        return {"rows": int(p.shape[0]), "cols": int(p.shape[1]),
                "times_s": times.tolist(), "min_db": lo, "max_db": hi,
                "freq_lo_hz": st["center_freq_hz"] - st["sample_rate_hz"] / 2,
                "freq_hi_hz": st["center_freq_hz"] + st["sample_rate_hz"] / 2,
                "data_b64": base64.b64encode(q.tobytes()).decode()}

    # --- spectrum stream ------------------------------------------------
    @app.websocket("/ws/spectrum")
    async def spectrum_ws(ws: WebSocket):
        await ws.accept()
        loop = asyncio.get_running_loop()
        sent_rev, paused_rev, last_status_t, sent_det = None, None, 0.0, None
        try:
            while True:
                t0 = loop.time()
                st = manager.status()
                try:
                    if st.get("active") and st["playing"]:
                        paused_rev = None
                        frame = await asyncio.to_thread(manager.next_frame)
                        if frame is not None:
                            await ws.send_bytes(frame_bytes(frame))
                    elif st.get("active") and st["rev"] != paused_rev:
                        # Paused: send the spectrum at the playhead once per change.
                        frame = await asyncio.to_thread(manager.current_frame)
                        if frame is not None:
                            await ws.send_bytes(frame_bytes(frame))
                            paused_rev = st["rev"]
                except RuntimeError:                # session closed meanwhile
                    pass
                # Detections (boxes + candidate table) whenever they changed
                if manager.det_rev != sent_det:
                    sent_det = manager.det_rev
                    await ws.send_json(manager.detections())
                # Status on every change, and twice a second for the health readouts.
                st = manager.status()
                if st["rev"] != sent_rev or t0 - last_status_t > 0.5:
                    await ws.send_json({"type": "status", **st})
                    sent_rev, last_status_t = st["rev"], t0
                # Keep the frame rate steady: subtract the time spent computing.
                await asyncio.sleep(max(0.0, 1 / st.get("fps", 20) - (loop.time() - t0)))
        except WebSocketDisconnect:
            pass

    return app
