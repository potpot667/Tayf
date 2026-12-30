"""Notebook 15: the whole Inspect button, through the app's session manager (temporary database), on the new recordings: answer and time."""
import sys, shutil, tempfile, time; import tayf
from pathlib import Path
from tayf.ml.classify import load_model
from tayf.session.manager import SessionManager
from tayf.store.db import Store
ROOT = Path("C:/Users/USER/Desktop/Ali/Projects/Tayf/data"); REC = ROOT / "sessions/28-12-2026-home/recordings"
CASES = [("3G (what was clicked as GSM)", "22-01-55", 1., 927.4e6, 5e6), ("GSM 935.2", "22-01-55", 1., 935.2e6, 200e3), ("GSM 931.8", "22-01-55", 1., 931.8e6, 200e3), ("walkie-talkie, tone", "22-32-32", 2., 145.525e6, 25e3), ("walkie-talkie, speech", "22-33-30", 3., 145.525e6, 25e3),
         ("walkie-talkie, silent", "22-31-00", 3., 145.525e6, 25e3), ("FM 100.5 (no stereo pilot)", "21-53-04", 1., 100.5e6, 200e3), ("LTE", "22-11-22", 1., 813.5e6, 13.5e6), ("BLE ESP32", "22-15-30", 1., 2402e6, 1.5e6), ("key fob", "22-20-02", .5, 314.3516e6, 100e3)]
tmp = Path(tempfile.mkdtemp(prefix="tayf_e2e_")); (tmp / "receiver").mkdir(); shutil.copy(ROOT / "receiver/profile.json", tmp / "receiver/profile.json"); store = Store(tmp / "tayf.db"); m = SessionManager(store, tmp); store.scan_folder(REC); load_model(); tot = 0
try:
    ids = {Path(r["meta_path"]).name[11:19]: r["id"] for r in store.recordings()}
    for n, k, t0, f, bw in CASES[int(sys.argv[1]) if len(sys.argv) > 1 else 0:]:
        a = m.open_recording(ids[k]); a.source.seek(t0); time.sleep(4); t = time.perf_counter(); r = m.inspect(f_hz=f, bw_hz=bw, seconds=1.0); w = time.perf_counter() - t; tot += w; q = r["modulation"]; print(f"{n:30s} {w:5.1f} s  {q['status']:10s} {q['decision']}  {q.get('families')}  {(q.get('basis') or '')[:110]}", flush=True); m.close()
finally: m.close(); store.close(); shutil.rmtree(tmp, ignore_errors=True)
print("total", round(tot, 1), "s", Path(tayf.__file__).parent)
