"""Live listening test against a running Tayf (PORT): listen_live.py <seconds> <sample rate> <MHz> [inspect at s]
Prints how far the sound ever fell behind real time, silent gaps, and what the server skipped."""
import asyncio, json, os, sys, time, urllib.request as u
import numpy as np, websockets
B = "127.0.0.1:" + os.environ.get("PORT", "8011"); T, fs, f = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]) * 1e6
INS = float(sys.argv[4]) if len(sys.argv) > 4 else None
def req(m, p, b=None):
    try: return json.load(u.urlopen(u.Request(f"http://{B}{p}", json.dumps(b).encode() if b is not None else None, {"Content-Type": "application/json"}, method=m), timeout=60))
    except u.HTTPError as e: return {"error": e.read().decode()}
async def main():
    st = await asyncio.to_thread(req, "POST", "/api/session/live", {"radio": "hackrf", "center_hz": 98.5e6, "sample_rate_hz": fs, "lna_db": 24, "vga_db": 24, "antenna_id": "whip-5dbi"})
    print(st.get("name"), st.get("error", "")); await asyncio.sleep(1)
    async def spectrum():
        async with websockets.connect(f"ws://{B}/ws/spectrum", max_size=None) as w:
            async for _ in w: pass
    sp = asyncio.create_task(spectrum())
    print(await asyncio.to_thread(req, "POST", "/api/session/listen", {"f_hz": f}))
    t = time.time(); n = 0; first = None; low = 9; when = 0; zeros = 0; parts = []
    async def inspect():
        await asyncio.sleep(INS); a = time.time(); r = await asyncio.to_thread(req, "POST", "/api/session/inspect", {"f_hz": f, "bw_hz": 200e3, "seconds": 1.0})
        print("inspection", round(time.time() - a, 1), "s:", (r.get("modulation") or {}).get("decision"), r.get("error", ""))
    it = asyncio.create_task(inspect()) if INS else None
    async with websockets.connect(f"ws://{B}/ws/audio") as w:
        while time.time() - t < T:
            m = await w.recv()
            if isinstance(m, bytes):
                now = time.time(); first = first or now; r = n / 96000 - (now - first)
                if r < low: low, when = r, now - t
                n += len(m); a = np.frombuffer(m, "<i2"); zeros += int(not a.any()); parts.append(a)
    if it: await it
    st = req("GET", "/api/session"); l = st["listen"]
    print(f"sound {n/96000:.2f} s in {time.time()-first:.2f} s | worst delay {-low*1000:.0f} ms at {when:.0f} s | silent blocks {zeros} | skipped {l['skipped_s']} s | overflows {st['overflows']} | snr {l['snr_db']} {l['quality']} {l['ended']}")
    np.save(os.environ.get("OUT", "NUL"), np.concatenate(parts)) if os.environ.get("OUT") else None
    sp.cancel(); req("DELETE", "/api/session")
asyncio.run(main())
