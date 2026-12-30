import asyncio, json, sys, time, urllib.request as u, websockets
import os; B="127.0.0.1:"+os.environ.get("PORT","8011")
def req(m,p,b=None):
    r=u.Request(f"http://{B}{p}",json.dumps(b).encode() if b is not None else None,{"Content-Type":"application/json"},method=m)
    return json.load(u.urlopen(r,timeout=30))
async def go(wait,spec):
    t=time.time(); await asyncio.to_thread(req,"POST","/api/session",{"recording_id":1}); print("open",round(time.time()-t,2))
    if wait:
        while (await asyncio.to_thread(req,"GET","/api/session/detections/offline"))["state"]=="running": await asyncio.sleep(.3)
        print("search done",round(time.time()-t,1))
    async def sp():
        async with websockets.connect(f"ws://{B}/ws/spectrum",max_size=None) as w:
            async for _ in w: pass
    s=asyncio.create_task(sp()) if spec else None
    t=time.time(); await asyncio.to_thread(req,"POST","/api/session/listen",{"f_hz":99.9e6}); print("listen answered",round(time.time()-t,2))
    n=0; first=None; low=9; late=0
    async with websockets.connect(f"ws://{B}/ws/audio") as w:
        while time.time()-t<9:
            try: m=await asyncio.wait_for(w.recv(),1)
            except asyncio.TimeoutError: continue
            if isinstance(m,bytes):
                now=time.time()
                if first is None: first=now; print("first sound",round(first-t,2))
                r=n/96000-(now-first); low=min(low,r); n+=len(m)
    print("sound s",n/96000,"worst reserve",round(low,2))
    if s: s.cancel()
    req("DELETE","/api/session/listen")
asyncio.run(go(int(sys.argv[1]),int(sys.argv[2])))
