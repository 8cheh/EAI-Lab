import os
import asyncio, json, time, urllib.request
import websockets
def post(p,b):
    r=urllib.request.Request(f"http://127.0.0.1:{os.environ.get('EAI_PORT', '8765')}"+p, data=json.dumps(b).encode(), headers={"Content-Type":"application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=30).read())
async def rate(seconds=4.0):
    ts=[]; t0=time.time()
    async with websockets.connect("ws://127.0.0.1:8765/ws", max_size=8_000_000) as ws:
        while time.time()-t0<seconds:
            msg=json.loads(await asyncio.wait_for(ws.recv(), timeout=3))
            if msg.get("type")=="state": ts.append(time.time()-t0)
    return len(ts)/max(ts[-1]-ts[0],1e-6) if len(ts)>1 else 0
async def main():
    print("30Hz:", post("/api/settings", {"low_end_mode": False})["state_hz"], "->", round(await rate(4),1), "Hz")
    print("15Hz:", post("/api/settings", {"low_end_mode": True})["state_hz"], "->", round(await rate(4),1), "Hz")
asyncio.run(main())
