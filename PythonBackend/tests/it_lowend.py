import os
import asyncio, json, time, urllib.request
import websockets

def post(p,b):
    r=urllib.request.Request(f"http://127.0.0.1:{os.environ.get('EAI_PORT', '8765')}"+p, data=json.dumps(b).encode(), headers={"Content-Type":"application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=30).read())

async def count_states(seconds=4.0):
    n=0; t0=time.time()
    async with websockets.connect("ws://127.0.0.1:8765/ws", max_size=8_000_000) as ws:
        while time.time()-t0 < seconds:
            try:
                msg=json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
            except asyncio.TimeoutError:
                break
            if msg.get("type")=="state": n+=1
    return n/seconds

async def main():
    print("set low_end=False:", post("/api/settings", {"low_end_mode": False}))
    print("state rate (30 Hz target):", round(await count_states(4),1), "Hz")
    print("set low_end=True:", post("/api/settings", {"low_end_mode": True}))
    print("state rate (15 Hz target):", round(await count_states(4),1), "Hz")
    print("vision default:", post("/api/settings", {"low_end_mode": True})["vision_width"], "x", post("/api/settings", {"low_end_mode": True})["vision_height"])

asyncio.run(main())
