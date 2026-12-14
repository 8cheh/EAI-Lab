import os
import asyncio, json, time
import websockets

async def main():
    ts=[]
    t0=time.time()
    async with websockets.connect(f"ws://127.0.0.1:{os.environ.get(\'EAI_PORT\', \'8765\')}/ws", max_size=8_000_000) as ws:
        while time.time()-t0 < 6:
            try: msg=json.loads(await asyncio.wait_for(ws.recv(), timeout=3))
            except asyncio.TimeoutError: print("timeout waiting"); break
            if msg.get("type")=="state":
                ts.append(time.time()-t0)
    if len(ts)>1:
        d=[round(ts[i+1]-ts[i],3) for i in range(len(ts)-1)]
        print("states:", len(ts), "over %.2fs -> %.1f Hz" % (ts[-1]-ts[0], (len(ts)-1)/(ts[-1]-ts[0])))
        print("interval min/median/max:", min(d), sorted(d)[len(d)//2], max(d))

asyncio.run(main())
