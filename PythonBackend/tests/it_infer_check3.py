import os
import json, time, urllib.request
B=f"http://127.0.0.1:{os.environ.get('EAI_PORT', '8765')}"
def get(p): return json.loads(urllib.request.urlopen(B+p, timeout=60).read())
def post(p,b,t=600):
    r=urllib.request.Request(B+p, data=json.dumps(b).encode(), headers={"Content-Type":"application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=t).read())
mids=[m["id"] for m in get("/api/models")]
mid=max(mids); print("model", mid, get("/api/models")[0]["meta"])
res=post(f"/api/models/{mid}/infer", {"steps":40,"hz":10})["result"]
print("infer:", {k:res[k] for k in ("steps","success","scene_changed","sim_duration_s","elapsed_s")})
print("displacement:", res["object_displacement"])
fr=get(f"/api/replays/{res['replay']['id']}/frames?start=0&count=100")["result"]["frames"]
print("frames", len(fr), "t0", fr[0]["t"], "tN", fr[-1]["t"], "dt", round(fr[-1]["t"]-fr[0]["t"],3))
