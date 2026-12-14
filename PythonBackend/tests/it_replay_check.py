import os
import json, urllib.request
B=f"http://127.0.0.1:{os.environ.get('EAI_PORT', '8765')}"
def get(p): return json.loads(urllib.request.urlopen(B+p, timeout=60).read())
rl=get("/api/replays"); print("replays:", [(r["id"], r["n_frames"]) for r in rl][:4])
rid=rl[0]["id"]
body=get(f"/api/replays/{rid}/frames?start=0&count=100000")
res=body.get("result", body)
fr=res["frames"]; print("frames:", len(fr), "total:", res.get("total"))
f0,f1=fr[0],fr[-1]
print("q0:", [round(v,3) for v in f0["q"]], "-> q1:", [round(v,3) for v in f1["q"]])
print("bodies in frame:", len(f0.get("bodies", [])), "keys:", sorted(f0.keys())[:12])
print("model_action sample:", [round(v,3) for v in f0.get("model_action", [])][:8])
