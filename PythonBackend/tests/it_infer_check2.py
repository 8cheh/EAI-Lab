import os
import json, time, urllib.request
B=f"http://127.0.0.1:{os.environ.get('EAI_PORT', '8765')}"
def get(p): return json.loads(urllib.request.urlopen(B+p, timeout=60).read())
def post(p, b, t=600):
    r=urllib.request.Request(B+p, data=json.dumps(b).encode(), headers={"Content-Type":"application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=t).read())
mid=max(m["id"] for m in get("/api/models"))
post(f"/api/models/{mid}/load", {})
res=post(f"/api/models/{mid}/infer", {"steps":80,"hz":10})["result"]
print("infer:", {k:res[k] for k in ("success","steps","elapsed_s")}, "displacement:", res["object_displacement"])
rid=res["replay"]["id"]
fr=get(f"/api/replays/{rid}/frames?start=0&count=100000")["frames"]
print("replay frames:", len(fr))
q0=fr[0]["q"]; q1=fr[-1]["q"]
print("q start:", [round(v,3) for v in q0])
print("q end:  ", [round(v,3) for v in q1])
print("max joint move (rad):", round(max(abs(a-b) for a,b in zip(q0,q1)),3))
g0,g1=fr[0]["gripper"], fr[-1]["gripper"]; print("gripper start/end mm:", round(g0*1000,1), round(g1*1000,1))
print("first action_q:", [round(v,3) for v in fr[0]["action_q"]])
