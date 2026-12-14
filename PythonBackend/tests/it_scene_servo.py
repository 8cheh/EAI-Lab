import os
import json, urllib.request
B=f"http://127.0.0.1:{os.environ.get('EAI_PORT', '8765')}"
def get(p): return json.loads(urllib.request.urlopen(B+p, timeout=60).read())
def post(p,b,t=180):
    r=urllib.request.Request(B+p, data=json.dumps(b).encode(), headers={"Content-Type":"application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=t).read())
print("scene objects:", [(o["name"], [round(v,3) for v in o["pos"]]) for o in get("/api/scene")["objects"]])
# 场景物体 CRUD 快速验证
r=post("/api/scene/object", {"op":"add","kind":"cube","color":"purple","x":0.30,"y":0.18,"size":0.03})
print("add ->", len(r["result"]["objects"]))
oid=[o for o in r["result"]["objects"] if o["kind"]=="cube" and o["color"]=="purple"][-1]["object_id"]
r=post("/api/scene/object", {"op":"move","object_id":oid,"pos":[0.32,0.16,0.015]})
print("move ->", [round(v,3) for v in [o for o in r["result"]["objects"] if o["object_id"]==oid][0]["pos"]])
r=post("/api/scene/object", {"op":"remove","object_id":oid})
print("remove ->", len(r["result"]["objects"]))
# 视觉伺服（basic 场景已有 red cube）
post("/api/scene/preset", {"name":"basic"})
r=post("/api/vision/servo", {"color":"red","shape":"cube","iterations":3,"tolerance":0.01})
res=r["result"]; print("servo converged:", res["converged"], "final err m:", round(res["final_error_m"],4), "rounds:", len(res["history"]))
for h in res["history"]: print("  round", h["iteration"], "err_mm", round(h["error_m"]*1000,1))
