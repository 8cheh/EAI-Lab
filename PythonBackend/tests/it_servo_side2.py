import os
import json, urllib.request
B=f"http://127.0.0.1:{os.environ.get('EAI_PORT', '8765')}"
def get(p): return json.loads(urllib.request.urlopen(B+p, timeout=60).read())
def post(p,b,t=300):
    r=urllib.request.Request(B+p, data=json.dumps(b).encode(), headers={"Content-Type":"application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=t).read())
try:
    post("/api/scene/preset", {"name":"basic"})
    d=get("/api/vision/detect?camera=side_cam"); print("side_cam:", [(x["color"], x["shape"], [round(v,2) for v in x["pos_world"]]) for x in d["result"]["detections"]])
    r=post("/api/vision/servo", {"color":"red","shape":"cube","iterations":12,"tolerance":0.01})
    res=r["result"]; print("servo:", res["converged"], "lost", res.get("lost_target"), "final_mm", round(res["final_error_m"]*1000,1), "cams", res["camera_used"])
    print("errors_mm:", [round(h["error_m"]*1000,1) for h in res["history"]])
except Exception as e:
    print("ERR", type(e).__name__, e)
