import os
import json, urllib.request
B=f"http://127.0.0.1:{os.environ.get('EAI_PORT', '8765')}"
def post(p,b,t=180):
    r=urllib.request.Request(B+p, data=json.dumps(b).encode(), headers={"Content-Type":"application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=t).read())
post("/api/scene/preset", {"name":"basic"})
r=post("/api/vision/servo", {"color":"red","shape":"cube","iterations":8,"tolerance":0.01})
res=r["result"]; print("converged:", res["converged"], "final mm:", round(res["final_error_m"]*1000,2))
print("errors(mm):", [round(h["error_m"]*1000,1) for h in res["history"]])
