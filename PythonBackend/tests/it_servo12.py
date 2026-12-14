import os
import json, urllib.request, urllib.error
B=f"http://127.0.0.1:{os.environ.get('EAI_PORT', '8765')}"
def post(p,b,t=240):
    r=urllib.request.Request(B+p, data=json.dumps(b).encode(), headers={"Content-Type":"application/json"})
    try:
        return json.loads(urllib.request.urlopen(r, timeout=t).read())
    except urllib.error.HTTPError as e:
        body=e.read().decode("utf-8","replace")
        print("HTTP", e.code, body[:600]); raise
post("/api/scene/preset", {"name":"basic"})
r=post("/api/vision/servo", {"color":"red","shape":"cube","iterations":12,"tolerance":0.01})
res=r["result"]
print("converged:", res["converged"], "final_mm:", round(res["final_error_m"]*1000,2), "camera:", res["camera_used"], "switched:", res["switched_to_wrist"])
print("errors_mm:", [round(h["error_m"]*1000,1) for h in res["history"]])
