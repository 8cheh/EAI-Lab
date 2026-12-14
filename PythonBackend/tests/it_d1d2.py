import os
import json, time, urllib.request, urllib.error
B=f"http://127.0.0.1:{os.environ.get('EAI_PORT', '8765')}"
def get(p): return json.loads(urllib.request.urlopen(B+p, timeout=60).read())
def post(p,b,t=300):
    r=urllib.request.Request(B+p, data=json.dumps(b).encode(), headers={"Content-Type":"application/json"})
    try:
        return json.loads(urllib.request.urlopen(r, timeout=t).read())
    except urllib.error.HTTPError as e:
        return {"http_error": e.code, "body": e.read().decode("utf-8","replace")[:300]}
# D1: IDE stop
print("run loop:", post("/api/ide/run", {"code":"while True:\n    pass\n"})["result"]["state"])
time.sleep(1.0)
print("stop:", post("/api/ide/stop", {})["result"])
time.sleep(1.5)
print("status after 1.5s:", {k: get("/api/ide/status")[k] for k in ("state","exit_code","last_error")})
# D2: training stop -> training_runs finalized
demos=get("/api/demos"); did=demos[0]["id"]
r=post("/api/training/start", {"demo_ids":[did], "config":{"epochs":200,"batch_size":64,"lr":0.001}})
rid=r["result"]["run_id"]; print("training run", rid)
time.sleep(1.2)
print("stop training:", post("/api/training/stop", {})["result"]["state"])
time.sleep(1.0)
runs={x["id"]:x for x in get("/api/training/runs")}
r=runs.get(rid); print("run record:", {k:r[k] for k in ("id","status","ended_at","model_id")} if r else None)
# commit after stop -> no_model, run stays stopped
c=post("/api/training/commit", {}); print("commit after stop:", str(c)[:180])
# curriculum persistence
post("/api/courses/b2_fk/check", {}); post("/api/courses/b3_ik/check", {})
