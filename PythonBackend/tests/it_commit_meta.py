import os
import json, time, urllib.request
B=f"http://127.0.0.1:{os.environ.get('EAI_PORT', '8765')}"
def get(p): return json.loads(urllib.request.urlopen(B+p, timeout=60).read())
def post(p,b,t=600):
    r=urllib.request.Request(B+p, data=json.dumps(b).encode(), headers={"Content-Type":"application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=t).read())
demos=get("/api/demos"); did=demos[0]["id"]; print("demo", did, demos[0]["n_frames"])
post("/api/training/start", {"demo_ids":[did], "config":{"epochs":2,"batch_size":64,"lr":0.001}})
t0=time.time()
while time.time()-t0<300:
    st=get("/api/training/status")
    if st["state"]!="running": break
    time.sleep(0.4)
print("train:", st["state"], "train", round(st["train_loss"],6), "val", round(st["val_loss"],6))
c=post("/api/training/commit", {}); print("commit saved:", c["result"]["saved"], "model_id", c["result"]["model_id"])
m=[x for x in get("/api/models") if x["id"]==c["result"]["model_id"]][0]
print("meta:", json.dumps(m["meta"], ensure_ascii=False))
print("val_loss:", m["val_loss"], "train_loss:", m["train_loss"], "epochs:", m["epochs"])
