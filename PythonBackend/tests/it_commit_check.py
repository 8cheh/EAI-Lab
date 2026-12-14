import os
import json, time, urllib.request
B=f"http://127.0.0.1:{os.environ.get('EAI_PORT', '8765')}"
def get(p):
    return json.loads(urllib.request.urlopen(B+p, timeout=30).read())
def post(p, body):
    req=urllib.request.Request(B+p, data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=120).read())
demos=get("/api/demos"); print("demos:", len(demos))
ids=[d["id"] for d in demos[:1]]
print("using demo", ids, "frames", demos[0]["n_frames"] if demos else None)
r=post("/api/training/start", {"demo_ids":ids, "config":{"epochs":3,"batch_size":64,"lr":0.001}}); print("start:", r)
t0=time.time(); st={}
while time.time()-t0<300:
    st=get("/api/training/status")
    if st["state"]!="running": break
    time.sleep(0.5)
print("final status:", {k:st.get(k) for k in ("state","epoch","epochs","train_loss","val_loss","model_path")})
c=post("/api/training/commit", {}); print("commit:", json.dumps(c, ensure_ascii=False)[:400])
m=get("/api/models"); print("models:", len(m), m[0]["name"] if m else None, "val_loss", m[0]["val_loss"] if m else None)
tr=get("/api/training/runs"); print("training runs:", len(tr), tr[0]["status"] if tr else None, "curve points", len(tr[0]["curve"]) if tr else 0)
