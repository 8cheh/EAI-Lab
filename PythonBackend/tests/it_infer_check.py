import os
import json, time, urllib.request
B=f"http://127.0.0.1:{os.environ.get('EAI_PORT', '8765')}"
def get(p):
    return json.loads(urllib.request.urlopen(B+p, timeout=60).read())
def post(p, body, timeout=300):
    req=urllib.request.Request(B+p, data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())
# 重新训练并 commit，确保模型库里有最新修复后的模型
demos=get("/api/demos"); ids=[demos[0]["id"]]
post("/api/training/start", {"demo_ids":ids,"config":{"epochs":5,"batch_size":64,"lr":0.001}})
t0=time.time()
while time.time()-t0<300:
    st=get("/api/training/status")
    if st["state"]!="running": break
    time.sleep(0.5)
print("train:", st["state"], round(st["train_loss"] or 0,5), round(st["val_loss"] or 0,5))
c=post("/api/training/commit", {}); mid=c["result"]["model_id"]; print("committed model_id", mid)
print("load:", json.dumps(post(f"/api/models/{mid}/load", {}), ensure_ascii=False)[:300])
r=post(f"/api/models/{mid}/infer", {"steps":40,"hz":10}, timeout=600)
print("infer:", json.dumps(r["result"], ensure_ascii=False)[:600])
