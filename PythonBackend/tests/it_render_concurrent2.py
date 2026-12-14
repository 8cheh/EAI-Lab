import os
import json, base64, urllib.request, concurrent.futures, time
B=f"http://127.0.0.1:{os.environ.get('EAI_PORT', '8765')}"
def cap(i):
    t0=time.time()
    r=json.loads(urllib.request.urlopen(B+"/api/vision/capture?camera=top_cam&width=320&height=240&detect=true", timeout=60).read())
    res=r.get("result", r)
    png=base64.b64decode(res.get("rgb_png_b64",""))
    return (i, len(png), len(res.get("detections", [])), round(time.time()-t0,2))
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    rows=list(ex.map(cap, range(8)))
print("captures:", rows)
print("all valid:", all(r[1] > 3000 and r[2] > 0 for r in rows))
h=json.loads(urllib.request.urlopen(B+"/api/health", timeout=10).read())
print("health:", h["status"], "vision", h["features"]["vision"])
