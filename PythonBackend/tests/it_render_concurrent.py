import os
import json, base64, urllib.request, concurrent.futures, time
B=f"http://127.0.0.1:{os.environ.get('EAI_PORT', '8765')}"
def cap(i):
    t0=time.time()
    r=json.loads(urllib.request.urlopen(B+"/api/vision/capture?camera=top_cam&width=320&height=240&detect=true", timeout=60).read())
    res=r.get("result", r)
    png=base64.b64decode(res.get("rgb_png_b64",""))
    # 用 PNG 文件大小和检测数量判断是否黑图（黑图几乎无内容，压缩后很小）
    return (i, len(png), len(res.get("detections", [])), round(time.time()-t0,2))
# 并发 6 个请求，模拟前端/脚本同时取图
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
    for row in ex.map(cap, range(6)):
        print("req", row[0], "png bytes", row[1], "detections", row[2], "耗时", row[3], "s")
