import os
import json, time, urllib.request
B=f"http://127.0.0.1:{os.environ.get('EAI_PORT', '8765')}"
def st(): return json.loads(urllib.request.urlopen(B+"/api/state", timeout=10).read())
a=st(); t0=time.time(); time.sleep(3.0); b=st(); dt=time.time()-t0
print("control steps in %.2fs: %d -> %.1f Hz" % (dt, b["step"]-a["step"], (b["step"]-a["step"])/dt))
print("sim time delta: %.2f" % (b["sim_time"]-a["sim_time"]))
