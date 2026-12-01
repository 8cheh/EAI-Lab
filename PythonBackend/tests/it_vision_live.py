import sys, json, numpy as np
from app.userapi.robotics_api import robot, RobotError

print("health:", robot._get("/api/health")["status"])
print("joints:", [round(v,3) for v in robot.positions()])
robot.home(); print("home tcp:", [round(v,3) for v in robot.tcp()["pos"]])
dets = robot.detect(camera="top_cam")
print("detections:", len(dets))
for d in dets:
    print("  ", d["color"], d["shape"], "pixel", d["pixel"], "depth %.3f"%d["depth_m"], "world", [round(v,3) for v in d["pos_world"]], "conf %.2f"%d["confidence"])
