import numpy as np
from app.userapi.robotics_api import robot, RobotError
print("home tcp:", [round(v,3) for v in robot.tcp()["pos"]])
dets = robot.detect(camera="top_cam")
print("detections:", [(d["color"], d["shape"], round(d["confidence"],2)) for d in dets])
try:
    res = robot.vision_pick(color="red", shape="cube")
    print("pick object:", res["object"]["name"], "grasp:", res["grasp_check"])
    print("log:", res["log"])
except RobotError as e:
    print("PICK FAILED:", e.code, e)
