"""阶段 1 冒烟测试：模型编译、状态快照、FK/IK、关节控制、RGB-D 渲染。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.kinematics.kinematics import Kinematics
from app.simulation.model_builder import robot_metadata
from app.simulation.scene import build_preset
from app.simulation.simulator import HOME_QPOS, Simulator


def main() -> int:
    scene = build_preset("basic")
    sim = Simulator(scene, realtime=False)
    print("model:", sim.model.nq, "qpos,", sim.model.nu, "actuators,", sim.model.nbody, "bodies")
    print("max reach:", robot_metadata()["geometry"]["max_reach_m"], "m")

    snap = sim.snapshot()
    print("home joints:", [round(j["pos"], 3) for j in snap["joints"]])
    print("tcp:", [round(v, 3) for v in snap["tcp"]["pos"]])
    print("objects:", [(o["name"], [round(v, 3) for v in o["pos"]]) for o in snap["objects"]])
    print("collisions:", snap["collision"]["count"])

    kin = Kinematics(sim.model)
    fk = kin.fk(HOME_QPOS)
    print("FK home tcp:", [round(float(v), 3) for v in fk[0]])
    print("FK euler:", [round(v, 3) for v in kin.fk_full(HOME_QPOS)["euler"]])
    print("manipulability:", round(kin.fk_full(HOME_QPOS)["manipulability"], 4))

    target = np.array([0.35, -0.10, 0.16])
    down = np.array([np.pi, 0.0, 0.0])
    res = kin.ik(target, target_euler=down)
    print("IK ok:", res.ok, "err(mm):", round(res.pos_error_m * 1000, 2),
          "iters:", res.iterations, "seed:", res.used_seed, "msg:", res.message)
    if res.ok:
        back = kin.fk(res.q)[0]
        print("IK -> FK check:", [round(float(v), 4) for v in back])
    # 不可达目标
    far = kin.ik(np.array([1.6, 0.0, 0.5]))
    print("unreachable ok:", far.ok, "reachable:", far.reachable, "msg:", far.message)

    # 关节控制
    q = HOME_QPOS.copy()
    q[0] = 0.5
    sim.set_joint_targets(q)
    for _ in range(200):
        sim.step_once()
    snap = sim.snapshot()
    print("after J1 move:", round(snap["joints"][0]["pos"], 3), "tcp x:", round(snap["tcp"]["pos"][0], 3))

    # 夹爪
    sim.set_gripper_opening(0.0)
    for _ in range(100):
        sim.step_once()
    print("gripper opening after close:", round(sim.current_gripper_opening(), 4))

    # 渲染
    try:
        from app.simulation.renderer import RGBDRenderer
        r = RGBDRenderer(sim.model)
        rgb, depth = r.render(sim.data, "top_cam", 320, 240)
        print("render ok:", rgb.shape, "depth", depth.shape if depth is not None else None,
              "range", round(float(depth.min()), 3), round(float(depth.max()), 3))
        out = Path(__file__).resolve().parents[1] / ".." / "Data" / "logs"
        out.mkdir(parents=True, exist_ok=True)
        try:
            import cv2
            cv2.imwrite(str(out / "smoke_top.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            print("saved", out / "smoke_top.png")
        except ImportError:
            from PIL import Image
            Image.fromarray(rgb).save(str(out / "smoke_top.png"))
            print("saved via PIL")
    except Exception as exc:
        print("render FAILED:", type(exc).__name__, exc)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
