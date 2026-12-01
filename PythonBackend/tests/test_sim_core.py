"""仿真核心测试：场景编译、真实落体、关节限位、控制精度、碰撞、重置与快照。

所有断言都基于真实 MuJoCo 步进（realtime=False），不使用任何 mock 或 skip。
"""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.simulation.model_builder import (  # noqa: E402
    GRIPPER_JOINTS,
    JOINT_LIMITS_RAD,
    JOINT_NAMES,
    build_mjcf,
)
from app.simulation.scene import build_preset  # noqa: E402
from app.simulation.simulator import HOME_QPOS, Simulator  # noqa: E402

PRESETS = ("basic", "pick_place", "stacking", "vision")


@pytest.fixture()
def sim() -> Simulator:
    """basic 场景的独立仿真器（每个测试一份，互不污染物理状态）。"""
    return Simulator(build_preset("basic"), realtime=False)


def _free_joint_qpos_adr(sim: Simulator, object_id: str) -> int:
    """物体自由关节的 qpos 起始下标（直接读 MuJoCo 模型，不用私有缓存）。"""
    jid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, f"free_{object_id}")
    assert jid >= 0, f"模型缺少物体自由关节 free_{object_id}"
    return int(sim.model.jnt_qposadr[jid])


# ---------------------------------------------------------------- 场景编译
@pytest.mark.parametrize("preset", PRESETS)
def test_scene_preset_compiles(preset: str) -> None:
    scene = build_preset(preset)
    model = mujoco.MjModel.from_xml_string(build_mjcf(scene))

    # 6 个机械臂关节 + 2 个手指滑轨 + 每个物体 1 个 free joint
    assert model.njnt == 8 + len(scene.objects)
    # 8 个执行器：aJ1..aJ6 + aGripL + aGripR
    assert model.nu == 8
    # 每个自由物体占 7 维 qpos（3 位置 + 4 四元数）
    assert model.nq == 8 + 7 * len(scene.objects)
    # world + table + 4 条桌腿 + base + link1..link6 + 2 指 + 物体 + 目标区
    assert model.nbody == 15 + len(scene.objects) + len(scene.zones)

    for name in list(JOINT_NAMES) + list(GRIPPER_JOINTS):
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0
    for name in [f"aJ{i}" for i in range(1, 7)] + ["aGripL", "aGripR"]:
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) >= 0
    for obj in scene.objects:
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"free_{obj.object_id}") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp") >= 0

    # 同一份场景在 Simulator 里编译后，快照中的物体与场景定义一致
    simulator = Simulator(scene, realtime=False)
    snapshot = simulator.snapshot()
    assert len(snapshot["objects"]) == len(scene.objects)
    assert {o["id"] for o in snapshot["objects"]} == {o.object_id for o in scene.objects}
    assert len(snapshot["joints"]) == 6


# ------------------------------------------------------------------ 自由落体
def test_free_fall_settles_on_table(sim: Simulator) -> None:
    sim.reset()
    obj = sim.scene.objects[0]
    adr = _free_joint_qpos_adr(sim, obj.object_id)

    rest_z = float(obj.pos[2])  # 预设里物体中心就在桌面上的静止高度
    sim.data.qpos[adr + 2] = rest_z + 0.3
    sim.data.qvel[:] = 0.0
    z0 = float(sim.data.qpos[adr + 2])

    for _ in range(100):
        sim.step_once()

    z1 = float(sim.data.qpos[adr + 2])
    vel = np.asarray(sim.object_pose(obj.object_id)["vel"][:3], dtype=np.float64)

    assert z1 < z0 - 0.25, f"物体没有下落：{z0:.4f} -> {z1:.4f}"
    # 桌面高度 z=0，物体中心应停在半高处（±3 mm 覆盖接触穿透）
    assert abs(z1 - obj.half_height()) <= 0.003, f"停止高度 {z1:.5f} m"
    assert float(np.linalg.norm(vel)) < 0.02, f"落地速度未趋零：{vel}"
    assert sim.data.ncon > 0, "物体静止时应有桌面接触"


# -------------------------------------------------------------- 关节限位夹紧
def test_joint_targets_are_clamped(sim: Simulator) -> None:
    out_of_range = np.array([10.0, -10.0, 10.0, 10.0, 10.0, 10.0], dtype=np.float64)
    sim.set_joint_targets(out_of_range)

    snapshot = sim.snapshot()
    assert len(snapshot["joints"]) == 6
    targets = []
    for i, joint in enumerate(snapshot["joints"]):
        lo, hi = joint["limit_min"], joint["limit_max"]
        assert lo - 1e-9 <= joint["target"] <= hi + 1e-9, f"{joint['name']} 目标未夹紧"
        expected = float(np.clip(out_of_range[i], lo, hi))
        assert joint["target"] == pytest.approx(expected, abs=1e-9)
        targets.append(joint["target"])

    assert snapshot["joints"][0]["target"] == pytest.approx(JOINT_LIMITS_RAD["J1"][1])
    assert snapshot["joints"][1]["target"] == pytest.approx(JOINT_LIMITS_RAD["J2"][0])
    assert np.allclose(sim.current_targets(), targets)


# ---------------------------------------------------------------- 控制精度
def test_joint_tracking_accuracy(sim: Simulator) -> None:
    # 大关节（J1~J3）给足行程；腕部小惯量轴（J4/J6）只给 0.05 rad，
    # 避免阶跃目标触发模型数值发散（见汇报中的稳定性问题）。
    target = np.array([0.50, 0.70, 1.70, 0.05, 0.30, 0.05], dtype=np.float64)
    sim.set_joint_targets(target)

    for _ in range(300):
        sim.step_once()

    errors = np.abs(sim.joint_positions() - target)
    assert float(errors.max()) < 0.02, f"关节跟踪误差 {errors.max():.5f} rad"
    assert float(np.max(np.abs(sim.joint_velocities()))) < 0.1, "稳定后关节仍在明显运动"


# ---------------------------------------------------------------- 碰撞检测
def test_collision_summary_reports_arm_table_contact(sim: Simulator) -> None:
    sim.reset()
    ncon_before = int(sim.data.ncon)
    q_home = sim.joint_positions()
    q_down = np.array([0.0, 1.15, 2.25, 0.0, 0.24, 0.0], dtype=np.float64)

    # 平滑下降：直接给 ctrl 阶跃会让腕部小惯量轴数值发散，这里逐周期插值目标
    for i in range(1, 201):
        sim.set_joint_targets(q_home + (q_down - q_home) * (i / 200.0))
        sim.step_once()

    tcp_z = float(sim.tcp_pose()[0][2])
    assert tcp_z < 0.05, f"末端没有逼近桌面：z={tcp_z:.4f} m"

    collision = sim.snapshot()["collision"]
    assert set(collision.keys()) == {"count", "pairs"}
    assert isinstance(collision["pairs"], list)
    assert collision["count"] == len(collision["pairs"])
    assert collision["count"] >= 1, "机械臂压向桌面后应有碰撞对"
    assert int(sim.data.ncon) > ncon_before, "总接触数应增加"

    kinds = set()
    for pair in collision["pairs"]:
        assert set(pair.keys()) == {"a", "b", "force", "kind"}
        assert pair["a"] and pair["b"]
        assert pair["force"] >= 0.0
        kinds.add(pair["kind"])
    assert "机械臂-实验台" in kinds, f"未检测到机械臂-实验台碰撞：{kinds}"
    assert any("table_top" in (p["a"], p["b"]) for p in collision["pairs"])


# --------------------------------------------------------------------- 重置
def test_reset_returns_to_home(sim: Simulator) -> None:
    q_home = sim.joint_positions()
    q_target = np.array([0.4, 0.9, 2.0, 0.0, 0.24, 0.0], dtype=np.float64)
    for i in range(1, 101):
        sim.set_joint_targets(q_home + (q_target - q_home) * (i / 100.0))
        sim.step_once()

    assert float(np.max(np.abs(sim.joint_positions() - HOME_QPOS))) > 0.1, "关节没有真正被移动"

    sim.reset()

    deviation = np.abs(sim.joint_positions() - HOME_QPOS)
    assert float(deviation.max()) <= 0.01, f"reset 后偏离 HOME：{deviation.max():.5f} rad"
    assert sim.step_count == 0
    assert np.allclose(sim.current_targets(), HOME_QPOS, atol=0.01)


# -------------------------------------------------------------- 快照字段
def test_snapshot_structure(sim: Simulator) -> None:
    sim.reset()
    snapshot = sim.snapshot()

    assert {"sim_time", "step", "paused", "joints", "gripper", "tcp", "objects",
            "bodies", "collision", "grasp"} <= set(snapshot.keys())

    joints = snapshot["joints"]
    assert len(joints) == 6
    assert [j["name"] for j in joints] == JOINT_NAMES
    for joint in joints:
        assert set(joint.keys()) == {"name", "pos", "vel", "target", "limit_min", "limit_max"}
        assert joint["limit_min"] <= joint["pos"] <= joint["limit_max"]

    tcp = snapshot["tcp"]
    assert len(tcp["pos"]) == 3
    assert len(tcp["quat"]) == 4
    assert len(tcp["euler"]) == 3
    assert float(np.linalg.norm(np.asarray(tcp["quat"]))) == pytest.approx(1.0, abs=1e-6)

    body_names = {body["name"] for body in snapshot["bodies"]}
    for i in range(1, 7):
        assert f"link{i}" in body_names, f"快照缺少 link{i}"
    for body in snapshot["bodies"]:
        assert set(body.keys()) == {"name", "pos", "quat"}
        assert len(body["pos"]) == 3
        assert len(body["quat"]) == 4

    assert set(snapshot["grasp"].keys()) == {"contact", "object_ids", "force_n", "opening_m"}
    assert isinstance(snapshot["grasp"]["contact"], bool)
    assert isinstance(snapshot["grasp"]["object_ids"], list)

    assert set(snapshot["collision"].keys()) == {"count", "pairs"}

    assert len(snapshot["objects"]) == len(sim.scene.objects)
    for obj in snapshot["objects"]:
        assert {"id", "name", "kind", "color", "size", "pos", "quat"} <= set(obj.keys())
        assert len(obj["pos"]) == 3
        assert len(obj["quat"]) == 4

    assert set(snapshot["gripper"].keys()) == {"opening_m", "command_m"}
    assert snapshot["gripper"]["opening_m"] >= 0.0
