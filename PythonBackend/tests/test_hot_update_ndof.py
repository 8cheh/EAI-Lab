"""Phase 2 单元测试：零重编译热更新、RLEnv push 加速、7-DOF 冗余运动学/规划、单次接触采样与调试快照。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.data.db import Database  # noqa: E402
from app.kinematics.kinematics import Kinematics  # noqa: E402
from app.lab import Laboratory  # noqa: E402
from app.learning.rl import RLEnv  # noqa: E402
from app.planning.planning import PlanningError, plan_cartesian, plan_joint  # noqa: E402
from app.robot.controller import RobotController  # noqa: E402
from app.simulation.assets_loader import load_robot_profile  # noqa: E402
from app.simulation.scene import build_preset  # noqa: E402
from app.simulation.simulator import HOME_QPOS, Simulator  # noqa: E402


# ------------------------------------------------ move_object 零重编译热更新
def test_lab_move_object_zero_recompile(tmp_path: Path) -> None:
    db = Database(tmp_path / "phase2.sqlite3")
    lab = Laboratory(scene_name="basic", realtime=False, start_engine=False, db=db)
    try:
        model_before = lab.engine.sim.model
        rev_before = lab.engine.scene_revision
        obj = lab.scene.objects[0]
        new_pos = [0.35, 0.08, obj.half_height()]

        scene_dict = lab.move_object(obj.object_id, new_pos)
        assert lab.engine.sim.model is model_before, "move_object 不应重建 MjModel"
        assert lab.engine.scene_revision == rev_before, "move_object 不应递增 scene_revision"

        pose = lab.engine.sim.object_pose(obj.object_id)
        assert pose is not None
        assert np.allclose(pose["pos"], new_pos, atol=1e-6)
        assert np.allclose(pose["vel"], 0.0, atol=1e-9)

        # 推进 50 步确认无穿模、静止在桌面上
        for _ in range(50):
            lab.engine.sim.step_once()
        pose_after = lab.engine.sim.object_pose(obj.object_id)
        assert pose_after is not None
        assert abs(float(pose_after["pos"][2]) - obj.half_height()) < 0.003
        assert float(np.linalg.norm(pose_after["vel"][:3])) < 0.02

        # scene 字典也同步更新
        matched = [o for o in scene_dict["objects"] if o["object_id"] == obj.object_id]
        assert len(matched) == 1
        assert np.allclose(matched[0]["pos"], new_pos, atol=1e-6)
    finally:
        lab.shutdown()
        db.close()


# -------------------------------------------- RLEnv("push") 20 次零重编译 reset
def test_rl_push_hot_reset_20x_zero_recompile() -> None:
    env = RLEnv(task="push", seed=42)
    model_id_0 = id(env.sim.model)
    obj_positions = []
    goal_positions = []

    t0 = time.perf_counter()
    for _ in range(20):
        obs = env.reset()
        assert obs.shape == (25,)
        assert np.isfinite(obs).all()
        assert id(env.sim.model) == model_id_0, "push reset 不应重编译 MjModel"
        obj_p = env._object_position()
        assert 0.019 <= float(obj_p[2]) <= 0.025
        obj_positions.append(tuple(np.round(obj_p[:2], 4)))
        goal_positions.append(tuple(np.round(env.goal[:2], 4)))
        # 推进 5 步确认物理有效且无穿模
        obs2, rew, done, _info = env.step(np.zeros(6))
        assert np.isfinite(obs2).all()
        assert np.isfinite(rew)
        assert 0.018 <= float(env._object_position()[2]) <= 0.030
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(set(obj_positions)) >= 15, "每次 reset 应随机重采样物体位置"
    assert len(set(goal_positions)) >= 15, "每次 reset 应随机重采样目标区"
    assert elapsed_ms < 2000.0, f"20 次热 reset 耗时异常: {elapsed_ms:.1f} ms"


# ------------------------------------------------ 7-DOF 冗余臂 FK/IK/规划/控制
def test_7dof_redundant_arm_fk_ik_planning_and_controller(tmp_path: Path) -> None:
    xml = """<mujoco model="redundant_7dof">
      <compiler angle="radian" autolimits="true"/>
      <worldbody>
        <body name="r_base" pos="0 0 0">
          <geom name="rb" type="cylinder" size="0.065 0.04" pos="0 0 0.04"/>
          <body name="r_l1" pos="0 0 0.12">
            <joint name="q1" type="hinge" axis="0 0 1" range="-2.9 2.9" armature="0.05" damping="1.5"/>
            <geom type="capsule" size="0.035 0.07" pos="0 0 0.07"/>
            <body name="r_l2" pos="0 0 0.14">
              <joint name="q2" type="hinge" axis="0 1 0" range="-2.0 2.0" armature="0.05" damping="1.5"/>
              <geom type="capsule" size="0.035 0.11" pos="0 0 0.11"/>
              <body name="r_l3" pos="0 0 0.22">
                <joint name="q3" type="hinge" axis="0 0 1" range="-2.9 2.9" armature="0.05" damping="1.5"/>
                <geom type="capsule" size="0.030 0.09" pos="0 0 0.09"/>
                <body name="r_l4" pos="0 0 0.18">
                  <joint name="q4" type="hinge" axis="0 1 0" range="-2.2 2.2" armature="0.05" damping="1.5"/>
                  <geom type="capsule" size="0.028 0.10" pos="0 0 0.10"/>
                  <body name="r_l5" pos="0 0 0.20">
                    <joint name="q5" type="hinge" axis="0 0 1" range="-2.9 2.9" armature="0.05" damping="1.2"/>
                    <geom type="capsule" size="0.024 0.06" pos="0 0 0.06"/>
                    <body name="r_l6" pos="0 0 0.12">
                      <joint name="q6" type="hinge" axis="0 1 0" range="-2.1 2.1" armature="0.05" damping="1.2"/>
                      <geom type="capsule" size="0.022 0.05" pos="0 0 0.05"/>
                      <body name="r_l7" pos="0 0 0.10">
                        <joint name="q7" type="hinge" axis="0 0 1" range="-2.9 2.9" armature="0.05" damping="1.2"/>
                        <geom type="cylinder" size="0.026 0.015" pos="0 0 0.015"/>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </worldbody>
    </mujoco>"""
    xml_path = tmp_path / "redundant_7dof.xml"
    xml_path.write_text(xml, encoding="utf-8")

    profile = load_robot_profile(str(xml_path))
    sim = Simulator(build_preset("pick_place"), profile=profile, realtime=False)
    kin = Kinematics(sim.model, profile=profile, binding=sim.binding)
    ctrl = RobotController(sim, kin, control_hz=100.0)

    assert sim.binding.dof == 7
    assert kin.dof == 7

    # FK -> IK 往返测试（带 7-DOF 零空间投影）
    q_ref = np.array([0.3, 0.65, -0.25, 1.15, 0.2, 0.55, -0.3], dtype=np.float64)
    fk_ref = kin.fk_full(q_ref)
    target_pos = np.array(fk_ref["pos"], dtype=np.float64)
    target_quat = np.array(fk_ref["quat"], dtype=np.float64)

    res = kin.ik(target_pos, target_quat=target_quat, q_seed=np.zeros(7))
    assert res.ok is True, res.message
    assert res.q.shape == (7,)
    assert res.pos_error_m < 2e-3
    assert res.rot_error_rad < 0.03
    assert kin.joint_limits_ok(res.q)

    # 7-DOF 关节规划 + tcp_path
    traj_j = plan_joint(np.zeros(7), res.q, kin=kin)
    assert traj_j.waypoints.shape[1] == 7
    assert 2 <= len(traj_j.tcp_path) <= 64
    summary_j = traj_j.to_summary()
    assert len(summary_j["tcp_path"]) == len(traj_j.tcp_path)

    # 7-DOF 笛卡尔规划 + 控制器执行
    pos_b = target_pos + np.array([0.0, 0.05, 0.03])
    traj_c = plan_cartesian(kin, res.q, pos_b, target_quat=target_quat)
    assert traj_c.waypoints.shape[1] == 7
    assert 2 <= len(traj_c.tcp_path) <= 64

    ctrl.execute_trajectory(traj_c)
    for _ in range(10):
        ctrl.tick()
        sim.step_once()
    snap = sim.snapshot()
    assert snap["dof"] == 7
    assert len(snap["joints"]) == 7


# ------------------------------------ 碰撞检查、动态刚体过滤与 debug.contacts
def test_snapshot_debug_dynamic_bodies_and_collision_check() -> None:
    sim = Simulator(build_preset("basic"), realtime=False)
    kin = Kinematics(sim.model, profile=sim.profile, binding=sim.binding)

    # 推进若干步让物体稳定落桌产生真实接触
    for _ in range(20):
        sim.step_once()

    snap_full = sim.snapshot(include_debug=True, dynamic_bodies_only=False)
    snap_dyn = sim.snapshot(include_debug=False, dynamic_bodies_only=True)

    assert "debug" in snap_full
    assert "debug" not in snap_dyn
    assert len(snap_full["debug"]["contacts"]) > 0
    first_c = snap_full["debug"]["contacts"][0]
    assert {"pos", "normal", "force_vec", "force", "dist", "geom1", "geom2"} <= set(first_c.keys())

    full_names = {b["name"] for b in snap_full["bodies"]}
    dyn_names = {b["name"] for b in snap_dyn["bodies"]}
    assert "table" in full_names and "table" not in dyn_names
    assert "base" in full_names and "base" not in dyn_names
    assert "link1" in dyn_names and "link6" in dyn_names

    # is_state_colliding 在安全位姿与压桌位姿上给出正确判定
    assert kin.is_state_colliding(HOME_QPOS) is False
    q_table_hit = np.array([0.0, 1.25, 2.35, 0.0, 0.24, 0.0], dtype=np.float64)
    assert kin.is_state_colliding(q_table_hit) is True

    # plan_cartesian 带碰撞检查应拒绝穿桌轨迹
    with pytest.raises(PlanningError) as excinfo:
        plan_cartesian(
            kin,
            HOME_QPOS,
            np.array([0.36, 0.0, -0.02]),
            check_collision_fn=kin.is_state_colliding,
        )
    assert excinfo.value.code in ("collision_detected", "cartesian_ik_failed")
