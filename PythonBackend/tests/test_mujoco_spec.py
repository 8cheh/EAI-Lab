"""Phase 1 单元测试：math3d、RobotProfile、MjSpec 装配、动力学标定与 physics_dt 同步。"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.simulation.assets_loader import infer_profile_from_file, load_robot_profile  # noqa: E402
from app.simulation.math3d import (  # noqa: E402
    euler_xyz_to_mat,
    euler_xyz_to_quat,
    mat_to_euler_xyz,
    mat_to_quat,
    quat_conj,
    quat_error_rotvec,
    quat_mul,
    quat_normalize,
    quat_slerp,
    quat_to_euler_xyz,
    quat_to_mat,
    quat_to_rotvec,
    rotvec_to_quat,
)
from app.simulation.model_builder import build_mjcf, build_scene_spec, compile_scene  # noqa: E402
from app.simulation.robot_profile import (  # noqa: E402
    GripperConfig,
    RobotBinding,
    builtin_eai_a6_profile,
)
from app.simulation.scene import build_preset  # noqa: E402
from app.simulation.simulator import HOME_QPOS, Simulator  # noqa: E402


# ------------------------------------------------------------------ math3d
def test_math3d_roundtrip_and_mujoco_equivalence() -> None:
    rng = np.random.default_rng(2026)
    for _ in range(100):
        roll = float(rng.uniform(-math.pi, math.pi))
        pitch = float(rng.uniform(-math.pi * 0.45, math.pi * 0.45))
        yaw = float(rng.uniform(-math.pi, math.pi))

        q = euler_xyz_to_quat(roll, pitch, yaw)
        assert np.linalg.norm(q) == pytest.approx(1.0, abs=1e-12)

        r2, p2, y2 = quat_to_euler_xyz(q)
        assert r2 == pytest.approx(roll, abs=1e-9)
        assert p2 == pytest.approx(pitch, abs=1e-9)
        assert y2 == pytest.approx(yaw, abs=1e-9)

        mat = quat_to_mat(q)
        assert np.allclose(mat.T @ mat, np.eye(3), atol=1e-11)
        assert np.linalg.det(mat) == pytest.approx(1.0, abs=1e-11)

        q_from_mat = mat_to_quat(mat)
        q_mj = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(q_mj, mat.flatten())
        # q 与 -q 表示同一旋转，点积绝对值应为 1
        assert abs(float(np.dot(q_from_mat, q_mj))) == pytest.approx(1.0, abs=1e-11)
        assert abs(float(np.dot(q_from_mat, q))) == pytest.approx(1.0, abs=1e-11)

        mat_e = euler_xyz_to_mat(roll, pitch, yaw)
        assert np.allclose(mat_e, mat, atol=1e-11)
        assert np.allclose(mat_to_euler_xyz(mat_e), (roll, pitch, yaw), atol=1e-9)

        # rotvec 互逆性
        rv = quat_to_rotvec(q)
        q_rv = rotvec_to_quat(rv)
        assert abs(float(np.dot(q_rv, q))) == pytest.approx(1.0, abs=1e-11)

        # 乘法共轭与误差向量
        ident = quat_mul(q, quat_conj(q))
        assert np.allclose(ident, [1.0, 0.0, 0.0, 0.0], atol=1e-11)
        assert np.linalg.norm(quat_error_rotvec(q, q)) < 1e-11

    # SLERP 中点与端点检验
    qa = euler_xyz_to_quat(0.0, 0.0, 0.0)
    qb = euler_xyz_to_quat(0.0, 0.0, math.pi / 2.0)
    qmid = quat_slerp(qa, qb, 0.5)
    assert quat_to_euler_xyz(qmid)[2] == pytest.approx(math.pi / 4.0, abs=1e-9)
    assert np.allclose(quat_normalize([0.0, 0.0, 0.0, 0.0]), [1.0, 0.0, 0.0, 0.0])


# ------------------------------------------------------- 腕部全关节大阶跃稳定性
@pytest.mark.parametrize(
    "wrist_target",
    [
        (1.5, -1.5, 1.5),
        (-1.5, 1.5, -1.5),
        (1.5, 1.5, -1.5),
    ],
)
def test_wrist_large_step_stability(wrist_target: tuple[float, float, float]) -> None:
    sim = Simulator(build_preset("basic"), realtime=False)
    target = HOME_QPOS.copy()
    target[3:] = wrist_target
    sim.set_joint_targets(target)

    for _ in range(250):
        sim.step_once()
        pos = sim.joint_positions()
        vel = sim.joint_velocities()
        assert np.all(np.isfinite(pos)), "关节位置出现非有限值"
        assert np.all(np.isfinite(vel)), "关节速度出现非有限值"
        assert float(np.max(np.abs(vel))) < 40.0, f"腕部速度异常飙升: {vel}"

    err = np.abs(sim.joint_positions() - target)
    assert float(err.max()) < 0.02, f"大阶跃稳态误差超标: {err}"
    assert float(np.max(np.abs(sim.joint_velocities()))) < 0.05


# ------------------------------------------------------- physics_dt 真实同步
@pytest.mark.parametrize("physics_dt,expected_dec", [(0.001, 10), (0.002, 5), (0.004, 2)])
def test_custom_physics_dt_applied_to_model(physics_dt: float, expected_dec: int) -> None:
    sim = Simulator(build_preset("basic"), control_hz=100.0, physics_dt=physics_dt, realtime=False)
    assert sim.model.opt.timestep == pytest.approx(physics_dt, abs=1e-12)
    assert sim.decimation == expected_dec

    sim.step_once()
    assert sim.data.time == pytest.approx(physics_dt * expected_dec, abs=1e-9)


# --------------------------------------------- MjSpec PBR 材质与夹爪对称约束
def test_mjspec_pbr_materials_and_gripper_symmetry() -> None:
    scene = build_preset("basic")
    model = compile_scene(scene)
    mat_arm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "mat_arm")
    assert mat_arm_id >= 0
    assert float(model.mat_metallic[mat_arm_id]) > 0.5
    assert 0.0 < float(model.mat_roughness[mat_arm_id]) < 0.6

    # 校验两指软对称约束存在
    eq_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "eq_gripper_symmetry")
    assert eq_id >= 0

    # XML 兼容导出可正常编译
    xml = build_mjcf(scene)
    model2 = mujoco.MjModel.from_xml_string(xml)
    assert model2.njnt == model.njnt
    assert model2.nu == model.nu


# -------------------------------------------- RobotProfile / Binding / Assets
def test_robot_binding_semantic_roles_and_gripper_modes() -> None:
    scene = build_preset("basic")
    profile = builtin_eai_a6_profile()
    model = compile_scene(scene, profile=profile)
    binding = RobotBinding.bind(model, profile, [o.object_id for o in scene.objects])

    assert binding.dof == 6
    assert binding.tcp_site_id >= 0
    assert {"wrist_cam", "top_cam", "side_cam"} <= set(binding.camera_ids.keys())

    # 语义角色准确性（零硬编码前缀）
    base_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "base_plate")
    l2_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "l2_upper")
    fl_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fl_geo")
    palm_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "grip_palm")
    table_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
    floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    obj_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"obj_{scene.objects[0].object_id}")

    assert binding.geom_roles[base_gid] == "robot_base"
    assert binding.geom_roles[l2_gid] == "robot_arm"
    assert binding.geom_roles[fl_gid] == "robot_gripper"
    assert binding.geom_roles[palm_gid] == "robot_gripper"
    assert binding.geom_roles[table_gid] == "table"
    assert binding.geom_roles[floor_gid] == "floor"
    assert binding.geom_roles[obj_gid] == "object"
    assert binding.geom_object_id[obj_gid] == scene.objects[0].object_id
    assert fl_gid in binding.finger_geom_ids
    assert palm_gid not in binding.finger_geom_ids

    # 夹爪策略：非反转两指（如 Panda）与单肌腱
    panda_grip = GripperConfig(
        mode="parallel_two_finger",
        joints=("f1", "f2"),
        actuators=("a1", "a2"),
        travel_m=0.04,
        max_width_m=0.08,
        inverted=False,
    )
    assert panda_grip.opening_to_ctrl(0.08) == pytest.approx([0.04, 0.04])
    assert panda_grip.opening_to_ctrl(0.0) == pytest.approx([0.0, 0.0])
    assert panda_grip.joint_pos_to_opening([0.03, 0.03]) == pytest.approx(0.06)

    tendon_grip = GripperConfig(
        mode="tendon_single",
        joints=("g1",),
        actuators=("ag",),
        max_width_m=0.10,
        ctrl_open=255.0,
        ctrl_closed=0.0,
    )
    assert tendon_grip.opening_to_ctrl(0.05) == pytest.approx([127.5])
    assert tendon_grip.ctrl_to_opening([255.0]) == pytest.approx(0.10)


def test_external_mjcf_auto_inference_and_scene_attach(tmp_path: Path) -> None:
    """外部简易 7-DOF MJCF 无执行器/无 TCP site 时应能自动推断、补齐并装配到实验台。"""
    xml = """<mujoco model="mini_7dof">
      <compiler angle="radian" autolimits="true"/>
      <worldbody>
        <body name="r_base" pos="0 0 0">
          <geom name="rb" type="cylinder" size="0.06 0.04" pos="0 0 0.04"/>
          <body name="r_l1" pos="0 0 0.10">
            <joint name="j1" type="hinge" axis="0 0 1" range="-2.8 2.8"/>
            <geom type="capsule" size="0.03 0.06" pos="0 0 0.06"/>
            <body name="r_l2" pos="0 0 0.12">
              <joint name="j2" type="hinge" axis="0 1 0" range="-2.0 2.0"/>
              <geom type="capsule" size="0.03 0.09" pos="0 0 0.09"/>
              <body name="r_l3" pos="0 0 0.18">
                <joint name="j3" type="hinge" axis="0 0 1" range="-2.8 2.8"/>
                <geom type="capsule" size="0.025 0.08" pos="0 0 0.08"/>
                <body name="r_l4" pos="0 0 0.16">
                  <joint name="j4" type="hinge" axis="0 1 0" range="-2.2 2.2"/>
                  <geom type="capsule" size="0.025 0.08" pos="0 0 0.08"/>
                  <body name="r_l5" pos="0 0 0.16">
                    <joint name="j5" type="hinge" axis="0 0 1" range="-2.8 2.8"/>
                    <geom type="capsule" size="0.02 0.05" pos="0 0 0.05"/>
                    <body name="r_l6" pos="0 0 0.10">
                      <joint name="j6" type="hinge" axis="0 1 0" range="-2.0 2.0"/>
                      <geom type="capsule" size="0.02 0.04" pos="0 0 0.04"/>
                      <body name="r_l7" pos="0 0 0.08">
                        <joint name="j7" type="hinge" axis="0 0 1" range="-2.8 2.8"/>
                        <geom type="cylinder" size="0.025 0.015" pos="0 0 0.015"/>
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
    xml_path = tmp_path / "mini_7dof.xml"
    xml_path.write_text(xml, encoding="utf-8")

    prof = infer_profile_from_file(xml_path)
    assert prof.dof == 7
    assert list(prof.arm_joints) == ["j1", "j2", "j3", "j4", "j5", "j6", "j7"]
    assert prof.end_effector_body == "r_l7"

    # 通过 load_robot_profile 直接加载文件路径并编译完整场景
    loaded = load_robot_profile(str(xml_path))
    scene = build_preset("pick_place")
    model = compile_scene(scene, profile=loaded)
    binding = RobotBinding.bind(model, loaded, [o.object_id for o in scene.objects])
    assert binding.dof == 7
    assert binding.tcp_site_id >= 0
    assert {"wrist_cam", "top_cam", "side_cam"} <= set(binding.camera_ids.keys())
    assert model.nu == 7
