"""外部 MuJoCo MJCF / URDF / Menagerie 机器人资产加载与标准化装配器。

支持从 ``SimulationModels/robots/<name>/`` 发现并加载：
1. 带有 ``profile.json`` + ``.xml`` / ``.mjcf`` / ``.urdf`` 的标准机器人包；
2. 独立的 ``.xml`` / ``.mjcf`` / ``.urdf`` 文件（通过 ``mujoco.MjSpec.from_file`` 自动推断关节与末端）。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from .math3d import euler_xyz_to_quat
from .robot_profile import (
    DEFAULT_CAMERA_NAMES,
    GripperConfig,
    RobotProfile,
    builtin_eai_a6_profile,
)

# 仓库根目录：PythonBackend/app/simulation/assets_loader.py -> parents[3]
_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ROBOTS_DIR = _REPO_ROOT / "SimulationModels" / "robots"


def _find_model_file(robot_dir: Path, explicit_file: str | None = None) -> Path | None:
    if explicit_file:
        p = (robot_dir / explicit_file).resolve()
        if p.is_file():
            return p
    for pattern in ("robot.xml", "scene.xml", "*.mjcf", "*.xml", "*.urdf"):
        matches = sorted(robot_dir.glob(pattern))
        if matches:
            return matches[0]
    return None


def _profile_from_json(profile_path: Path) -> RobotProfile:
    raw = json.loads(profile_path.read_text(encoding="utf-8"))
    robot_dir = profile_path.parent
    model_file = _find_model_file(robot_dir, raw.get("model_file"))
    if model_file is None:
        raise FileNotFoundError(f"机器人目录 {robot_dir} 缺少 MJCF/URDF 模型文件")

    g_raw = raw.get("gripper") or {}
    gripper = GripperConfig(
        mode=g_raw.get("mode", "none"),
        joints=tuple(g_raw.get("joints", ())),
        actuators=tuple(g_raw.get("actuators", ())),
        travel_m=float(g_raw.get("travel_m", 0.028)),
        max_width_m=float(g_raw.get("max_width_m", 0.056)),
        inverted=bool(g_raw.get("inverted", True)),
        ctrl_open=float(g_raw.get("ctrl_open", 0.0)),
        ctrl_closed=float(g_raw.get("ctrl_closed", 0.028)),
        description=str(g_raw.get("description", "无夹爪" if g_raw.get("mode", "none") == "none" else "夹爪")),
    )

    arm_joints = tuple(raw["arm_joints"])
    arm_actuators = tuple(raw.get("arm_actuators") or [f"act_{j}" for j in arm_joints])
    home_qpos = tuple(float(v) for v in raw.get("home_qpos", [0.0] * len(arm_joints)))
    ik_seeds = tuple(tuple(float(v) for v in s) for s in raw.get("ik_seeds", ()))
    joint_limits = {
        k: (float(v[0]), float(v[1]))
        for k, v in (raw.get("joint_limits") or {}).items()
    }
    vel_limits = {k: float(v) for k, v in (raw.get("vel_limits") or {}).items()}
    acc_limits = {k: float(v) for k, v in (raw.get("acc_limits") or {}).items()}

    return RobotProfile(
        profile_id=str(raw.get("profile_id") or robot_dir.name),
        name=str(raw.get("name") or robot_dir.name),
        arm_joints=arm_joints,
        arm_actuators=arm_actuators,
        gripper=gripper,
        tcp_site=str(raw.get("tcp_site", "tcp")),
        home_qpos=home_qpos,
        joint_limits=joint_limits,
        vel_limits=vel_limits,
        acc_limits=acc_limits,
        ik_seeds=ik_seeds,
        base_body=str(raw.get("base_body", "base")),
        end_effector_body=str(raw.get("end_effector_body", "")),
        gripper_bodies=tuple(raw.get("gripper_bodies", ())),
        gripper_geoms=tuple(raw.get("gripper_geoms", ())),
        finger_geoms=tuple(raw.get("finger_geoms", ())),
        tcp_site_offset=tuple(float(v) for v in raw.get("tcp_site_offset", (0.0, 0.0, 0.05))),
        mount_pos=tuple(float(v) for v in raw.get("mount_pos", (0.0, 0.0, 0.0))),
        mount_quat=tuple(float(v) for v in raw.get("mount_quat", (1.0, 0.0, 0.0, 0.0))),
        cameras=tuple(raw.get("cameras", DEFAULT_CAMERA_NAMES)),
        source_path=str(model_file),
        attach_prefix=str(raw.get("attach_prefix", "")),
        geometry_meta=dict(raw.get("geometry_meta") or {}),
    )


def infer_profile_from_file(model_path: Path, profile_id: str | None = None) -> RobotProfile:
    """无 profile.json 时，通过 MjSpec 编译自动推断 MJCF / URDF 机器人配置。"""
    spec = mujoco.MjSpec.from_file(str(model_path))
    model = spec.compile()

    hinge_joints: list[str] = []
    slide_joints: list[str] = []
    joint_limits: dict[str, tuple[float, float]] = {}

    for jid in range(model.njnt):
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if not jname:
            continue
        jtype = int(model.jnt_type[jid])
        if bool(model.jnt_limited[jid]):
            joint_limits[jname] = (float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1]))
        if jtype == int(mujoco.mjtJoint.mjJNT_HINGE):
            hinge_joints.append(jname)
        elif jtype == int(mujoco.mjtJoint.mjJNT_SLIDE):
            slide_joints.append(jname)

    if not hinge_joints:
        raise ValueError(f"模型 {model_path} 中未检测到任何旋转关节（hinge）")

    # 匹配现有执行器；缺失时后续 load_robot_spec 会自动补齐
    jnt_to_act: dict[str, str] = {}
    for aid in range(model.nu):
        if int(model.actuator_trntype[aid]) == int(mujoco.mjtTrn.mjTRN_JOINT):
            jid = int(model.actuator_trnid[aid, 0])
            jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
            aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or f"act_{aid}"
            if jname and jname not in jnt_to_act:
                jnt_to_act[jname] = aname

    arm_actuators = tuple(jnt_to_act.get(j, f"act_{j}") for j in hinge_joints)

    # 推断底座和末端 body
    first_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, hinge_joints[0])
    last_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, hinge_joints[-1])
    first_bid = int(model.jnt_bodyid[first_jid])
    parent_bid = int(model.body_parentid[first_bid])
    base_bid = parent_bid if parent_bid > 0 else first_bid
    base_body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, base_bid) or "base"
    ee_bid = int(model.jnt_bodyid[last_jid])
    ee_body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, ee_bid) or base_body

    # 推断两指平行夹爪
    gripper = GripperConfig(mode="none", joints=(), actuators=(), travel_m=0.0, max_width_m=0.0, description="无夹爪")
    gripper_bodies: tuple[str, ...] = ()
    if len(slide_joints) >= 2:
        g_joints = tuple(slide_joints[:2])
        g_acts = tuple(jnt_to_act.get(j, f"act_{j}") for j in g_joints)
        lo, hi = joint_limits.get(g_joints[0], (0.0, 0.04))
        travel = max(0.01, abs(hi - lo))
        gripper = GripperConfig(
            mode="parallel_two_finger",
            joints=g_joints,
            actuators=g_acts,
            travel_m=travel,
            max_width_m=travel * 2.0,
            inverted=False,
            ctrl_open=hi,
            ctrl_closed=lo,
            description="两指平行夹爪（自动识别）",
        )
        gb: list[str] = []
        for gj in g_joints:
            gjid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, gj)
            if gjid >= 0:
                gbn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.jnt_bodyid[gjid]))
                if gbn:
                    gb.append(gbn)
        gripper_bodies = tuple(gb)

    # 选择默认安全 home（限位中点偏稳健）
    home = []
    for j in hinge_joints:
        lo, hi = joint_limits.get(j, (-math.pi, math.pi))
        mid = 0.5 * (lo + hi)
        home.append(0.0 if lo <= 0.0 <= hi else mid)

    pid = profile_id or model_path.stem
    return RobotProfile(
        profile_id=pid,
        name=f"{pid}（外部 {len(hinge_joints)} 轴模型）",
        arm_joints=tuple(hinge_joints),
        arm_actuators=arm_actuators,
        gripper=gripper,
        tcp_site="tcp",
        home_qpos=tuple(home),
        joint_limits=joint_limits,
        base_body=base_body,
        end_effector_body=ee_body,
        gripper_bodies=gripper_bodies,
        gripper_geoms=(),
        finger_geoms=(),
        source_path=str(model_path.resolve()),
    )


def discover_robots(models_dir: Path | None = None) -> list[dict[str, Any]]:
    """发现所有可用机器人配置（含内置 EAI-A6 与 SimulationModels/robots/*）。"""
    builtin = builtin_eai_a6_profile()
    entries: list[dict[str, Any]] = [{
        "profile_id": builtin.profile_id,
        "name": builtin.name,
        "dof": builtin.dof,
        "builtin": True,
        "source_path": None,
        "has_gripper": builtin.gripper.mode != "none",
    }]
    root = models_dir if models_dir is not None else DEFAULT_ROBOTS_DIR
    if not root.is_dir():
        return entries

    for child in sorted(root.iterdir()):
        try:
            if child.is_dir():
                prof_json = child / "profile.json"
                if prof_json.is_file():
                    prof = _profile_from_json(prof_json)
                else:
                    mf = _find_model_file(child)
                    if mf is None:
                        continue
                    prof = infer_profile_from_file(mf, profile_id=child.name)
            elif child.suffix.lower() in (".xml", ".mjcf", ".urdf"):
                prof = infer_profile_from_file(child, profile_id=child.stem)
            else:
                continue
        except Exception:
            continue

        entries.append({
            "profile_id": prof.profile_id,
            "name": prof.name,
            "dof": prof.dof,
            "builtin": False,
            "source_path": prof.source_path,
            "has_gripper": prof.gripper.mode != "none",
        })
    return entries


def load_robot_profile(profile_id_or_path: str, models_dir: Path | None = None) -> RobotProfile:
    """按 profile_id 或模型文件路径加载 RobotProfile。"""
    key = (profile_id_or_path or "").strip()
    if not key or key == "eai_a6":
        return builtin_eai_a6_profile()

    candidate = Path(key)
    if candidate.is_file():
        prof_json = candidate.parent / "profile.json"
        if candidate.name == "profile.json":
            return _profile_from_json(candidate)
        if prof_json.is_file():
            return _profile_from_json(prof_json)
        return infer_profile_from_file(candidate)

    root = models_dir if models_dir is not None else DEFAULT_ROBOTS_DIR
    sub = root / key
    if sub.is_dir():
        prof_json = sub / "profile.json"
        if prof_json.is_file():
            return _profile_from_json(prof_json)
        mf = _find_model_file(sub)
        if mf is not None:
            return infer_profile_from_file(mf, profile_id=key)

    for ext in (".xml", ".mjcf", ".urdf"):
        f = root / f"{key}{ext}"
        if f.is_file():
            return infer_profile_from_file(f, profile_id=key)

    raise FileNotFoundError(f"未找到机器人配置或模型文件: {profile_id_or_path}")


def _find_body_recursive(body: Any, name: str) -> Any | None:
    if getattr(body, "name", "") == name:
        return body
    for child in body.bodies:
        found = _find_body_recursive(child, name)
        if found is not None:
            return found
    return None


def _all_bodies(worldbody: Any) -> list[Any]:
    out: list[Any] = []
    stack = list(worldbody.bodies)
    while stack:
        b = stack.pop(0)
        out.append(b)
        stack.extend(b.bodies)
    return out


def load_robot_spec(profile: RobotProfile) -> mujoco.MjSpec:
    """加载外部 MJCF/URDF 为标准化 MjSpec（自动补齐缺失的执行器、TCP site 与腕部相机）。"""
    if not profile.source_path:
        raise ValueError("内置机器人无需通过 load_robot_spec 加载外部文件")

    spec = mujoco.MjSpec.from_file(profile.source_path)

    # 移除外部文件自带的地面平面，避免与实验室地面冲突
    for g in list(spec.worldbody.geoms):
        if g.name == "floor" or g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            spec.delete(g)

    # 检查并补齐机械臂与夹爪执行器（兼容无 actuator 的纯 URDF）
    existing_act_names = {a.name for a in spec.actuators}
    existing_act_targets = {a.target for a in spec.actuators if a.target}
    for jname, aname in zip(profile.arm_joints, profile.arm_actuators):
        if aname not in existing_act_names and jname not in existing_act_targets:
            act = spec.add_actuator(name=aname, target=jname)
            act.trntype = mujoco.mjtTrn.mjTRN_JOINT
            act.set_to_position(kp=600.0, kv=40.0)
            act.forcerange = [-120.0, 120.0]
            if jname in profile.joint_limits:
                act.ctrlrange = list(profile.joint_limits[jname])
            existing_act_names.add(aname)
            existing_act_targets.add(jname)

    for jname, aname in zip(profile.gripper.joints, profile.gripper.actuators):
        if aname not in existing_act_names and jname not in existing_act_targets:
            act = spec.add_actuator(name=aname, target=jname)
            act.trntype = mujoco.mjtTrn.mjTRN_JOINT
            act.set_to_position(kp=800.0, kv=25.0)
            act.forcerange = [-32.0, 32.0]
            act.ctrlrange = [0.0, profile.gripper.travel_m]
            existing_act_names.add(aname)
            existing_act_targets.add(jname)

    # 定位末端 body
    ee_body = None
    if profile.end_effector_body:
        ee_body = _find_body_recursive(spec.worldbody, profile.end_effector_body)
    if ee_body is None:
        all_b = _all_bodies(spec.worldbody)
        if all_b:
            ee_body = all_b[-1]

    # 自动补齐 TCP site
    existing_sites = {s.name for s in spec.sites}
    if profile.tcp_site not in existing_sites and ee_body is not None:
        ee_body.add_site(
            name=profile.tcp_site,
            pos=list(profile.tcp_site_offset),
            size=[0.007, 0.007, 0.007],
            rgba=[0.1, 0.9, 0.3, 0.9],
        )

    # 自动补齐 wrist_cam
    existing_cams = {c.name for c in spec.cameras}
    if "wrist_cam" not in existing_cams and ee_body is not None:
        q_wrist = euler_xyz_to_quat(math.pi, 0.0, 0.0)
        ee_body.add_camera(
            name="wrist_cam",
            pos=[0.0, -0.062, 0.030],
            quat=[float(v) for v in q_wrist],
            fovy=52.0,
        )

    return spec


def attach_robot_to_scene(parent_spec: mujoco.MjSpec, profile: RobotProfile) -> None:
    """将外部机器人 MjSpec 挂载到实验台工作区坐标系下。"""
    robot_spec = load_robot_spec(profile)
    mount = parent_spec.worldbody.add_frame(
        name="robot_mount",
        pos=list(profile.mount_pos),
        quat=list(profile.mount_quat),
    )
    parent_spec.attach(robot_spec, prefix=profile.attach_prefix, suffix="", frame=mount)
