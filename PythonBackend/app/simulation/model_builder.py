"""基于 MuJoCo 4.0.1 MjSpec 的组合式场景编译器。

同时支持：
1. 内置 EAI-A6 六轴工业机械臂 + 平行两指夹爪 + 实验台（含标定动力学参数、
   夹爪软对称约束与原生 PBR 材质属性）；
2. 通过 ``RobotProfile`` 装配来自 ``SimulationModels/robots/`` 的外部 MJCF/URDF
   模型（任意自由度与夹爪配置）。

保留所有既有常量（``JOINT_NAMES``、``GRIPPER_JOINTS`` 等）与 ``build_mjcf()`` /
``robot_metadata()`` 函数签名以确保 100% 向后兼容。
"""
from __future__ import annotations

import math
from typing import Any

import mujoco

from .assets_loader import attach_robot_to_scene
from .math3d import euler_xyz_to_quat
from .robot_profile import (
    BASE_HEIGHT,
    DEFAULT_CAMERA_NAMES,
    EAI_A6_GRIPPER_JOINTS,
    EAI_A6_JOINT_ACC_LIMIT,
    EAI_A6_JOINT_LIMITS_RAD,
    EAI_A6_JOINT_NAMES,
    EAI_A6_JOINT_VEL_LIMIT,
    FINGER_CLOSED,
    FINGER_OPEN,
    FOREARM_LEN,
    GRASP_MAX_WIDTH,
    SHOULDER_Z,
    TCP_OFFSET,
    UPPER_ARM_LEN,
    WRIST_PITCH_LEN,
    WRIST_ROLL_LEN,
    RobotProfile,
    builtin_eai_a6_profile,
)
from .scene import (
    COLOR_RGB,
    CYLINDER_HEIGHT,
    TABLE_CENTER,
    TABLE_HALF,
    FixtureSpec,
    ObjectSpec,
    SceneSpec,
)

# ---------------------------------------------------------------- 向后兼容常量导出
JOINT_NAMES = list(EAI_A6_JOINT_NAMES)
GRIPPER_JOINTS = list(EAI_A6_GRIPPER_JOINTS)
JOINT_LIMITS_RAD: dict[str, tuple[float, float]] = dict(EAI_A6_JOINT_LIMITS_RAD)
JOINT_VEL_LIMIT: dict[str, float] = dict(EAI_A6_JOINT_VEL_LIMIT)
JOINT_ACC_LIMIT: dict[str, float] = dict(EAI_A6_JOINT_ACC_LIMIT)
CAMERA_NAMES = list(DEFAULT_CAMERA_NAMES)


def _rgba(rgb: tuple[int, int, int], alpha: float = 1.0) -> list[float]:
    return [rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0, float(alpha)]


def _geom_size3(st: tuple[float, ...]) -> list[float]:
    vals = [float(v) for v in st]
    while len(vals) < 3:
        vals.append(0.0)
    return vals[:3]


def _add_materials(spec: mujoco.MjSpec) -> None:
    """注册带 PBR 属性的实验室基础与物体材质。"""
    base_mats = [
        ("mat_arm", [0.82, 0.84, 0.86, 1.0], 0.72, 0.28, 0.55),
        ("mat_arm_dark", [0.28, 0.30, 0.33, 1.0], 0.45, 0.42, 0.40),
        ("mat_table", [0.80, 0.80, 0.82, 1.0], 0.05, 0.68, 0.20),
        ("mat_floor", [0.62, 0.63, 0.65, 1.0], 0.0, 0.82, 0.10),
        ("mat_finger", [0.20, 0.22, 0.25, 1.0], 0.15, 0.75, 0.25),
    ]
    for name, rgba, metallic, roughness, specular in base_mats:
        spec.add_material(
            name=name,
            rgba=rgba,
            metallic=metallic,
            roughness=roughness,
            specular=specular,
        )
    for color, rgb in COLOR_RGB.items():
        spec.add_material(
            name=f"mat_{color}",
            rgba=_rgba(rgb),
            metallic=0.05,
            roughness=0.52,
            specular=0.25,
        )


def _add_environment(spec: mujoco.MjSpec) -> None:
    """添加主灯光、地面、实验台与四条桌腿。"""
    spec.worldbody.add_light(
        name="room_light",
        pos=[0.6, 0.2, 2.0],
        dir=[-0.25, -0.1, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.55, 0.55, 0.55],
        ambient=[0.16, 0.16, 0.16],
        specular=[0.05, 0.05, 0.05],
        castshadow=True,
    )

    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[4.0, 4.0, 0.05],
        pos=[0.0, 0.0, -0.74],
        material="mat_floor",
        contype=4,
        conaffinity=13,
    )

    fx, fy, fz = TABLE_CENTER
    thx, thy, thz = TABLE_HALF
    table_body = spec.worldbody.add_body(name="table", pos=[fx, fy, fz])
    table_body.add_geom(
        name="table_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[thx, thy, thz],
        material="mat_table",
        contype=4,
        conaffinity=13,
    )

    leg_len = 0.70  # 桌面下沿 -0.04 到地面 -0.74
    for sx in (-1, 1):
        for sy in (-1, 1):
            leg = spec.worldbody.add_body(
                name=f"leg_{sx}_{sy}",
                pos=[fx + sx * (thx - 0.04), fy + sy * (thy - 0.04), -2.0 * thz],
            )
            leg.add_geom(
                name=f"leggeo_{sx}_{sy}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[0.018, leg_len / 2.0, 0.0],
                pos=[0.0, 0.0, -leg_len / 2.0],
                contype=0,
                conaffinity=0,
                material="mat_arm_dark",
            )


def _add_fixed_cameras(spec: mujoco.MjSpec) -> None:
    """添加固定实验室观测相机（top_cam / side_cam）。"""
    existing = {c.name for c in spec.cameras}
    if "top_cam" not in existing:
        spec.worldbody.add_camera(
            name="top_cam",
            pos=[0.34, 0.0, 1.05],
            quat=[1.0, 0.0, 0.0, 0.0],
            fovy=45.0,
        )
    if "side_cam" not in existing:
        q_side = euler_xyz_to_quat(0.999, 0.0, 0.0)
        spec.worldbody.add_camera(
            name="side_cam",
            pos=[0.34, -0.85, 0.55],
            quat=[float(v) for v in q_side],
            fovy=45.0,
        )


def _add_builtin_eai_a6(spec: mujoco.MjSpec) -> None:
    """用 MjSpec 构造标定后的内置 EAI-A6 六轴机械臂与对称两指夹爪。"""
    # 大关节 default：保证 J1/J2/J3 完整继承 armature/damping/frictionloss
    d_arm = spec.add_default("arm", spec.default)
    d_arm.joint.type = mujoco.mjtJoint.mjJNT_HINGE
    d_arm.joint.armature = 0.05
    d_arm.joint.damping = [1.6, 0.0, 0.0]
    d_arm.joint.frictionloss = 0.04
    d_arm.geom.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    d_arm.geom.material = "mat_arm"
    d_arm.geom.contype = 1
    d_arm.geom.conaffinity = 13
    d_arm.geom.density = 1150.0
    d_arm.actuator.set_to_position(kp=2200.0, kv=120.0)
    d_arm.actuator.forcerange = [-240.0, 240.0]

    # 腕部小惯量轴标定：armature=0.08 + kp=360, kv=18, damping=1.4 -> 临界过阻尼（零发散、快收敛）
    d_wrist = spec.add_default("wrist", spec.default)
    d_wrist.joint.type = mujoco.mjtJoint.mjJNT_HINGE
    d_wrist.joint.armature = 0.08
    d_wrist.joint.damping = [1.4, 0.0, 0.0]
    d_wrist.joint.frictionloss = 0.03
    d_wrist.geom.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    d_wrist.geom.material = "mat_arm"
    d_wrist.geom.contype = 1
    d_wrist.geom.conaffinity = 13
    d_wrist.geom.density = 1150.0
    d_wrist.actuator.set_to_position(kp=360.0, kv=18.0)
    d_wrist.actuator.forcerange = [-60.0, 60.0]

    # 两指平行夹爪
    d_grip = spec.add_default("grip", spec.default)
    d_grip.joint.type = mujoco.mjtJoint.mjJNT_SLIDE
    d_grip.joint.armature = 0.002
    d_grip.joint.damping = [2.0, 0.0, 0.0]
    d_grip.joint.frictionloss = 0.02
    d_grip.geom.type = mujoco.mjtGeom.mjGEOM_BOX
    d_grip.geom.material = "mat_finger"
    d_grip.geom.contype = 1
    d_grip.geom.conaffinity = 13
    d_grip.geom.density = 1100.0
    d_grip.geom.friction = [2.0, 0.05, 0.001]
    d_grip.actuator.set_to_position(kp=1200.0, kv=30.0)
    d_grip.actuator.forcerange = [-32.0, 32.0]

    # 底座（固定）
    base = spec.worldbody.add_body(name="base", pos=[0.0, 0.0, 0.0])
    base.add_geom(
        name="base_plate",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.095, 0.02, 0.0],
        pos=[0.0, 0.0, 0.02],
        material="mat_arm_dark",
        contype=1,
        conaffinity=13,
    )
    base.add_geom(
        name="base_body",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.072, 0.045, 0.0],
        pos=[0.0, 0.0, 0.085],
        material="mat_arm",
        contype=1,
        conaffinity=13,
    )

    # J1 回转
    link1 = base.add_body(name="link1", pos=[0.0, 0.0, BASE_HEIGHT])
    link1.add_joint(
        default=d_arm,
        name="J1",
        axis=[0.0, 0.0, 1.0],
        pos=[0.0, 0.0, 0.0],
        range=list(JOINT_LIMITS_RAD["J1"]),
    )
    link1.add_geom(
        default=d_arm,
        name="l1_turret",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.070, 0.035, 0.0],
        pos=[0.0, 0.0, 0.035],
        material="mat_arm",
    )
    link1.add_geom(
        default=d_arm,
        name="l1_bracket",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.045, 0.052, 0.048],
        pos=[0.0, 0.0, 0.108],
        material="mat_arm",
    )

    # J2 肩部俯仰
    link2 = link1.add_body(name="link2", pos=[0.0, 0.0, SHOULDER_Z])
    link2.add_joint(
        default=d_arm,
        name="J2",
        axis=[0.0, 1.0, 0.0],
        pos=[0.0, 0.0, 0.0],
        range=list(JOINT_LIMITS_RAD["J2"]),
    )
    link2.add_geom(
        default=d_arm,
        name="l2_upper",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=[0.045, UPPER_ARM_LEN / 2.0 - 0.05, 0.0],
        pos=[0.0, 0.0, UPPER_ARM_LEN / 2.0],
    )
    link2.add_geom(
        default=d_arm,
        name="l2_elbow",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.042, 0.0, 0.0],
        pos=[0.0, 0.0, UPPER_ARM_LEN],
        material="mat_arm_dark",
    )

    # J3 肘部俯仰
    link3 = link2.add_body(name="link3", pos=[0.0, 0.0, UPPER_ARM_LEN])
    link3.add_joint(
        default=d_arm,
        name="J3",
        axis=[0.0, 1.0, 0.0],
        pos=[0.0, 0.0, 0.0],
        range=list(JOINT_LIMITS_RAD["J3"]),
    )
    link3.add_geom(
        default=d_arm,
        name="l3_forearm",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=[0.036, FOREARM_LEN / 2.0 - 0.04, 0.0],
        pos=[0.0, 0.0, FOREARM_LEN / 2.0],
    )
    link3.add_geom(
        default=d_arm,
        name="l3_wristroll",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.027, 0.030, 0.0],
        pos=[0.0, 0.0, FOREARM_LEN],
        material="mat_arm_dark",
    )

    # J4 腕部回转
    link4 = link3.add_body(name="link4", pos=[0.0, 0.0, FOREARM_LEN])
    link4.add_joint(
        default=d_wrist,
        name="J4",
        axis=[0.0, 0.0, 1.0],
        pos=[0.0, 0.0, 0.0],
        range=list(JOINT_LIMITS_RAD["J4"]),
    )
    link4.add_geom(
        default=d_wrist,
        name="l4_roll",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.028, 0.030, 0.0],
        pos=[0.0, 0.0, WRIST_ROLL_LEN],
    )

    # J5 腕部俯仰
    link5 = link4.add_body(name="link5", pos=[0.0, 0.0, WRIST_ROLL_LEN])
    link5.add_joint(
        default=d_wrist,
        name="J5",
        axis=[0.0, 1.0, 0.0],
        pos=[0.0, 0.0, 0.0],
        range=list(JOINT_LIMITS_RAD["J5"]),
    )
    link5.add_geom(
        default=d_wrist,
        name="l5_wrist",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.030, 0.0, 0.0],
        pos=[0.0, 0.0, 0.0],
    )
    link5.add_geom(
        default=d_wrist,
        name="l5_neck",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.024, 0.030, 0.0],
        pos=[0.0, 0.0, WRIST_PITCH_LEN / 2.0],
        material="mat_arm_dark",
    )

    # J6 末端回转 + 夹爪
    link6 = link5.add_body(name="link6", pos=[0.0, 0.0, WRIST_PITCH_LEN])
    link6.add_joint(
        default=d_wrist,
        name="J6",
        axis=[0.0, 0.0, 1.0],
        pos=[0.0, 0.0, 0.0],
        range=list(JOINT_LIMITS_RAD["J6"]),
    )
    link6.add_geom(
        default=d_wrist,
        name="l6_flange",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.030, 0.012, 0.0],
        pos=[0.0, 0.0, 0.008],
        material="mat_arm_dark",
    )
    link6.add_geom(
        default=d_wrist,
        name="grip_palm",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.055, 0.020, 0.012],
        pos=[0.0, 0.0, 0.020],
        contype=1,
        conaffinity=13,
    )
    link6.add_site(
        name="tcp",
        pos=[0.0, 0.0, TCP_OFFSET],
        size=[0.007, 0.007, 0.007],
        rgba=[0.1, 0.9, 0.3, 0.9],
    )
    q_wrist = euler_xyz_to_quat(math.pi, 0.0, 0.0)
    link6.add_camera(
        name="wrist_cam",
        pos=[0.0, -0.062, 0.030],
        quat=[float(v) for v in q_wrist],
        fovy=52.0,
    )

    # 左/右手指
    finger_l = link6.add_body(name="finger_left", pos=[-0.035, 0.0, 0.032])
    finger_l.add_joint(
        default=d_grip,
        name="finger_left",
        axis=[1.0, 0.0, 0.0],
        pos=[0.0, 0.0, 0.0],
        range=[0.0, FINGER_CLOSED],
    )
    finger_l.add_geom(
        default=d_grip,
        name="fl_geo",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.006, 0.018, 0.030],
        pos=[0.0, 0.0, 0.030],
        mass=0.028,
    )

    finger_r = link6.add_body(name="finger_right", pos=[0.035, 0.0, 0.032])
    finger_r.add_joint(
        default=d_grip,
        name="finger_right",
        axis=[-1.0, 0.0, 0.0],
        pos=[0.0, 0.0, 0.0],
        range=[0.0, FINGER_CLOSED],
    )
    finger_r.add_geom(
        default=d_grip,
        name="fr_geo",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.006, 0.018, 0.030],
        pos=[0.0, 0.0, 0.030],
        mass=0.028,
    )

    # 相邻腕部连杆排除项
    ex = spec.add_exclude(name="exclude_link3_link5")
    ex.bodyname1 = "link3"
    ex.bodyname2 = "link5"

    # 两指软对称约束，防止单指偏磨偏斜，同时保留微偏心夹持柔顺度
    eq = spec.add_equality(name="eq_gripper_symmetry")
    eq.type = mujoco.mjtEq.mjEQ_JOINT
    eq.name1 = "finger_left"
    eq.name2 = "finger_right"
    eq.data[:5] = [0.0, 1.0, 0.0, 0.0, 0.0]
    eq.solref = [0.008, 1.0]
    eq.solimp = [0.90, 0.95, 0.001, 0.5, 2.0]

    # 执行器
    for idx, jname in enumerate(JOINT_NAMES, start=1):
        default_cls = d_arm if idx <= 3 else d_wrist
        act = spec.add_actuator(
            default=default_cls,
            name=f"aJ{idx}",
            target=jname,
            ctrlrange=list(JOINT_LIMITS_RAD[jname]),
        )
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT

    for aname, jname in (("aGripL", "finger_left"), ("aGripR", "finger_right")):
        act = spec.add_actuator(
            default=d_grip,
            name=aname,
            target=jname,
            ctrlrange=[0.0, FINGER_CLOSED],
        )
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT


def _add_fixtures(spec: mujoco.MjSpec, fixtures: list[FixtureSpec]) -> None:
    """将静态工装/障碍物编译为无关节固定刚体，参与机械臂与物体的真实碰撞。"""
    for fix in fixtures:
        gtype = (
            mujoco.mjtGeom.mjGEOM_CYLINDER
            if fix.kind == "cylinder"
            else mujoco.mjtGeom.mjGEOM_BOX
        )
        body = spec.worldbody.add_body(
            name=f"fixture_{fix.fixture_id}",
            pos=[float(fix.pos[0]), float(fix.pos[1]), float(fix.pos[2])],
            quat=[float(v) for v in fix.quat],
        )
        size = (
            [float(fix.size[0]), float(fix.size[1]), 0.0]
            if fix.kind == "cylinder"
            else [float(fix.size[0]), float(fix.size[1]), float(fix.size[2])]
        )
        geom_kwargs: dict[str, Any] = {
            "name": f"fixture_{fix.fixture_id}_geo",
            "type": gtype,
            "size": size,
            "contype": 4,
            "conaffinity": 13,
            "friction": [1.0, 0.01, 0.001],
            "solref": [0.004, 1.0],
            "solimp": [0.95, 0.99, 0.001, 0.5, 2.0],
        }
        if fix.rgba is not None:
            geom_kwargs["rgba"] = [float(v) for v in fix.rgba]
        elif fix.color in COLOR_RGB:
            geom_kwargs["material"] = f"mat_{fix.color}"
        else:
            geom_kwargs["material"] = "mat_arm_dark"
        body.add_geom(**geom_kwargs)


def _add_objects(spec: mujoco.MjSpec, objects: list[ObjectSpec]) -> None:
    geom_type_map = {
        "cube": mujoco.mjtGeom.mjGEOM_BOX,
        "stack_cube": mujoco.mjtGeom.mjGEOM_BOX,
        "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
        "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
    }
    for obj in objects:
        gtype = geom_type_map.get(obj.kind)
        if gtype is None:
            raise ValueError(f"未知物体类型: {obj.kind}")
        body = spec.worldbody.add_body(
            name=f"obj_{obj.object_id}",
            pos=[float(obj.pos[0]), float(obj.pos[1]), float(obj.pos[2])],
            quat=[float(v) for v in obj.quat],
        )
        body.add_freejoint(name=f"free_{obj.object_id}")
        body.add_geom(
            name=f"obj_{obj.object_id}",
            type=gtype,
            size=_geom_size3(obj.size_tuple()),
            material=f"mat_{obj.color}",
            mass=float(obj.mass_kg),
            contype=8,
            conaffinity=13,
            friction=[1.6, 0.02, 0.001],
            solref=[0.004, 1.0],
            solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
        )


def _add_zones(spec: mujoco.MjSpec, zones: list[Any]) -> None:
    for i, z in enumerate(zones):
        zbody = spec.worldbody.add_body(
            name=f"zone_{i}",
            pos=[float(z.pos[0]), float(z.pos[1]), 0.0015],
        )
        zcolor = getattr(z, "color", "green")
        rgb = COLOR_RGB.get(zcolor, COLOR_RGB["green"])
        zbody.add_geom(
            name=f"zone_{i}_geo",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[float(z.radius), 0.0015, 0.0],
            contype=0,
            conaffinity=0,
            rgba=_rgba(rgb, alpha=0.35),
            mass=0.0,
        )


def build_scene_spec(
    scene: SceneSpec,
    *,
    profile: RobotProfile | None = None,
    with_objects: bool = True,
    physics_dt: float = 0.002,
) -> mujoco.MjSpec:
    """使用 MuJoCo 4.0.1 MjSpec 组合式构建完整实验场景。"""
    prof = profile or builtin_eai_a6_profile()

    spec = mujoco.MjSpec()
    spec.modelname = "eai_lab"
    spec.compiler.degree = False
    spec.compiler.autolimits = True

    spec.option.timestep = float(physics_dt)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 12.0
    spec.option.gravity = [0.0, 0.0, -9.81]

    spec.visual.global_.offwidth = 640
    spec.visual.global_.offheight = 480
    spec.visual.global_.fovy = 45.0
    spec.visual.quality.shadowsize = 1024
    spec.visual.quality.offsamples = 2
    spec.visual.headlight.ambient = [0.38, 0.38, 0.38]
    spec.visual.headlight.diffuse = [0.55, 0.55, 0.55]
    spec.visual.headlight.specular = [0.08, 0.08, 0.08]
    spec.visual.map.znear = 0.01
    spec.visual.map.zfar = 4.0

    _add_materials(spec)
    _add_environment(spec)

    if prof.source_path is None:
        _add_builtin_eai_a6(spec)
    else:
        attach_robot_to_scene(spec, prof)

    _add_fixed_cameras(spec)
    if scene.fixtures:
        _add_fixtures(spec, scene.fixtures)
    if with_objects:
        _add_objects(spec, scene.objects)
    _add_zones(spec, scene.zones)
    return spec


def compile_scene(
    scene: SceneSpec,
    *,
    profile: RobotProfile | None = None,
    with_objects: bool = True,
    physics_dt: float = 0.002,
) -> mujoco.MjModel:
    """直接将 SceneSpec + RobotProfile 编译为 MjModel（同时支持外部网格资源）。"""
    spec = build_scene_spec(
        scene,
        profile=profile,
        with_objects=with_objects,
        physics_dt=physics_dt,
    )
    model = spec.compile()
    model.opt.timestep = float(physics_dt)
    return model


def build_mjcf(
    scene: SceneSpec,
    *,
    with_objects: bool = True,
    profile: RobotProfile | None = None,
    physics_dt: float = 0.002,
) -> str:
    """把 SceneSpec 编译为 MJCF XML 字符串（兼容既有调用方与测试）。"""
    return build_scene_spec(
        scene,
        profile=profile,
        with_objects=with_objects,
        physics_dt=physics_dt,
    ).to_xml()


def robot_metadata(
    profile: RobotProfile | None = None,
    model: mujoco.MjModel | None = None,
) -> dict[str, Any]:
    """给前端使用的机械臂几何/限制元数据（用于 3D 显示与参数面板）。"""
    prof = profile or builtin_eai_a6_profile()
    return prof.metadata(model)
