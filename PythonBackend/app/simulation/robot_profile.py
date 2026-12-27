"""机器人静态配置（RobotProfile）与编译后绑定索引（RobotBinding）。

通过声明式配置描述机械臂自由度、关节限位、夹爪策略、TCP site、相机与语义角色，
使仿真器、运动学、规划器、控制器和碰撞/抓取检测彻底摆脱对单臂硬编码常量的依赖。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import mujoco
import numpy as np

from .scene import TABLE_CENTER, TABLE_HALF

SemanticRole = Literal[
    "robot_base",
    "robot_arm",
    "robot_gripper",
    "table",
    "floor",
    "obstacle",
    "object",
    "zone",
    "decor",
]
GripperMode = Literal["parallel_two_finger", "tendon_single", "none"]

# ---------------------------------------------------------------- 内置 EAI-A6 几何与参数常量
EAI_A6_JOINT_NAMES: tuple[str, ...] = ("J1", "J2", "J3", "J4", "J5", "J6")
EAI_A6_ACTUATOR_NAMES: tuple[str, ...] = ("aJ1", "aJ2", "aJ3", "aJ4", "aJ5", "aJ6")
EAI_A6_GRIPPER_JOINTS: tuple[str, ...] = ("finger_left", "finger_right")
EAI_A6_GRIPPER_ACTUATORS: tuple[str, ...] = ("aGripL", "aGripR")

EAI_A6_JOINT_LIMITS_RAD: dict[str, tuple[float, float]] = {
    "J1": (math.radians(-170.0), math.radians(170.0)),
    "J2": (math.radians(-160.0), math.radians(85.0)),
    "J3": (math.radians(-150.0), math.radians(150.0)),
    "J4": (math.radians(-180.0), math.radians(180.0)),
    "J5": (math.radians(-120.0), math.radians(120.0)),
    "J6": (math.radians(-180.0), math.radians(180.0)),
}

EAI_A6_JOINT_VEL_LIMIT: dict[str, float] = {
    "J1": 2.0, "J2": 2.0, "J3": 2.2, "J4": 3.0, "J5": 3.0, "J6": 3.2,
}
EAI_A6_JOINT_ACC_LIMIT: dict[str, float] = {
    "J1": 6.0, "J2": 6.0, "J3": 6.0, "J4": 9.0, "J5": 9.0, "J6": 9.0,
}

EAI_A6_HOME_QPOS: tuple[float, ...] = (0.0, 0.90, 2.00, 0.0, 0.24, 0.0)
EAI_A6_IK_SEEDS: tuple[tuple[float, ...], ...] = (
    (0.0, 0.90, 2.00, 0.0, 0.24, 0.0),
    (0.0, 0.70, 1.70, 0.0, 0.60, 0.0),
    (0.0, 1.10, 2.20, 0.0, 0.10, 0.0),
    (0.5, 0.85, 1.90, 0.0, 0.40, 0.4),
    (-0.5, 0.85, 1.90, 0.0, 0.40, -0.4),
    (0.0, 0.30, 1.10, 0.0, 1.20, 0.0),
)

# 几何尺寸（米）
SHOULDER_Z = 0.145
UPPER_ARM_LEN = 0.360
FOREARM_LEN = 0.280
WRIST_ROLL_LEN = 0.060
WRIST_PITCH_LEN = 0.055
TCP_OFFSET = 0.055
BASE_HEIGHT = 0.130

FINGER_OPEN = 0.0
FINGER_CLOSED = 0.028
GRASP_MAX_WIDTH = 0.056
DEFAULT_CAMERA_NAMES: tuple[str, ...] = ("wrist_cam", "top_cam", "side_cam")


@dataclass(frozen=True)
class GripperConfig:
    """夹爪控制与状态映射配置。

    - ``parallel_two_finger``: 两根对称滑轨指（如 EAI-A6 或 Panda）。
      ``inverted=True`` 表示关节坐标 0 为张开、``travel_m`` 为闭合（EAI-A6 约定）；
      ``inverted=False`` 表示关节坐标 0 为闭合、``travel_m`` 为张开（Panda 约定）。
    - ``tendon_single``: 单执行器控制（如肌腱或单自由度夹爪），ctrl 范围为 ``[ctrl_closed, ctrl_open]``。
    - ``none``: 无夹爪。
    """

    mode: GripperMode = "parallel_two_finger"
    joints: tuple[str, ...] = EAI_A6_GRIPPER_JOINTS
    actuators: tuple[str, ...] = EAI_A6_GRIPPER_ACTUATORS
    travel_m: float = FINGER_CLOSED
    max_width_m: float = GRASP_MAX_WIDTH
    inverted: bool = True
    ctrl_open: float = 0.0
    ctrl_closed: float = FINGER_CLOSED
    description: str = "两指平行夹爪"

    def opening_to_ctrl(self, opening_m: float) -> list[float]:
        """总开口（米） -> 各夹爪执行器控制值。"""
        if self.mode == "none" or not self.actuators:
            return []
        clamped = max(0.0, min(float(opening_m), self.max_width_m))
        if self.mode == "parallel_two_finger":
            half = clamped * 0.5
            q_val = (self.travel_m - half) if self.inverted else half
            q_val = max(0.0, min(self.travel_m, q_val))
            return [q_val for _ in self.actuators]
        # tendon_single: 线性映射到 [ctrl_closed, ctrl_open]
        ratio = clamped / max(self.max_width_m, 1e-9)
        ctrl = self.ctrl_closed + (self.ctrl_open - self.ctrl_closed) * ratio
        return [ctrl for _ in self.actuators]

    def joint_pos_to_opening(self, q_vals: Sequence[float]) -> float:
        """物理关节坐标 -> 两指总开口（米）。"""
        if self.mode == "none" or not q_vals:
            return 0.0
        q_mean = float(np.mean(q_vals))
        if self.mode == "parallel_two_finger":
            half = (self.travel_m - q_mean) if self.inverted else q_mean
            return max(0.0, half * 2.0)
        denom = self.ctrl_open - self.ctrl_closed
        if abs(denom) < 1e-9:
            return 0.0
        ratio = (q_mean - self.ctrl_closed) / denom
        return max(0.0, min(self.max_width_m, ratio * self.max_width_m))

    def ctrl_to_opening(self, ctrl_vals: Sequence[float]) -> float:
        """执行器目标值 -> 目标总开口（米）。"""
        if self.mode == "none" or not ctrl_vals:
            return 0.0
        c_mean = float(np.mean(ctrl_vals))
        if self.mode == "parallel_two_finger":
            half = (self.travel_m - c_mean) if self.inverted else c_mean
            return max(0.0, half * 2.0)
        denom = self.ctrl_open - self.ctrl_closed
        if abs(denom) < 1e-9:
            return 0.0
        ratio = (c_mean - self.ctrl_closed) / denom
        return max(0.0, min(self.max_width_m, ratio * self.max_width_m))

    def home_joint_pos(self) -> float:
        """默认张开态关节位置。"""
        if self.mode == "parallel_two_finger":
            return 0.0 if self.inverted else self.travel_m
        return self.ctrl_open


@dataclass(frozen=True)
class RobotProfile:
    """不可变机器人配置描述。"""

    profile_id: str
    name: str
    arm_joints: tuple[str, ...]
    arm_actuators: tuple[str, ...]
    gripper: GripperConfig = field(default_factory=GripperConfig)
    tcp_site: str = "tcp"
    home_qpos: tuple[float, ...] = ()
    joint_limits: dict[str, tuple[float, float]] = field(default_factory=dict)
    vel_limits: dict[str, float] = field(default_factory=dict)
    acc_limits: dict[str, float] = field(default_factory=dict)
    ik_seeds: tuple[tuple[float, ...], ...] = ()
    base_body: str = "base"
    end_effector_body: str = "link6"
    gripper_bodies: tuple[str, ...] = ("finger_left", "finger_right")
    gripper_geoms: tuple[str, ...] = ("grip_palm", "fl_geo", "fr_geo")
    finger_geoms: tuple[str, ...] = ("fl_geo", "fr_geo")
    tcp_site_offset: tuple[float, float, float] = (0.0, 0.0, TCP_OFFSET)
    mount_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mount_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    cameras: tuple[str, ...] = DEFAULT_CAMERA_NAMES
    source_path: str | None = None
    attach_prefix: str = ""
    geometry_meta: dict[str, Any] = field(default_factory=dict)

    @property
    def dof(self) -> int:
        return len(self.arm_joints)

    def default_home_qpos(self) -> np.ndarray:
        if len(self.home_qpos) == self.dof:
            return np.asarray(self.home_qpos, dtype=np.float64)
        return np.zeros(self.dof, dtype=np.float64)

    def metadata(self, model: mujoco.MjModel | None = None) -> dict[str, Any]:
        """导出与既有 ``robot_metadata()`` 兼容的机器人元数据。"""
        joints_meta: list[dict[str, Any]] = []
        for n in self.arm_joints:
            lo, hi = self.joint_limits.get(n, (-math.pi, math.pi))
            if model is not None:
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
                if jid >= 0 and bool(model.jnt_limited[jid]):
                    lo = float(model.jnt_range[jid, 0])
                    hi = float(model.jnt_range[jid, 1])
            joints_meta.append({
                "name": n,
                "min_rad": round(float(lo), 6),
                "max_rad": round(float(hi), 6),
                "max_vel": float(self.vel_limits.get(n, 2.0)),
            })

        cameras = list(self.cameras)
        if model is not None and model.ncam > 0:
            discovered = [
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, cid) or f"cam{cid}"
                for cid in range(model.ncam)
            ]
            if discovered:
                cameras = discovered

        geometry = dict(self.geometry_meta)
        if "max_reach_m" not in geometry:
            geometry["max_reach_m"] = round(self._estimate_max_reach(model), 4)

        return {
            "profile_id": self.profile_id,
            "name": self.name,
            "dof": self.dof,
            "joints": joints_meta,
            "gripper": {
                "mode": self.gripper.mode,
                "joints": list(self.gripper.joints),
                "travel_m": self.gripper.travel_m,
                "max_width_m": self.gripper.max_width_m,
                "type": self.gripper.description,
            },
            "geometry": geometry,
            "cameras": cameras,
            "table": {"center": list(TABLE_CENTER), "half": list(TABLE_HALF)},
        }

    def _estimate_max_reach(self, model: mujoco.MjModel | None) -> float:
        if model is None:
            return 0.95
        total = 0.0
        seen: set[int] = set()
        for jname in self.arm_joints:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                continue
            bid = int(model.jnt_bodyid[jid])
            if bid not in seen:
                seen.add(bid)
                total += float(np.linalg.norm(model.body_pos[bid]))
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, self.tcp_site)
        if sid >= 0:
            total += float(np.linalg.norm(model.site_pos[sid]))
        return max(0.3, total)


def builtin_eai_a6_profile() -> RobotProfile:
    """内置 EAI-A6 六轴工业机械臂配置。"""
    max_reach = round(
        BASE_HEIGHT + SHOULDER_Z + UPPER_ARM_LEN + FOREARM_LEN
        + WRIST_ROLL_LEN + WRIST_PITCH_LEN + TCP_OFFSET,
        4,
    )
    return RobotProfile(
        profile_id="eai_a6",
        name="EAI-A6（自建六轴工业机械臂）",
        arm_joints=EAI_A6_JOINT_NAMES,
        arm_actuators=EAI_A6_ACTUATOR_NAMES,
        gripper=GripperConfig(
            mode="parallel_two_finger",
            joints=EAI_A6_GRIPPER_JOINTS,
            actuators=EAI_A6_GRIPPER_ACTUATORS,
            travel_m=FINGER_CLOSED,
            max_width_m=GRASP_MAX_WIDTH,
            inverted=True,
            ctrl_open=FINGER_OPEN,
            ctrl_closed=FINGER_CLOSED,
            description="两指平行夹爪",
        ),
        tcp_site="tcp",
        home_qpos=EAI_A6_HOME_QPOS,
        joint_limits=dict(EAI_A6_JOINT_LIMITS_RAD),
        vel_limits=dict(EAI_A6_JOINT_VEL_LIMIT),
        acc_limits=dict(EAI_A6_JOINT_ACC_LIMIT),
        ik_seeds=EAI_A6_IK_SEEDS,
        base_body="base",
        end_effector_body="link6",
        gripper_bodies=("finger_left", "finger_right"),
        gripper_geoms=("grip_palm", "fl_geo", "fr_geo"),
        finger_geoms=("fl_geo", "fr_geo"),
        tcp_site_offset=(0.0, 0.0, TCP_OFFSET),
        cameras=DEFAULT_CAMERA_NAMES,
        source_path=None,
        geometry_meta={
            "base_height_m": BASE_HEIGHT,
            "shoulder_offset_m": SHOULDER_Z,
            "upper_arm_m": UPPER_ARM_LEN,
            "forearm_m": FOREARM_LEN,
            "wrist_roll_m": WRIST_ROLL_LEN,
            "wrist_pitch_m": WRIST_PITCH_LEN,
            "tcp_offset_m": TCP_OFFSET,
            "max_reach_m": max_reach,
        },
    )


@dataclass
class RobotBinding:
    """编译后的 MjModel 索引绑定 + 语义角色分类表。"""

    profile: RobotProfile
    arm_joint_ids: list[int]
    arm_qpos_adr: list[int]
    arm_dof_adr: list[int]
    arm_actuator_ids: list[int]
    arm_lower: np.ndarray
    arm_upper: np.ndarray
    arm_vel_limits: np.ndarray
    arm_acc_limits: np.ndarray
    gripper_joint_ids: list[int]
    gripper_qpos_adr: list[int]
    gripper_dof_adr: list[int]
    gripper_actuator_ids: list[int]
    tcp_site_id: int
    camera_ids: dict[str, int]
    body_roles: dict[int, SemanticRole]
    geom_roles: dict[int, SemanticRole]
    finger_geom_ids: set[int]
    geom_object_id: dict[int, str]
    body_is_static: dict[int, bool]
    max_reach_m: float

    @property
    def dof(self) -> int:
        return len(self.arm_joint_ids)

    @classmethod
    def bind(
        cls,
        model: mujoco.MjModel,
        profile: RobotProfile,
        object_ids: Sequence[str] = (),
    ) -> "RobotBinding":
        arm_joint_ids: list[int] = []
        arm_qpos_adr: list[int] = []
        arm_dof_adr: list[int] = []
        lower_list: list[float] = []
        upper_list: list[float] = []
        vel_list: list[float] = []
        acc_list: list[float] = []

        for jname in profile.arm_joints:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                raise RuntimeError(f"模型缺少机械臂关节 {jname}")
            arm_joint_ids.append(int(jid))
            arm_qpos_adr.append(int(model.jnt_qposadr[jid]))
            arm_dof_adr.append(int(model.jnt_dofadr[jid]))
            if jname in profile.joint_limits:
                lo, hi = profile.joint_limits[jname]
            elif bool(model.jnt_limited[jid]):
                lo, hi = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
            else:
                lo, hi = -math.pi, math.pi
            lower_list.append(float(lo))
            upper_list.append(float(hi))
            vel_list.append(float(profile.vel_limits.get(jname, 2.0)))
            acc_list.append(float(profile.acc_limits.get(jname, 6.0)))

        arm_actuator_ids: list[int] = []
        for aname in profile.arm_actuators:
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
            if aid < 0:
                raise RuntimeError(f"模型缺少机械臂执行器 {aname}")
            arm_actuator_ids.append(int(aid))

        gripper_joint_ids: list[int] = []
        gripper_qpos_adr: list[int] = []
        gripper_dof_adr: list[int] = []
        for jname in profile.gripper.joints:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                raise RuntimeError(f"模型缺少夹爪关节 {jname}")
            gripper_joint_ids.append(int(jid))
            gripper_qpos_adr.append(int(model.jnt_qposadr[jid]))
            gripper_dof_adr.append(int(model.jnt_dofadr[jid]))

        gripper_actuator_ids: list[int] = []
        for aname in profile.gripper.actuators:
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
            if aid < 0:
                raise RuntimeError(f"模型缺少夹爪执行器 {aname}")
            gripper_actuator_ids.append(int(aid))

        tcp_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, profile.tcp_site)
        if tcp_site_id < 0:
            raise RuntimeError(f"模型缺少 TCP site: {profile.tcp_site}")

        camera_ids: dict[str, int] = {}
        for cid in range(model.ncam):
            cname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, cid) or f"cam{cid}"
            camera_ids[cname] = int(cid)

        body_roles, geom_roles, finger_geom_ids, geom_object_id = cls._classify_semantics(
            model, profile, arm_joint_ids, gripper_joint_ids, object_ids
        )
        body_is_static = cls._compute_static_bodies(model)
        max_reach = float(profile.geometry_meta.get("max_reach_m") or profile._estimate_max_reach(model))

        return cls(
            profile=profile,
            arm_joint_ids=arm_joint_ids,
            arm_qpos_adr=arm_qpos_adr,
            arm_dof_adr=arm_dof_adr,
            arm_actuator_ids=arm_actuator_ids,
            arm_lower=np.asarray(lower_list, dtype=np.float64),
            arm_upper=np.asarray(upper_list, dtype=np.float64),
            arm_vel_limits=np.asarray(vel_list, dtype=np.float64),
            arm_acc_limits=np.asarray(acc_list, dtype=np.float64),
            gripper_joint_ids=gripper_joint_ids,
            gripper_qpos_adr=gripper_qpos_adr,
            gripper_dof_adr=gripper_dof_adr,
            gripper_actuator_ids=gripper_actuator_ids,
            tcp_site_id=int(tcp_site_id),
            camera_ids=camera_ids,
            body_roles=body_roles,
            geom_roles=geom_roles,
            finger_geom_ids=finger_geom_ids,
            geom_object_id=geom_object_id,
            body_is_static=body_is_static,
            max_reach_m=max_reach,
        )

    @staticmethod
    def _classify_semantics(
        model: mujoco.MjModel,
        profile: RobotProfile,
        arm_joint_ids: list[int],
        gripper_joint_ids: list[int],
        object_ids: Sequence[str],
    ) -> tuple[dict[int, SemanticRole], dict[int, SemanticRole], set[int], dict[int, str]]:
        # 构建子树辅助结构
        children: dict[int, list[int]] = {bid: [] for bid in range(model.nbody)}
        for bid in range(1, model.nbody):
            pid = int(model.body_parentid[bid])
            children.setdefault(pid, []).append(bid)

        def descendants(root_bid: int) -> set[int]:
            visited: set[int] = set()
            stack = [root_bid]
            while stack:
                cur = stack.pop()
                if cur in visited or cur < 0:
                    continue
                visited.add(cur)
                stack.extend(children.get(cur, ()))
            return visited

        body_roles: dict[int, SemanticRole] = {0: "decor"}
        body_object_id: dict[int, str] = {}

        # 1. 先按已知实体（物体、区域、实验台、装饰）归类
        obj_id_set = set(object_ids)
        for bid in range(1, model.nbody):
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if bname == "table":
                for d in descendants(bid):
                    body_roles[d] = "table"
            elif bname.startswith("zone_"):
                for d in descendants(bid):
                    body_roles[d] = "zone"
            elif bname.startswith("fixture_"):
                for d in descendants(bid):
                    body_roles[d] = "obstacle"
            elif bname.startswith("leg_"):
                for d in descendants(bid):
                    body_roles[d] = "decor"
            elif bname.startswith("obj_"):
                oid = bname[len("obj_"):]
                if not obj_id_set or oid in obj_id_set:
                    for d in descendants(bid):
                        body_roles[d] = "object"
                        body_object_id[d] = oid

        # 2. 机器人底座与机械臂子树（不依赖命名后缀，通过 base_body 与关节所属 body 推导）
        base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, profile.base_body)
        if base_bid >= 0:
            for d in descendants(base_bid):
                body_roles[d] = "robot_arm"
            body_roles[base_bid] = "robot_base"
        for jid in arm_joint_ids:
            jbid = int(model.jnt_bodyid[jid])
            for d in descendants(jbid):
                if body_roles.get(d) != "robot_base":
                    body_roles[d] = "robot_arm"

        # 3. 夹爪刚体子树（由 profile.gripper_bodies 与 gripper_joint_ids 共同决定）
        gripper_root_bids: set[int] = set()
        for gbname in profile.gripper_bodies:
            gbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, gbname)
            if gbid >= 0:
                gripper_root_bids.add(int(gbid))
        for jid in gripper_joint_ids:
            gripper_root_bids.add(int(model.jnt_bodyid[jid]))

        finger_body_ids: set[int] = set()
        for gbid in gripper_root_bids:
            for d in descendants(gbid):
                body_roles[d] = "robot_gripper"
                finger_body_ids.add(d)

        # 未归类的其余刚体默认 decor
        for bid in range(1, model.nbody):
            body_roles.setdefault(bid, "decor")

        # 4. Geom 级别归类与覆盖（如装在 link6 上的 grip_palm 属于 robot_gripper）
        geom_roles: dict[int, SemanticRole] = {}
        finger_geom_ids: set[int] = set()
        geom_object_id: dict[int, str] = {}
        explicit_gripper_geoms = set(profile.gripper_geoms)
        explicit_finger_geoms = set(profile.finger_geoms)

        for gid in range(model.ngeom):
            bid = int(model.geom_bodyid[gid])
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            gtype = int(model.geom_type[gid])
            if bid == 0 and (gname == "floor" or gtype == int(mujoco.mjtGeom.mjGEOM_PLANE)):
                role: SemanticRole = "floor"
            elif gname in explicit_gripper_geoms:
                role = "robot_gripper"
            else:
                role = body_roles.get(bid, "decor")
            geom_roles[gid] = role

            if bid in body_object_id:
                geom_object_id[gid] = body_object_id[bid]
            if explicit_finger_geoms:
                if gname in explicit_finger_geoms:
                    finger_geom_ids.add(gid)
            elif bid in finger_body_ids and int(model.geom_contype[gid]) != 0:
                finger_geom_ids.add(gid)

        # 兜底：若配置了 finger_geoms 但外部模型名称不匹配，自动退回所有有碰撞的夹爪手指几何
        if not finger_geom_ids and finger_body_ids:
            for gid in range(model.ngeom):
                if int(model.geom_bodyid[gid]) in finger_body_ids and int(model.geom_contype[gid]) != 0:
                    finger_geom_ids.add(gid)

        return body_roles, geom_roles, finger_geom_ids, geom_object_id

    @staticmethod
    def _compute_static_bodies(model: mujoco.MjModel) -> dict[int, bool]:
        """判断每个刚体是否严格静止（自身及所有祖先均无关节且非 mocap）。"""
        has_motion: dict[int, bool] = {0: False}
        for bid in range(1, model.nbody):
            pid = int(model.body_parentid[bid])
            own_jnt = int(model.body_jntnum[bid]) > 0
            own_mocap = int(model.body_mocapid[bid]) >= 0
            has_motion[bid] = bool(has_motion.get(pid, False) or own_jnt or own_mocap)
        return {bid: (not moving) for bid, moving in has_motion.items()}
