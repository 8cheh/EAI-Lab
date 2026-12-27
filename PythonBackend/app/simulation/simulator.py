"""MuJoCo 仿真核心：模型的唯一权威状态来源。

本模块负责：
- 基于 MjSpec + RobotProfile 编译/重建物理模型（支持任意自由度机器人）；
- 以固定控制频率推进物理（默认 100 Hz 控制 / 0.002 s 物理步长，严格同步 model.opt.timestep）；
- 零重编译热更新物体位姿（set_object_pose）与目标区（update_zone）；
- 基于语义角色（零硬编码前缀）的单次接触采样、碰撞分类、抓取状态与调试力矢量；
- 对外提供线程安全的状态快照与 3D 显示模型。

任何其他模块（含前端）都不得自行计算关节位置或物体运动。
"""
from __future__ import annotations

import threading
from typing import Any, Sequence

import mujoco
import numpy as np

from .backend import PhysicsBackend
from .display_exporter import AssetRegistry, export_display_model
from .math3d import (
    euler_xyz_to_quat,
    mat_to_quat,
    quat_normalize,
    quat_to_euler_xyz,
)
from .model_builder import (
    CAMERA_NAMES,
    FINGER_CLOSED,
    GRIPPER_JOINTS,
    JOINT_LIMITS_RAD,
    JOINT_NAMES,
    build_mjcf,
    compile_scene,
    robot_metadata,
)
from .robot_profile import (
    EAI_A6_HOME_QPOS,
    RobotBinding,
    RobotProfile,
    builtin_eai_a6_profile,
)
from .scene import SceneSpec

HOME_QPOS = np.array(EAI_A6_HOME_QPOS, dtype=np.float64)
HOME_GRIPPER = 0.0  # 张开
MAX_CTRL_STEP = 0.35  # 单个控制周期内关节目标最大变化量（rad）

# 显式重导出，维持向后兼容
__all__ = [
    "HOME_QPOS",
    "HOME_GRIPPER",
    "MAX_CTRL_STEP",
    "Simulator",
    "quat_to_euler_xyz",
    "euler_xyz_to_quat",
]


class Simulator(PhysicsBackend):
    """MuJoCo 仿真器封装（线程安全，支持多自由度与热更新）。"""

    def __init__(
        self,
        scene: SceneSpec | None = None,
        *,
        profile: RobotProfile | None = None,
        control_hz: float = 100.0,
        physics_dt: float = 0.002,
        realtime: bool = True,
        ctrl_filter_alpha: float = 0.0,
        ctrl_slew_limit: float | None = None,
    ) -> None:
        self.lock = threading.RLock()
        self.scene = scene or SceneSpec(name="empty")
        self.profile: RobotProfile = profile or builtin_eai_a6_profile()
        self.control_hz = float(control_hz)
        self.physics_dt = float(physics_dt)
        self.realtime = bool(realtime)
        self.decimation = max(1, int(round((1.0 / self.control_hz) / self.physics_dt)))
        # 可选执行器滤波（默认关闭以兼容精确单步测试；实时模式可按需启用）
        self.ctrl_filter_alpha = float(max(0.0, min(0.98, ctrl_filter_alpha)))
        self.ctrl_slew_limit = float(ctrl_slew_limit) if ctrl_slew_limit is not None else None

        self.model: mujoco.MjModel
        self.data: mujoco.MjData
        self.binding: RobotBinding
        self.asset_registry = AssetRegistry()
        self._ik_data: mujoco.MjData | None = None
        self._joint_qpos_adr: dict[str, int] = {}
        self._joint_dof_adr: dict[str, int] = {}
        self._actuator_index: dict[str, int] = {}
        self._object_free_adr: dict[str, int] = {}
        self._object_dof_adr: dict[str, int] = {}
        self._zone_body_ids: list[int] = []
        self._zone_geom_ids: list[int] = []
        self._site_id = 0
        self._cam_ids: dict[str, int] = {}
        self._geom_names: list[str] = []
        self._body_names: list[str] = []
        self._obstacle_geom_ids: frozenset[int] = frozenset()
        self._robot_geom_ids: frozenset[int] = frozenset()
        self._last_step_obstacle_pairs: list[dict[str, Any]] = []

        self.paused = False
        self.step_count = 0
        self._paused_before: bool | None = None

        self._build(self.scene, self.profile)
        self.reset(keep_objects=True)

    # ---------------------------------------------------------- 构建与索引
    def _build(self, scene: SceneSpec, profile: RobotProfile | None = None) -> None:
        if profile is not None:
            self.profile = profile
        try:
            self.model = compile_scene(
                scene,
                profile=self.profile,
                physics_dt=self.physics_dt,
            )
            self.model.opt.timestep = float(self.physics_dt)
        except Exception as exc:  # pragma: no cover - 模型错误需立即暴露
            raise RuntimeError(f"MuJoCo 模型编译失败: {exc}") from exc

        self.data = mujoco.MjData(self.model)
        self._ik_data = mujoco.MjData(self.model)
        self.scene = scene
        self.binding = RobotBinding.bind(
            self.model,
            self.profile,
            object_ids=[o.object_id for o in scene.objects],
        )

        # 维护旧字段字典兼容
        self._joint_qpos_adr.clear()
        self._joint_dof_adr.clear()
        for name, qadr, dadr in zip(
            self.profile.arm_joints, self.binding.arm_qpos_adr, self.binding.arm_dof_adr
        ):
            self._joint_qpos_adr[name] = qadr
            self._joint_dof_adr[name] = dadr
        for name, qadr, dadr in zip(
            self.profile.gripper.joints,
            self.binding.gripper_qpos_adr,
            self.binding.gripper_dof_adr,
        ):
            self._joint_qpos_adr[name] = qadr
            self._joint_dof_adr[name] = dadr

        self._actuator_index.clear()
        for name, aid in zip(self.profile.arm_actuators, self.binding.arm_actuator_ids):
            self._actuator_index[name] = aid
        for name, aid in zip(self.profile.gripper.actuators, self.binding.gripper_actuator_ids):
            self._actuator_index[name] = aid

        self._object_free_adr.clear()
        self._object_dof_adr.clear()
        for obj in scene.objects:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"free_{obj.object_id}")
            if jid < 0:
                raise RuntimeError(f"物体 {obj.name} 缺少 free joint")
            self._object_free_adr[obj.object_id] = int(self.model.jnt_qposadr[jid])
            self._object_dof_adr[obj.object_id] = int(self.model.jnt_dofadr[jid])

        self._zone_body_ids = []
        self._zone_geom_ids = []
        for i in range(len(scene.zones)):
            zbid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"zone_{i}")
            zgid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"zone_{i}_geo")
            if zgid < 0 and zbid >= 0:
                for gid in range(self.model.ngeom):
                    if int(self.model.geom_bodyid[gid]) == zbid:
                        zgid = gid
                        break
            self._zone_body_ids.append(int(zbid))
            self._zone_geom_ids.append(int(zgid))

        self._site_id = self.binding.tcp_site_id
        self._cam_ids = dict(self.binding.camera_ids)
        self._geom_names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom{i}"
            for i in range(self.model.ngeom)
        ]
        self._body_names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i) or f"body{i}"
            for i in range(self.model.nbody)
        ]
        self._obstacle_geom_ids = frozenset(
            gid for gid, role in self.binding.geom_roles.items() if role == "obstacle"
        )
        self._robot_geom_ids = frozenset(
            gid for gid, role in self.binding.geom_roles.items()
            if role in ("robot_arm", "robot_base", "robot_gripper")
        )
        self._last_step_obstacle_pairs = []

        # 初始化：把物体摆到场景定义位姿，机械臂回 home
        self._apply_scene_poses()

    def _apply_scene_poses(self) -> None:
        self.data.qpos[:] = 0.0
        task_init = (
            self.scene.task.get("init")
            if isinstance(self.scene.task, dict) and isinstance(self.scene.task.get("init"), dict)
            else None
        )
        custom_home = task_init.get("robot_home_q") if task_init is not None else None
        if isinstance(custom_home, (list, tuple)) and len(custom_home) == self.binding.dof:
            raw_home = np.asarray(custom_home, dtype=np.float64)
        else:
            raw_home = self.profile.default_home_qpos()
        home_q = np.clip(
            raw_home,
            self.binding.arm_lower,
            self.binding.arm_upper,
        )
        for qadr, val in zip(self.binding.arm_qpos_adr, home_q):
            self.data.qpos[qadr] = float(val)

        custom_grip = task_init.get("gripper_open_m") if task_init is not None else None
        if custom_grip is not None and self.profile.gripper.mode == "parallel_two_finger":
            grip_vals = self.profile.gripper.opening_to_ctrl(float(custom_grip))
            for qadr, gval in zip(self.binding.gripper_qpos_adr, grip_vals):
                self.data.qpos[qadr] = float(gval)
        else:
            grip_home = self.profile.gripper.home_joint_pos()
            for qadr in self.binding.gripper_qpos_adr:
                self.data.qpos[qadr] = float(grip_home)

        for obj in self.scene.objects:
            adr = self._object_free_adr[obj.object_id]
            self.data.qpos[adr:adr + 3] = np.array(obj.pos, dtype=np.float64)
            self.data.qpos[adr + 3:adr + 7] = quat_normalize(obj.quat)
        self.data.qvel[:] = 0.0
        self.data.qacc_warmstart[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.data.time = 0.0
        self._sync_ctrl_to_qpos()
        if custom_grip is not None:
            self.set_gripper_opening(float(custom_grip))

    def _sync_ctrl_to_qpos(self) -> None:
        for qadr, aid in zip(self.binding.arm_qpos_adr, self.binding.arm_actuator_ids):
            self.data.ctrl[aid] = float(self.data.qpos[qadr])
        if self.binding.gripper_actuator_ids and self.binding.gripper_qpos_adr:
            q_vals = [float(self.data.qpos[qadr]) for qadr in self.binding.gripper_qpos_adr]
            opening = self.profile.gripper.joint_pos_to_opening(q_vals)
            for aid, cval in zip(
                self.binding.gripper_actuator_ids,
                self.profile.gripper.opening_to_ctrl(opening),
            ):
                self.data.ctrl[aid] = float(cval)

    def rebuild_scene(self, scene: SceneSpec, *, profile: RobotProfile | None = None) -> None:
        with self.lock:
            was_paused = self.paused
            self._build(scene, profile=profile)
            self.step_count = 0
            self.paused = was_paused
            self.reset(keep_objects=True)

    # ------------------------------------------------------------ 零重编译热更新
    def set_object_pose(
        self,
        object_id: str,
        pos: Sequence[float] | np.ndarray,
        quat: Sequence[float] | np.ndarray | None = None,
    ) -> bool:
        """零重编译热更新自由物体位姿，并同步写回 SceneSpec。"""
        p = np.asarray(pos, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(p)):
            raise ValueError(f"物体坐标存在非有限值: {pos}")
        q = (
            quat_normalize(quat)
            if quat is not None
            else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        )
        with self.lock:
            adr = self._object_free_adr.get(object_id)
            if adr is None or adr < 0:
                return False
            dadr = self._object_dof_adr.get(object_id, -1)
            self.data.qpos[adr:adr + 3] = p
            self.data.qpos[adr + 3:adr + 7] = q
            if dadr >= 0:
                self.data.qvel[dadr:dadr + 6] = 0.0
            for obj in self.scene.objects:
                if obj.object_id == object_id:
                    obj.pos = (float(p[0]), float(p[1]), float(p[2]))
                    obj.quat = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
                    break
            mujoco.mj_forward(self.model, self.data)
            return True

    def update_zone(
        self,
        index: int,
        pos: Sequence[float] | np.ndarray,
        radius: float | None = None,
    ) -> bool:
        """零重编译热更新目标区域位姿与半径，并同步写回 SceneSpec。"""
        p = np.asarray(pos, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(p)):
            raise ValueError(f"目标区坐标存在非有限值: {pos}")
        with self.lock:
            if not (0 <= index < len(self._zone_body_ids)):
                return False
            zbid = self._zone_body_ids[index]
            zgid = self._zone_geom_ids[index]
            if zbid < 0:
                return False
            self.model.body_pos[zbid, 0] = float(p[0])
            self.model.body_pos[zbid, 1] = float(p[1])
            self.model.body_pos[zbid, 2] = float(p[2]) if p[2] > 0.0 else 0.0015
            if radius is not None and radius > 0.0 and zgid >= 0:
                self.model.geom_size[zgid, 0] = float(radius)
            if 0 <= index < len(self.scene.zones):
                self.scene.zones[index].pos = (float(p[0]), float(p[1]), float(p[2]))
                if radius is not None and radius > 0.0:
                    self.scene.zones[index].radius = float(radius)
            mujoco.mj_forward(self.model, self.data)
            return True

    # ------------------------------------------------------------------ 控制
    def set_joint_targets(self, q: np.ndarray) -> None:
        """设置机械臂关节位置目标（弧度），自动夹紧到关节限制内并可选应用平滑滤波。"""
        dof = self.binding.dof
        q_arr = np.asarray(q, dtype=np.float64).reshape(dof)
        clamped = np.clip(q_arr, self.binding.arm_lower, self.binding.arm_upper)
        with self.lock:
            for i, aid in enumerate(self.binding.arm_actuator_ids):
                val = float(clamped[i])
                if self.ctrl_filter_alpha > 0.0:
                    prev = float(self.data.ctrl[aid])
                    val = self.ctrl_filter_alpha * prev + (1.0 - self.ctrl_filter_alpha) * val
                if self.ctrl_slew_limit is not None:
                    prev = float(self.data.ctrl[aid])
                    delta = max(-self.ctrl_slew_limit, min(self.ctrl_slew_limit, val - prev))
                    val = prev + delta
                self.data.ctrl[aid] = val

    def set_gripper_opening(self, opening_m: float) -> None:
        """opening_m: 夹爪总开口（米）。0 = 完全闭合，max_width_m = 最大张开。"""
        ctrls = self.profile.gripper.opening_to_ctrl(opening_m)
        with self.lock:
            for aid, cval in zip(self.binding.gripper_actuator_ids, ctrls):
                self.data.ctrl[aid] = float(cval)

    def current_targets(self) -> np.ndarray:
        with self.lock:
            return np.array(
                [float(self.data.ctrl[aid]) for aid in self.binding.arm_actuator_ids],
                dtype=np.float64,
            )

    def current_gripper_opening(self) -> float:
        with self.lock:
            q_vals = [float(self.data.qpos[qadr]) for qadr in self.binding.gripper_qpos_adr]
        return self.profile.gripper.joint_pos_to_opening(q_vals)

    def current_gripper_command(self) -> float:
        """返回夹爪执行器当前的目标开口（米）。"""
        with self.lock:
            c_vals = [float(self.data.ctrl[aid]) for aid in self.binding.gripper_actuator_ids]
        return self.profile.gripper.ctrl_to_opening(c_vals)

    def joint_positions(self) -> np.ndarray:
        with self.lock:
            return np.array(
                [float(self.data.qpos[qadr]) for qadr in self.binding.arm_qpos_adr],
                dtype=np.float64,
            )

    def joint_velocities(self) -> np.ndarray:
        with self.lock:
            return np.array(
                [float(self.data.qvel[dadr]) for dadr in self.binding.arm_dof_adr],
                dtype=np.float64,
            )

    def _collect_obstacle_contacts_locked(
        self,
        acc: dict[tuple[str, str], float],
        force_buf: np.ndarray,
    ) -> None:
        """在已持锁状态下扫描当前物理子步中的机械臂-障碍物接触并保留每对最大接触力。"""
        robot_gids = self._robot_geom_ids
        obs_gids = self._obstacle_geom_ids
        names = self._geom_names
        n_names = len(names)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            gid1 = int(c.geom1)
            gid2 = int(c.geom2)
            if not (
                (gid1 in robot_gids and gid2 in obs_gids)
                or (gid2 in robot_gids and gid1 in obs_gids)
            ):
                continue
            g1 = names[gid1] if 0 <= gid1 < n_names else ""
            g2 = names[gid2] if 0 <= gid2 < n_names else ""
            if not g1 or not g2:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, force_buf)
            f_mag = float(np.linalg.norm(force_buf[:3]))
            key = (g1, g2)
            prev = acc.get(key)
            if prev is None or f_mag > prev:
                acc[key] = f_mag

    def last_step_obstacle_pairs(self) -> list[dict[str, Any]]:
        """返回最近一次 step_once 全部物理子步内观测到的机械臂-障碍物碰撞对列表。"""
        with self.lock:
            return [dict(p) for p in self._last_step_obstacle_pairs]

    # ------------------------------------------------------------ 推进与重置
    def step_once(self, force: bool = False) -> None:
        """推进一个控制周期（若干物理步）。force=True 时即使暂停也推进（单步调试）。"""
        with self.lock:
            if self.paused and not force:
                return
            check_obs = bool(self._obstacle_geom_ids)
            step_obs: dict[tuple[str, str], float] = {}
            force_buf = np.zeros(6, dtype=np.float64) if check_obs else None
            for _ in range(self.decimation):
                mujoco.mj_step(self.model, self.data)
                if check_obs and self.data.ncon > 0:
                    assert force_buf is not None
                    self._collect_obstacle_contacts_locked(step_obs, force_buf)
            self.step_count += 1
            self._last_step_obstacle_pairs = [
                {"a": a, "b": b, "force": f, "kind": "机械臂-障碍物"}
                for (a, b), f in step_obs.items()
            ]

    def reset(self, keep_objects: bool = True) -> None:
        with self.lock:
            self._apply_scene_poses()
            self.step_count = 0
            self._last_step_obstacle_pairs = []
            if not keep_objects:
                mujoco.mj_forward(self.model, self.data)

    def set_paused(self, paused: bool) -> None:
        with self.lock:
            self.paused = bool(paused)

    # ---------------------------------------------------------------- 查询
    def tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """返回 TCP 世界坐标（机器人基座标系 = 世界坐标系）位置与旋转矩阵。"""
        with self.lock:
            pos = np.array(self.data.site_xpos[self._site_id], dtype=np.float64)
            mat = np.array(self.data.site_xmat[self._site_id], dtype=np.float64).reshape(3, 3)
        return pos, mat

    def tcp_quat(self) -> np.ndarray:
        _pos, mat = self.tcp_pose()
        return mat_to_quat(mat)

    def object_pose(self, object_id: str) -> dict[str, Any] | None:
        with self.lock:
            adr = self._object_free_adr.get(object_id)
            dadr = self._object_dof_adr.get(object_id, -1)
            if adr is None or adr < 0:
                return None
            pos = np.array(self.data.qpos[adr:adr + 3], dtype=np.float64)
            quat = np.array(self.data.qpos[adr + 3:adr + 7], dtype=np.float64)
            vel = (
                np.array(self.data.qvel[dadr:dadr + 6], dtype=np.float64)
                if dadr >= 0
                else np.zeros(6, dtype=np.float64)
            )
        return {"pos": pos, "quat": quat, "vel": vel}

    def _sample_contacts_locked(self) -> list[dict[str, Any]]:
        """在已持锁状态下一次性采样全部真实 MuJoCo 接触（单次 mj_contactForce 遍历）。"""
        out: list[dict[str, Any]] = []
        force = np.zeros(6, dtype=np.float64)
        roles = self.binding.geom_roles
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            mujoco.mj_contactForce(self.model, self.data, i, force)
            gid1 = int(c.geom1)
            gid2 = int(c.geom2)
            g1 = self._geom_names[gid1] if 0 <= gid1 < len(self._geom_names) else ""
            g2 = self._geom_names[gid2] if 0 <= gid2 < len(self._geom_names) else ""
            frame = np.asarray(c.frame, dtype=np.float64).reshape(3, 3)
            normal = frame[0]  # MuJoCo contact.frame 第一行为世界系法向
            f_mag = float(np.linalg.norm(force[:3]))
            # 将接触局部力转回世界坐标系
            force_world = frame.T @ force[:3]
            out.append({
                "geom1": g1,
                "geom2": g2,
                "geom1_id": gid1,
                "geom2_id": gid2,
                "role1": roles.get(gid1, "decor"),
                "role2": roles.get(gid2, "decor"),
                "dist": float(c.dist),
                "force": f_mag,
                "normal": normal,
                "force_vec": force_world,
                "pos": np.array(c.pos, dtype=np.float64),
            })
        return out

    def contacts(self) -> list[dict[str, Any]]:
        """当前接触对及其法向力（真实 MuJoCo 接触，不含任何估计）。"""
        with self.lock:
            return self._sample_contacts_locked()

    def _classify_contacts(
        self,
        raw_contacts: list[dict[str, Any]],
        *,
        include_debug: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]] | None]:
        """基于语义角色单次遍历同时产出 collision_summary、grasp_state 与可选调试接触数据。"""
        pairs: list[dict[str, Any]] = []
        touched_obj_ids: set[str] = set()
        grasp_force = 0.0
        finger_gids = self.binding.finger_geom_ids
        geom_obj_id = self.binding.geom_object_id
        debug_list: list[dict[str, Any]] | None = [] if include_debug else None

        for c in raw_contacts:
            gid1, gid2 = c["geom1_id"], c["geom2_id"]
            g1, g2 = c["geom1"], c["geom2"]
            r1, r2 = c["role1"], c["role2"]
            f_mag = float(c["force"])

            if debug_list is not None:
                debug_list.append({
                    "pos": [round(float(v), 5) for v in c["pos"]],
                    "normal": [round(float(v), 4) for v in c["normal"]],
                    "force_vec": [round(float(v), 4) for v in c["force_vec"]],
                    "force": round(f_mag, 4),
                    "dist": round(float(c["dist"]), 6),
                    "geom1": g1,
                    "geom2": g2,
                    "role1": r1,
                    "role2": r2,
                })

            if not g1 or not g2:
                continue

            # 抓取判定：任意手指几何接触到物体几何
            if gid1 in finger_gids and gid2 in geom_obj_id:
                touched_obj_ids.add(geom_obj_id[gid2])
                grasp_force = max(grasp_force, f_mag)
            elif gid2 in finger_gids and gid1 in geom_obj_id:
                touched_obj_ids.add(geom_obj_id[gid1])
                grasp_force = max(grasp_force, f_mag)

            # 碰撞分类（完全基于语义角色，零名称前缀判断）
            arm1 = r1 in ("robot_arm", "robot_base")
            arm2 = r2 in ("robot_arm", "robot_base")
            grip1 = r1 == "robot_gripper"
            grip2 = r2 == "robot_gripper"
            obj1 = r1 == "object"
            obj2 = r2 == "object"
            table1 = r1 == "table"
            table2 = r2 == "table"
            obs1 = r1 == "obstacle"
            obs2 = r2 == "obstacle"

            if (grip1 and obj2) or (grip2 and obj1):
                continue  # 正常夹持接触不计为异常碰撞

            if (arm1 and obj2) or (arm2 and obj1):
                pairs.append({"a": g1, "b": g2, "force": f_mag, "kind": "机械臂-物体"})
            elif ((arm1 or grip1) and obs2) or ((arm2 or grip2) and obs1):
                pairs.append({"a": g1, "b": g2, "force": f_mag, "kind": "机械臂-障碍物"})
            elif ((arm1 or grip1) and table2) or ((arm2 or grip2) and table1):
                pairs.append({"a": g1, "b": g2, "force": f_mag, "kind": "机械臂-实验台"})
            elif arm1 and arm2:
                pairs.append({"a": g1, "b": g2, "force": f_mag, "kind": "连杆自碰撞"})

        ids = sorted(touched_obj_ids)
        collision = {"count": len(pairs), "pairs": pairs}
        grasp = {
            "contact": len(ids) > 0,
            "object_ids": ids,
            "force_n": float(grasp_force),
            "opening_m": self.current_gripper_opening(),
        }
        return collision, grasp, debug_list

    def collision_summary(self) -> dict[str, Any]:
        """筛选出“机械臂-环境”碰撞（基于语义角色，排除夹爪-物体的正常抓取接触）。"""
        with self.lock:
            raw = self._sample_contacts_locked()
            collision, _grasp, _dbg = self._classify_contacts(raw, include_debug=False)
            return collision

    def grasp_state(self) -> dict[str, Any]:
        """基于真实接触判断夹爪手指是否接触到物体（不做位置绑定）。"""
        with self.lock:
            raw = self._sample_contacts_locked()
            _collision, grasp, _dbg = self._classify_contacts(raw, include_debug=False)
            return grasp

    def display_model(self, *, scene_revision: int = 0) -> dict[str, Any]:
        """导出完整 DisplayModel v2（含 Mesh/Texture 哈希、PBR 材质、视觉/碰撞分组、相机与灯光）。"""
        with self.lock:
            return export_display_model(
                self.model,
                self.binding,
                data=self.data,
                scene_revision=scene_revision,
                registry=self.asset_registry,
            )

    def static_body_names(self) -> set[str]:
        """返回当前模型中严格静止刚体名称集合（供 WS dynamic_bodies_only 按客户端过滤）。"""
        with self.lock:
            return {
                self._body_names[bid]
                for bid, is_static in self.binding.body_is_static.items()
                if is_static and 0 < bid < len(self._body_names)
            }

    def bodies_snapshot(self, *, dynamic_only: bool = False) -> list[dict[str, Any]]:
        """当前各刚体的世界位姿（前端只做显示，不做物理计算）。"""
        out: list[dict[str, Any]] = []
        with self.lock:
            for bid in range(1, self.model.nbody):
                if dynamic_only and self.binding.body_is_static.get(bid, False):
                    continue
                out.append({
                    "name": self._body_names[bid],
                    "pos": [float(v) for v in self.data.xpos[bid]],
                    "quat": [float(v) for v in self.data.xquat[bid]],
                })
        return out

    def snapshot(
        self,
        *,
        include_debug: bool = False,
        dynamic_bodies_only: bool = False,
    ) -> dict[str, Any]:
        """完整的结构化状态快照（单次接触采样，零冗余 mj_contactForce）。"""
        with self.lock:
            pos = np.array(self.data.site_xpos[self._site_id], dtype=np.float64)
            mat = np.array(self.data.site_xmat[self._site_id], dtype=np.float64).reshape(3, 3)
            quat = mat_to_quat(mat)
            roll, pitch, yaw = quat_to_euler_xyz(quat)

            joints = []
            for i, name in enumerate(self.profile.arm_joints):
                qadr = self.binding.arm_qpos_adr[i]
                dadr = self.binding.arm_dof_adr[i]
                aid = self.binding.arm_actuator_ids[i]
                joints.append({
                    "name": name,
                    "pos": float(self.data.qpos[qadr]),
                    "vel": float(self.data.qvel[dadr]),
                    "target": float(self.data.ctrl[aid]),
                    "limit_min": float(self.binding.arm_lower[i]),
                    "limit_max": float(self.binding.arm_upper[i]),
                })

            objects = []
            for obj in self.scene.objects:
                adr = self._object_free_adr[obj.object_id]
                objects.append({
                    "id": obj.object_id,
                    "name": obj.name,
                    "kind": obj.kind,
                    "color": obj.color,
                    "size": obj.size,
                    "pos": [float(v) for v in self.data.qpos[adr:adr + 3]],
                    "quat": [float(v) for v in self.data.qpos[adr + 3:adr + 7]],
                })

            raw_contacts = self._sample_contacts_locked()
            collision, grasp, debug_contacts = self._classify_contacts(
                raw_contacts, include_debug=include_debug
            )

            snap: dict[str, Any] = {
                "sim_time": float(self.data.time),
                "step": int(self.step_count),
                "paused": bool(self.paused),
                "robot_profile": self.profile.profile_id,
                "dof": self.binding.dof,
                "joints": joints,
                "gripper": {
                    "opening_m": float(grasp["opening_m"]),
                    "command_m": float(self.current_gripper_command()),
                },
                "tcp": {
                    "pos": [float(v) for v in pos],
                    "quat": [float(v) for v in quat],
                    "euler": [roll, pitch, yaw],
                },
                "objects": objects,
                "bodies": self.bodies_snapshot(dynamic_only=dynamic_bodies_only),
                "collision": collision,
                "grasp": grasp,
            }
            if include_debug:
                snap["debug"] = {"contacts": debug_contacts or []}
            return snap
