"""MuJoCo 仿真核心：模型的唯一权威状态来源。

本模块负责：
- 编译/重建 MJCF 模型（场景变化时）；
- 以固定控制频率推进物理（默认 100 Hz 控制 / 0.002 s 物理步长）；
- 对外提供线程安全的状态快照（关节、夹爪、末端位姿、物体、碰撞）；
- 暂停、恢复、重置。

任何其他模块（含前端）都不得自行计算关节位置或物体运动。
"""
from __future__ import annotations

import math
import threading
import time
from typing import Any

import mujoco
import numpy as np

from .model_builder import (
    CAMERA_NAMES,
    FINGER_CLOSED,
    GRIPPER_JOINTS,
    JOINT_LIMITS_RAD,
    JOINT_NAMES,
    build_mjcf,
    robot_metadata,
)
from .scene import SceneSpec

HOME_QPOS = np.array([0.0, 0.90, 2.00, 0.0, 0.24, 0.0], dtype=np.float64)
HOME_GRIPPER = 0.0  # 张开
MAX_CTRL_STEP = 0.35  # 单个控制周期内关节目标最大变化量（rad）


def quat_to_euler_xyz(q: np.ndarray) -> tuple[float, float, float]:
    """四元数 (w,x,y,z) -> 欧拉角 (roll,pitch,yaw)，XYZ 内旋约定。"""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (w * y - z * x)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def euler_xyz_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """欧拉角 (roll,pitch,yaw) -> 四元数 (w,x,y,z)，与 quat_to_euler_xyz 互逆。"""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=np.float64)


class Simulator:
    """MuJoCo 仿真器封装（线程安全）。"""

    def __init__(
        self,
        scene: SceneSpec | None = None,
        *,
        control_hz: float = 100.0,
        physics_dt: float = 0.002,
        realtime: bool = True,
    ) -> None:
        self.lock = threading.RLock()
        self.scene = scene or SceneSpec(name="empty")
        self.control_hz = control_hz
        self.physics_dt = physics_dt
        self.realtime = realtime
        self.decimation = max(1, int(round((1.0 / control_hz) / physics_dt)))

        self.model: mujoco.MjModel
        self.data: mujoco.MjData
        self._ik_data: mujoco.MjData | None = None
        self._joint_qpos_adr: dict[str, int] = {}
        self._joint_dof_adr: dict[str, int] = {}
        self._actuator_index: dict[str, int] = {}
        self._object_free_adr: dict[str, int] = {}
        self._object_dof_adr: dict[str, int] = {}
        self._site_id = 0
        self._cam_ids: dict[str, int] = {}
        self._geom_names: list[str] = []

        self.paused = False
        self.step_count = 0
        self._paused_before: bool | None = None

        self._build(self.scene)
        self.reset(keep_objects=True)

    # ---------------------------------------------------------- 构建与索引
    def _build(self, scene: SceneSpec) -> None:
        xml = build_mjcf(scene)
        try:
            self.model = mujoco.MjModel.from_xml_string(xml)
        except Exception as exc:  # pragma: no cover - 模型错误需立即暴露
            raise RuntimeError(f"MuJoCo 模型编译失败: {exc}") from exc
        self.data = mujoco.MjData(self.model)
        self._ik_data = mujoco.MjData(self.model)
        self.scene = scene

        self._joint_qpos_adr.clear()
        self._joint_dof_adr.clear()
        self._object_free_adr.clear()
        self._object_dof_adr.clear()
        for name in JOINT_NAMES + GRIPPER_JOINTS:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise RuntimeError(f"模型缺少关节 {name}")
            self._joint_qpos_adr[name] = int(self.model.jnt_qposadr[jid])
            self._joint_dof_adr[name] = int(self.model.jnt_dofadr[jid])

        self._actuator_index.clear()
        for name in [f"aJ{i}" for i in range(1, 7)] + ["aGripL", "aGripR"]:
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if aid < 0:
                raise RuntimeError(f"模型缺少执行器 {name}")
            self._actuator_index[name] = int(aid)

        for obj in scene.objects:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"free_{obj.object_id}")
            self._object_free_adr[obj.object_id] = int(self.model.jnt_qposadr[jid]) if jid >= 0 else -1
            self._object_dof_adr[obj.object_id] = int(self.model.jnt_dofadr[jid]) if jid >= 0 else -1

        self._site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self._cam_ids.clear()
        for cam in CAMERA_NAMES:
            cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam)
            if cid >= 0:
                self._cam_ids[cam] = int(cid)

        self._geom_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom{i}"
                            for i in range(self.model.ngeom)]
        for o in scene.objects:
            if self._object_free_adr.get(o.object_id, -1) < 0:
                raise RuntimeError(f"物体 {o.name} 缺少 free joint")

        # 初始化：把物体摆到场景定义位姿，机械臂回 home
        self._apply_scene_poses()

    def _apply_scene_poses(self) -> None:
        self.data.qpos[:] = 0.0
        for i, name in enumerate(JOINT_NAMES):
            self.data.qpos[self._joint_qpos_adr[name]] = HOME_QPOS[i]
        for gname in GRIPPER_JOINTS:
            self.data.qpos[self._joint_qpos_adr[gname]] = HOME_GRIPPER
        for obj in self.scene.objects:
            adr = self._object_free_adr[obj.object_id]
            self.data.qpos[adr:adr + 3] = np.array(obj.pos, dtype=np.float64)
            self.data.qpos[adr + 3:adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.data.time = 0.0
        self._sync_ctrl_to_qpos()

    def _sync_ctrl_to_qpos(self) -> None:
        for i, name in enumerate(JOINT_NAMES):
            self.data.ctrl[self._actuator_index[f"aJ{i + 1}"]] = self.data.qpos[self._joint_qpos_adr[name]]
        grip_target = float(self.data.qpos[self._joint_qpos_adr["finger_left"]])
        self.data.ctrl[self._actuator_index["aGripL"]] = grip_target
        self.data.ctrl[self._actuator_index["aGripR"]] = grip_target

    def rebuild_scene(self, scene: SceneSpec) -> None:
        with self.lock:
            was_paused = self.paused
            self._build(scene)
            self.step_count = 0
            self.paused = was_paused
            self.reset(keep_objects=True)

    # ------------------------------------------------------------------ 控制
    def set_joint_targets(self, q: np.ndarray) -> None:
        """设置六个关节的位置目标（弧度），自动夹紧到关节限制内。"""
        with self.lock:
            q = np.asarray(q, dtype=np.float64).reshape(6)
            for i, name in enumerate(JOINT_NAMES):
                lo, hi = JOINT_LIMITS_RAD[name]
                val = float(np.clip(q[i], lo, hi))
                self.data.ctrl[self._actuator_index[f"aJ{i + 1}"]] = val

    def set_gripper_opening(self, opening_m: float) -> None:
        """opening_m: 两指总开口（米）。0 = 完全闭合，FINGER_CLOSED*2=最大张开。"""
        with self.lock:
            half = float(np.clip(opening_m, 0.0, FINGER_CLOSED * 2.0)) / 2.0
            ctrl = FINGER_CLOSED - half
            self.data.ctrl[self._actuator_index["aGripL"]] = ctrl
            self.data.ctrl[self._actuator_index["aGripR"]] = ctrl

    def current_targets(self) -> np.ndarray:
        with self.lock:
            return np.array([self.data.ctrl[self._actuator_index[f"aJ{i + 1}"]] for i in range(6)])

    def current_gripper_opening(self) -> float:
        with self.lock:
            q = float(np.mean([
                self.data.qpos[self._joint_qpos_adr["finger_left"]],
                self.data.qpos[self._joint_qpos_adr["finger_right"]],
            ]))
        return (FINGER_CLOSED - q) * 2.0

    def current_gripper_command(self) -> float:
        """返回夹爪执行器当前的目标开口（米）。"""
        with self.lock:
            q_cmd = float(np.mean([
                self.data.ctrl[self._actuator_index["aGripL"]],
                self.data.ctrl[self._actuator_index["aGripR"]],
            ]))
        return (FINGER_CLOSED - q_cmd) * 2.0

    def joint_positions(self) -> np.ndarray:
        with self.lock:
            return np.array([self.data.qpos[self._joint_qpos_adr[n]] for n in JOINT_NAMES])

    def joint_velocities(self) -> np.ndarray:
        with self.lock:
            return np.array([self.data.qvel[self._joint_dof_adr[n]] for n in JOINT_NAMES])

    # ------------------------------------------------------------ 推进与重置
    def step_once(self, force: bool = False) -> None:
        """推进一个控制周期（若干物理步）。force=True 时即使暂停也推进（单步调试）。"""
        with self.lock:
            if self.paused and not force:
                return
            for _ in range(self.decimation):
                mujoco.mj_step(self.model, self.data)
            self.step_count += 1

    def reset(self, keep_objects: bool = True) -> None:
        with self.lock:
            self._apply_scene_poses()
            self.step_count = 0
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
        pos, mat = self.tcp_pose()
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, mat.flatten())
        return q

    def object_pose(self, object_id: str) -> dict[str, Any] | None:
        with self.lock:
            adr = self._object_free_adr.get(object_id)
            dadr = self._object_dof_adr.get(object_id, -1)
            if adr is None or adr < 0:
                return None
            pos = np.array(self.data.qpos[adr:adr + 3], dtype=np.float64)
            quat = np.array(self.data.qpos[adr + 3:adr + 7], dtype=np.float64)
            vel = (np.array(self.data.qvel[dadr:dadr + 6], dtype=np.float64)
                   if dadr >= 0 else np.zeros(6))
        return {"pos": pos, "quat": quat, "vel": vel}

    def contacts(self) -> list[dict[str, Any]]:
        """当前接触对及其法向力（真实 MuJoCo 接触，不含任何估计）。"""
        with self.lock:
            out: list[dict[str, Any]] = []
            force = np.zeros(6, dtype=np.float64)
            for i in range(self.data.ncon):
                c = self.data.contact[i]
                mujoco.mj_contactForce(self.model, self.data, i, force)
                g1 = self._geom_names[c.geom1] if c.geom1 >= 0 else ""
                g2 = self._geom_names[c.geom2] if c.geom2 >= 0 else ""
                out.append({
                    "geom1": g1,
                    "geom2": g2,
                    "dist": float(c.dist),
                    "force": float(np.linalg.norm(force[:3])),
                    "pos": np.array(c.pos, dtype=np.float64),
                })
            return out

    def collision_summary(self) -> dict[str, Any]:
        """筛选出"机械臂-环境"碰撞（排除手指-物体的正常抓取接触）。"""
        pairs: list[dict[str, Any]] = []
        for c in self.contacts():
            g1, g2 = c["geom1"], c["geom2"]
            if not g1 or not g2:
                continue
            arm1 = g1.startswith(("l1_", "l2_", "l3_", "l4_", "l5_", "l6_", "base_"))
            arm2 = g2.startswith(("l1_", "l2_", "l3_", "l4_", "l5_", "l6_", "base_"))
            obj1 = g1.startswith(("obj_",))
            obj2 = g2.startswith(("obj_",))
            finger1 = g1.startswith(("fl_", "fr_", "grip_"))
            finger2 = g2.startswith(("fl_", "fr_", "grip_"))
            grasp_contact = (finger1 and obj2) or (finger2 and obj1)
            if grasp_contact:
                continue
            if (arm1 and obj2) or (arm2 and obj1):
                pairs.append({"a": g1, "b": g2, "force": c["force"], "kind": "机械臂-物体"})
            elif (arm1 or finger1 or arm2 or finger2) and (g1 == "table_top" or g2 == "table_top"):
                pairs.append({"a": g1, "b": g2, "force": c["force"], "kind": "机械臂-实验台"})
            elif arm1 and arm2:
                pairs.append({"a": g1, "b": g2, "force": c["force"], "kind": "连杆自碰撞"})
        return {"count": len(pairs), "pairs": pairs}

    def grasp_state(self) -> dict[str, Any]:
        """基于真实接触判断夹爪是否接触到物体（不做位置绑定）。"""
        finger_geoms = {"fl_geo", "fr_geo"}
        touched: set[str] = set()
        force = 0.0
        for c in self.contacts():
            if c["geom1"] in finger_geoms and c["geom2"].startswith("obj_"):
                touched.add(c["geom2"])
                force = max(force, c["force"])
            elif c["geom2"] in finger_geoms and c["geom1"].startswith("obj_"):
                touched.add(c["geom1"])
                force = max(force, c["force"])
        touched_objects = sorted(touched)
        # 几何名 obj_<object_id>
        ids = [t[len("obj_"):] for t in touched_objects]
        return {
            "contact": len(ids) > 0,
            "object_ids": ids,
            "force_n": float(force),
            "opening_m": self.current_gripper_opening(),
        }

    def display_model(self) -> dict[str, Any]:
        """导出用于 3D 显示的几何清单（类型/尺寸/相对位姿/颜色），几何直接来自 MuJoCo 模型。"""
        type_map = {
            int(mujoco.mjtGeom.mjGEOM_BOX): "box",
            int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
            int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
            int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
            int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): "ellipsoid",
            int(mujoco.mjtGeom.mjGEOM_PLANE): "plane",
            int(mujoco.mjtGeom.mjGEOM_MESH): "mesh",
        }
        skip_prefixes = ("floor", "leggeo_")
        bodies: list[dict[str, Any]] = []
        with self.lock:
            for bid in range(1, self.model.nbody):
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body{bid}"
                parent = int(self.model.body_parentid[bid])
                geoms = []
                for gid in range(self.model.ngeom):
                    if int(self.model.geom_bodyid[gid]) != bid:
                        continue
                    gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom{gid}"
                    if gname.startswith(skip_prefixes):
                        continue
                    gtype = type_map.get(int(self.model.geom_type[gid]), "box")
                    matid = int(self.model.geom_matid[gid])
                    rgba = (self.model.mat_rgba[matid] if matid >= 0
                            else self.model.geom_rgba[gid])
                    matname = (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, matid)
                               if matid >= 0 else "")
                    geoms.append({
                        "name": gname,
                        "type": gtype,
                        "size": [float(v) for v in self.model.geom_size[gid]],
                        "pos": [float(v) for v in self.model.geom_pos[gid]],
                        "quat": [float(v) for v in self.model.geom_quat[gid]],
                        "rgba": [float(v) for v in rgba],
                        "material": matname or "",
                        "contype": int(self.model.geom_contype[gid]),
                    })
                bodies.append({"id": bid, "name": name, "parent": parent, "geoms": geoms})
        return {"bodies": bodies}

    def bodies_snapshot(self) -> list[dict[str, Any]]:
        """当前各刚体的世界位姿（前端只做显示，不做物理计算）。"""
        out: list[dict[str, Any]] = []
        with self.lock:
            for bid in range(1, self.model.nbody):
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body{bid}"
                out.append({
                    "name": name,
                    "pos": [float(v) for v in self.data.xpos[bid]],
                    "quat": [float(v) for v in self.data.xquat[bid]],
                })
        return out

    def snapshot(self) -> dict[str, Any]:
        """完整的结构化状态快照（WebSocket 与前端都使用这一份）。"""
        with self.lock:
            pos, mat = self.tcp_pose()
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, mat.flatten())
            joints = []
            for i, name in enumerate(JOINT_NAMES):
                joints.append({
                    "name": name,
                    "pos": float(self.data.qpos[self._joint_qpos_adr[name]]),
                    "vel": float(self.data.qvel[self._joint_dof_adr[name]]),
                    "target": float(self.data.ctrl[self._actuator_index[f"aJ{i + 1}"]]),
                    "limit_min": JOINT_LIMITS_RAD[name][0],
                    "limit_max": JOINT_LIMITS_RAD[name][1],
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
            tcp = [float(v) for v in pos]
            tcp_quat = [float(v) for v in quat]
            roll, pitch, yaw = quat_to_euler_xyz(quat)
            grip = float(np.mean([
                self.data.qpos[self._joint_qpos_adr["finger_left"]],
                self.data.qpos[self._joint_qpos_adr["finger_right"]],
            ]))
            return {
                "sim_time": float(self.data.time),
                "step": int(self.step_count),
                "paused": bool(self.paused),
                "joints": joints,
                "gripper": {"opening_m": float((FINGER_CLOSED - grip) * 2.0),
                            "command_m": float(self.current_gripper_command())},
                "tcp": {"pos": tcp, "quat": tcp_quat, "euler": [roll, pitch, yaw]},
                "objects": objects,
                "bodies": self.bodies_snapshot(),
                "collision": self.collision_summary(),
                "grasp": self.grasp_state(),
            }
