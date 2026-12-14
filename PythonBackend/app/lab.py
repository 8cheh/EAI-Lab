"""实验室门面（Laboratory）：把仿真、视觉、示教、训练、回放、科研数据串起来。

API 层（REST/WebSocket）与节点引擎都只调用这里的方法；所有方法都操作同一份
MuJoCo 状态。出错时抛出带 code/message 的异常，由 API 层转成结构化错误。
"""
from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import MODEL_DIR, SETTINGS
from .data.db import Database, get_db
from .data.medals import MedalService
from .demonstration.recorder import DemonstrationRecorder
from .flows.engine import FlowEngine
from .replay.store import ReplayStore
from .robot.controller import GRIPPER_OPEN_M
from .simulation.assets_loader import discover_robots, load_robot_profile
from .simulation.engine import SimulationEngine
from .simulation.math3d import mat_to_quat
from .simulation.model_builder import CAMERA_NAMES, robot_metadata
from .simulation.scene import (
    COLOR_NAMES_ZH,
    KIND_NAMES_ZH,
    ObjectSpec,
    SceneSpec,
    ZoneSpec,
    build_preset,
    COLOR_RGB,
    DEFAULT_SIZE,
)
from .simulation.simulator import HOME_QPOS, Simulator, euler_xyz_to_quat

DOWN_EULER = (math.pi, 0.0, 0.0)   # 工具轴朝下的末端姿态（TCP +z → 世界 -z）


class LabError(RuntimeError):
    def __init__(self, message: str, *, code: str = "lab_error", detail: dict | None = None):
        super().__init__(message)
        self.code = code
        self.detail = detail or {}

    def payload(self) -> dict[str, Any]:
        return {"ok": False, "error": {"message": str(self), "code": self.code, "detail": self.detail}}


class Laboratory:
    def __init__(self, *, scene_name: str = "basic", realtime: bool = True,
                 start_engine: bool = True, db: Database | None = None) -> None:
        self.lock = threading.RLock()
        self.db = db or get_db()
        self.scene = build_preset(scene_name)
        self.engine = SimulationEngine(self.scene, control_hz=SETTINGS.sim_control_hz,
                                       physics_dt=SETTINGS.sim_physics_dt,
                                       realtime=realtime, state_hz=SETTINGS.state_hz)
        self.medals = MedalService(self.db)
        self.recorder = DemonstrationRecorder(self.engine)
        self.replays = ReplayStore(self.db)
        self.flows = FlowEngine(self)
        self.script_runner = None  # 由 API 层注入（需要 WS 广播回调）
        self.started_at = time.time()
        self.low_end_mode = SETTINGS.low_end_mode
        self.stats: dict[str, int] = {
            "fk_calls": 0, "ik_calls": 0, "ik_success": 0, "trajectories": 0,
            "grasps": 0, "places": 0, "stacks": 0, "detections": 0,
            "depth_locations": 0, "vision_grasps": 0, "demos": 0, "trains": 0,
            "model_loads": 0, "inferences": 0, "benchmarks": 0,
        }
        self._vision_detector = None
        self._loaded_policy = None          # {"runner": PolicyRunner, "model": {...}}
        self._trainer = None
        self._training_finalized: set[int] = set()
        self._rl = None                     # RLTrainer（强化学习，独立于 BC 训练器）
        self._rl_commit_cache: dict[str, Any] | None = None
        self._bench_streak: dict[str, int] = {}
        self._bench_best: dict[str, float] = {}
        self._last_trajectory: Any = None   # 最近一次规划出的 Trajectory，供「按规划执行」复用
        self._inferring = False              # 策略推理进行中：禁止改场景
        self._last_pick: dict[str, Any] | None = None
        self._last_vision: dict[str, Any] | None = None
        self._grasp_check: dict[str, Any] | None = None
        self._engine_events: list[dict[str, Any]] = []
        self.engine.add_event_listener(self._on_engine_event)
        self.engine.controller.add_listener(self._on_controller_event)
        if start_engine:
            self.engine.start()
        self.db.log("info", "lab", f"实验室启动，场景 {scene_name}")

    # --------------------------------------------------------------- 内部
    @property
    def controller(self):
        """便捷别名：节点流程/外部代码可直接拿到底层控制器。"""
        override = getattr(self, "_controller_override", None)
        return override if override is not None else self.engine.controller

    @controller.setter
    def controller(self, value):
        # 允许测试或扩展替换控制器（默认仍指向 engine.controller）
        self._controller_override = value

    def _on_engine_event(self, evt: dict[str, Any]) -> None:
        if evt.get("level") in ("warn", "error"):
            self._engine_events.append(evt)
            if len(self._engine_events) > 200:
                self._engine_events.pop(0)

    def _on_controller_event(self, event: str, payload: dict[str, Any]) -> None:
        if event == "motion_start" and payload.get("kind") in ("joint", "cartesian", "velocity"):
            self.stats["trajectories"] += 1
            self.medals.award("first_robot_control")
            self.medals.award("first_trajectory")


    def _ensure_scene_mutable(self) -> None:
        if self._inferring:
            raise LabError("策略推理进行中，暂不可修改场景", code="conflict")

    def shutdown(self) -> None:
        for fn in (
            lambda: self.flows.stop(),
            lambda: self.script_runner.stop() if self.script_runner is not None else None,
            lambda: self._trainer.stop() if self._trainer is not None else None,
            lambda: self._rl.stop() if self._rl is not None else None,
            lambda: self.recorder.cancel() if self.recorder.status().get("recording") else None,
        ):
            try:
                fn()
            except Exception:
                pass
        self.engine.stop()
        try:
            self.db.log("info", "lab", "实验室关闭")
        except Exception:
            pass

    # --------------------------------------------------------------- 状态
    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "status": "running",
            "server_version": SETTINGS.server_version,
            "protocol_version": SETTINGS.protocol_version,
            "sim": {
                "running": self.engine.running,
                "paused": self.engine.sim.paused,
                "control_hz": self.engine.control_hz,
                "physics_dt": self.engine.sim.physics_dt,
                "scene": self.scene.name,
                "objects": len(self.scene.objects),
                "uptime_s": time.time() - self.started_at,
            },
            "low_end_mode": self.low_end_mode,
            "features": {
                "vision": self._vision_available(),
                "learning": self._learning_available(),
            },
        }

    def _vision_available(self) -> bool:
        try:
            from .vision.detector import VisionDetector  # noqa: F401
            return True
        except Exception:
            return False

    def _learning_available(self) -> bool:
        try:
            import torch  # noqa: F401
            from .learning.trainer import BCTrainer  # noqa: F401
            return True
        except Exception:
            return False

    def robot_model(self) -> dict[str, Any]:
        sim = self.engine.sim
        cam_names = list(sim.binding.camera_ids.keys()) or list(CAMERA_NAMES)
        intrinsic: dict[str, Any] = {}
        for cam in cam_names:
            try:
                intrinsic[cam] = self.engine.camera_intrinsics(
                    cam, SETTINGS.default_vision_width, SETTINGS.default_vision_height)
            except Exception:
                intrinsic[cam] = {}
        return {
            "robot": robot_metadata(sim.profile, sim.model),
            "display": sim.display_model(scene_revision=self.engine.scene_revision),
            "cameras": intrinsic,
            "scene": sim.scene.to_dict(),
            "scene_revision": self.engine.scene_revision,
        }

    def list_robots(self) -> list[dict[str, Any]]:
        return discover_robots()

    def load_robot(self, profile_id_or_path: str) -> dict[str, Any]:
        with self.lock:
            self._ensure_scene_mutable()
            try:
                profile = load_robot_profile(profile_id_or_path)
            except Exception as exc:
                raise LabError(f"加载机器人模型失败：{exc}", code="robot_load_failed") from exc
            try:
                self.engine.load_robot(profile, scene=self.scene)
            except Exception as exc:
                raise LabError(f"装配机器人模型失败：{exc}", code="robot_load_failed") from exc
            self._last_trajectory = None
            self.db.log("info", "robot", f"切换机器人：{profile.name}")
            return self.robot_model()

    def state(self) -> dict[str, Any]:
        snap = self.engine.sim.snapshot()
        snap["scene_revision"] = self.engine.scene_revision
        snap["motion"] = self.engine.controller.state()
        snap["grasp_check"] = self._grasp_check
        snap["last_vision"] = self._last_vision
        markers = self.engine.debug_markers()
        if markers:
            snap["debug_markers"] = markers
        return snap

    # --------------------------------------------------------------- 运动
    @staticmethod
    def _as_float_array(value, name: str, size: int | None = None) -> np.ndarray:
        """把外部传入的数值转成有限浮点数组；任何类型/维度错误都转成中文 LabError。"""
        try:
            arr = np.asarray(value, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise LabError(f"{name} 必须是数字数组：{exc}", code="bad_argument") from exc
        if not np.all(np.isfinite(arr)):
            raise LabError(f"{name} 包含 NaN/Inf", code="bad_argument")
        if size is not None and arr.size != size:
            raise LabError(f"{name} 必须是 {size} 个数，收到 {arr.size} 个", code="bad_argument")
        return arr

    def move_j(self, q, *, speed: float = 1.0, label: str = "关节运动") -> dict[str, Any]:
        dof = self.engine.sim.binding.dof
        q = self._as_float_array(q, "关节角", dof)
        try:
            speed = float(speed)
        except (TypeError, ValueError) as exc:
            raise LabError(f"速度参数必须是数字：{exc}", code="bad_argument") from exc
        if not np.isfinite(speed) or speed <= 0 or speed > 10.0:
            raise LabError(f"速度必须在 (0, 10] 之间，收到 {speed}", code="bad_argument")
        clamped = self.engine.kin.clamp(q)
        if not np.allclose(clamped, q, atol=1e-4):
            self.engine.log("warn", "robot", "目标关节角超出限制，已夹紧到限位内")
        self.engine.controller.move_j(clamped, speed=speed, label=label)
        return self.engine.controller.state()

    def move_l(self, position, *, euler=None, quat=None, speed: float = 0.1,
               label: str = "末端直线运动") -> dict[str, Any]:
        pos = self._as_float_array(position, "目标位置", 3)
        if euler is not None:
            euler = self._as_float_array(euler, "目标姿态（RPY）", 3).tolist()
        if quat is not None:
            qn = self._as_float_array(quat, "目标姿态（四元数）", 4)
            norm = float(np.linalg.norm(qn))
            if norm < 1e-6:
                raise LabError("目标姿态四元数不能为零向量", code="bad_argument")
            quat = (qn / norm).tolist()
        try:
            speed = float(speed)
        except (TypeError, ValueError) as exc:
            raise LabError(f"速度参数必须是数字：{exc}", code="bad_argument") from exc
        try:
            self.engine.controller.move_l(pos, euler=euler, quat=quat, speed=speed, label=label)
        except Exception as exc:
            raise LabError(str(exc), code=getattr(exc, "code", "planning_failed"),
                           detail=getattr(exc, "detail", {})) from exc
        return self.engine.controller.state()

    def jog_joint(self, index: int, delta: float) -> dict[str, Any]:
        dof = self.engine.sim.binding.dof
        if not 0 <= int(index) < dof:
            raise LabError(f"关节索引必须在 0..{dof - 1}，收到 {index}", code="bad_argument")
        d = self._as_float_array([delta], "关节增量", 1)[0]
        return self.engine.controller.jog_joint(int(index), float(d))

    def move_velocity(self, velocities) -> dict[str, Any]:
        dof = self.engine.sim.binding.dof
        v = self._as_float_array(velocities, "关节速度", dof)
        if np.max(np.abs(v)) > 4.0:
            raise LabError("关节速度超过 4 rad/s 的安全上限", code="unsafe_velocity")
        return self.engine.controller.move_velocity(v)

    def gripper(self, opening_m: float) -> dict[str, Any]:
        return self.engine.controller.gripper(float(opening_m))

    def gripper_open(self) -> dict[str, Any]:
        return self.engine.controller.gripper_open()

    def gripper_close(self) -> dict[str, Any]:
        return self.engine.controller.gripper_close()

    def stop(self) -> dict[str, Any]:
        return self.engine.controller.stop()

    def home(self) -> dict[str, Any]:
        return self.move_j(self.engine.sim.profile.default_home_qpos(), speed=1.0, label="回到初始位姿")

    def pause(self, paused: bool = True) -> dict[str, Any]:
        self.engine.set_paused(bool(paused))
        return self.state()

    def reset(self) -> dict[str, Any]:
        self.engine.reset()
        self._grasp_check = None
        return self.state()

    def step(self, n: int = 1) -> dict[str, Any]:
        self.engine.step_manual(int(max(1, min(n, 200))))
        return self.state()

    # ------------------------------------------------------------- 运动学
    def fk(self, q=None) -> dict[str, Any]:
        dof = self.engine.sim.binding.dof
        qq = self.engine.sim.joint_positions() if q is None else self._as_float_array(q, "关节角", dof)
        try:
            out = self.engine.kin.fk_full(qq)
        except Exception as exc:
            raise LabError(f"FK 计算失败：{exc}", code="fk_failed") from exc
        self.stats["fk_calls"] += 1
        self.medals.award("first_fk")
        return out

    def ik(self, position, euler=None, quat=None, seed=None) -> dict[str, Any]:
        dof = self.engine.sim.binding.dof
        pos = self._as_float_array(position, "目标位置", 3)
        if euler is not None:
            euler = self._as_float_array(euler, "目标姿态（RPY）", 3).tolist()
        if quat is not None:
            qn = self._as_float_array(quat, "目标姿态（四元数）", 4)
            norm = float(np.linalg.norm(qn))
            if norm < 1e-6:
                raise LabError("目标姿态四元数不能为零向量", code="bad_argument")
            quat = (qn / norm).tolist()
        seed_q = None if seed is None else self._as_float_array(seed, "IK 种子", dof)
        if seed_q is None:
            seed_q = self.engine.sim.joint_positions()
        res = self.engine.kin.ik(pos, target_euler=euler, target_quat=quat, q_seed=seed_q)
        self.stats["ik_calls"] += 1
        if res.ok:
            self.stats["ik_success"] += 1
            self.medals.award("first_ik")
        else:
            raise LabError(res.message, code="ik_failed", detail=res.to_dict())
        return res.to_dict()

    def plan_joint(self, q, speed: float = 1.0) -> dict[str, Any]:
        from .planning.planning import plan_joint as _plan
        dof = self.engine.sim.binding.dof
        q_from = self.engine.sim.joint_positions()
        traj = _plan(
            q_from,
            self.engine.kin.clamp(self._as_float_array(q, "关节角", dof)),
            speed_scale=speed,
            kin=self.engine.kin,
        )
        self._last_trajectory = traj
        if traj.tcp_path:
            self.engine.set_debug_marker("trajectory", traj.tcp_path)
        return traj.to_summary()

    def plan_cartesian(self, position, euler=None, speed: float = 0.1) -> dict[str, Any]:
        from .planning.planning import plan_cartesian as _plan
        q_from = self.engine.sim.joint_positions()
        try:
            traj = _plan(self.engine.kin, q_from, self._as_float_array(position, "目标位置", 3),
                         target_euler=euler, max_linear_speed=speed)
        except Exception as exc:
            raise LabError(str(exc), code=getattr(exc, "code", "planning_failed"),
                           detail=getattr(exc, "detail", {})) from exc
        self._last_trajectory = traj
        if traj.tcp_path:
            self.engine.set_debug_marker("trajectory", traj.tcp_path)
        return traj.to_summary()

    def execute_last_plan(self) -> dict[str, Any]:
        """执行最近一次规划出的完整轨迹，而不是只下发终点直线插值。"""
        with self.lock:
            traj = self._last_trajectory
            if traj is None:
                raise LabError("没有可执行的轨迹，请先完成一次规划", code="no_plan")
            dof = self.engine.sim.binding.dof
            q_now = self.engine.sim.joint_positions()
            start_q = np.asarray(traj.waypoints[0], dtype=np.float64).reshape(dof)
            drift = float(np.max(np.abs(start_q - q_now)))
            if drift > 0.10:
                raise LabError(
                    "机械臂位姿已偏离规划起点（%.1f°），请重新规划后再执行" % math.degrees(drift),
                    code="plan_stale", detail={"start_drift_rad": drift})
            self.engine.controller.execute_trajectory(traj)
            return {**traj.to_summary(), "start_drift_rad": drift}

    # --------------------------------------------------------------- 场景
    def get_scene(self) -> dict[str, Any]:
        return self.scene.to_dict()

    def set_scene(self, spec: dict[str, Any] | SceneSpec) -> dict[str, Any]:
        with self.lock:
            self._ensure_scene_mutable()
            try:
                scene = spec if isinstance(spec, SceneSpec) else SceneSpec.from_dict(spec)
            except Exception as exc:
                raise LabError(f"场景配置无效：{exc}", code="bad_scene") from exc
            self.scene = scene
            self.engine.rebuild_scene(scene)
            return self.scene.to_dict()

    def load_preset(self, name: str) -> dict[str, Any]:
        with self.lock:
            self._ensure_scene_mutable()
            try:
                scene = build_preset(name)
            except KeyError as exc:
                raise LabError(str(exc), code="unknown_preset") from exc
            self.scene = scene
            self.engine.rebuild_scene(scene)
            self.db.log("info", "scene", f"加载场景预设 {name}")
            return self.scene.to_dict()

    @staticmethod
    def _finite_float(val: Any, name: str) -> float:
        try:
            f = float(val)
        except (TypeError, ValueError) as exc:
            raise LabError(f"{name} 必须是数值", code="bad_argument") from exc
        if not math.isfinite(f):
            raise LabError(f"{name} 不能为 NaN 或 Inf", code="bad_argument")
        return f

    def add_object(self, kind: str, color: str, x: float, y: float,
                   size: float | None = None) -> dict[str, Any]:
        if kind not in DEFAULT_SIZE:
            raise LabError(f"未知物体类型：{kind}", code="bad_object")
        if color not in COLOR_RGB:
            raise LabError(f"未知颜色：{color}（可选 {list(COLOR_RGB)}）", code="bad_object")
        fx = self._finite_float(x, "x")
        fy = self._finite_float(y, "y")
        sz = DEFAULT_SIZE[kind] if size is None else self._finite_float(size, "size")
        if sz <= 0:
            raise LabError("物体尺寸 size 必须大于 0", code="bad_object")
        hh = 0.025 if kind == "cylinder" else sz / 2.0
        obj = ObjectSpec(name=f"{color}_{kind}", kind=kind, color=color,
                         pos=(fx, fy, hh), size=sz)
        with self.lock:
            self._ensure_scene_mutable()
            spec = self.get_scene()
            spec["objects"].append({**obj.to_dict(), "pos": list(obj.pos)})
            return self.set_scene(spec)

    def remove_object(self, object_id: str) -> dict[str, Any]:
        with self.lock:
            self._ensure_scene_mutable()
            spec = self.get_scene()
            before = len(spec["objects"])
            spec["objects"] = [o for o in spec["objects"] if o.get("object_id") != object_id]
            if len(spec["objects"]) == before:
                raise LabError(f"未找到物体 {object_id}", code="not_found")
            return self.set_scene(spec)

    def move_object(self, object_id: str, pos: list[float]) -> dict[str, Any]:
        """零重编译热更新物体位姿（直接写 MuJoCo freejoint qpos + mj_forward）。"""
        if not isinstance(pos, (list, tuple)) or len(pos) != 3:
            raise LabError("pos 必须是长度为 3 的坐标数组", code="bad_argument")
        p = [self._finite_float(pos[i], f"pos[{i}]") for i in range(3)]
        with self.lock:
            self._ensure_scene_mutable()
            if not self.engine.sim.set_object_pose(object_id, p):
                raise LabError(f"未找到物体 {object_id}", code="not_found")
            # 同步更新 lab.scene 引用（与 sim.scene 保持一致）
            for o in self.scene.objects:
                if o.object_id == object_id:
                    o.pos = (p[0], p[1], p[2])
                    break
            return self.scene.to_dict()

    # --------------------------------------------------------------- 视觉
    def _detector(self):
        if self._vision_detector is None:
            from .vision.detector import VisionDetector
            self._vision_detector = VisionDetector()
        return self._vision_detector

    def capture_rgbd(self, camera: str = "top_cam", width: int | None = None,
                     height: int | None = None, *, with_depth: bool = True) -> dict[str, Any]:
        width = int(width or SETTINGS.default_vision_width)
        height = int(height or SETTINGS.default_vision_height)
        width = max(64, min(width, SETTINGS.vision_max_width))
        height = max(48, min(height, SETTINGS.vision_max_width))
        # 渲染集中在 engine 的专用渲染线程（GL 上下文是线程绑定的）
        return self.engine.render_rgbd(camera, width, height, with_depth=with_depth)

    def detect(self, color: str | None = None, shape: str | None = None,
               camera: str = "top_cam", width: int | None = None,
               height: int | None = None) -> list[dict[str, Any]]:
        if not self._vision_available():
            raise LabError("视觉模块不可用（OpenCV 或 app.vision 未就绪）", code="vision_unavailable")
        frame = self.capture_rgbd(camera, width, height)
        det = self._detector()
        snap = self.engine.sim.snapshot()
        dets = det.detect(frame["rgb"], frame["depth"], frame["intrinsics"],
                          frame["cam_pos"], frame["cam_rot"],
                          ignore_world_points=[snap["tcp"]["pos"]])
        out = [d.to_dict() if hasattr(d, "to_dict") else dict(d) for d in dets]
        if color:
            out = [d for d in out if d.get("color") == color]
        if shape:
            out = [d for d in out if d.get("shape") == shape]
        self.stats["detections"] += 1
        if out:
            self.medals.award("first_detect")
        self._last_vision = {"camera": camera, "count": len(out),
                            "detections": out, "ts": time.time()}
        return out

    def vision_capture(self, camera: str = "top_cam", width: int | None = None,
                       height: int | None = None, detect: bool = True,
                       include_image: bool = True, *, include_depth_image: bool = True,
                       image_format: str = "jpeg") -> dict[str, Any]:
        fmt = (image_format or "jpeg").lower().strip()
        if fmt not in ("jpeg", "jpg", "png"):
            raise LabError("image_format 仅支持 jpeg 或 png", code="bad_argument")
        if fmt == "jpg":
            fmt = "jpeg"
        need_depth = bool(detect or include_depth_image)
        frame = self.capture_rgbd(camera, width, height, with_depth=need_depth)
        result: dict[str, Any] = {
            "camera": camera, "width": frame["width"], "height": frame["height"],
            "intrinsics": frame["intrinsics"], "image_format": fmt,
        }
        if detect and self._vision_available():
            tcp_pos = self.engine.sim.snapshot()["tcp"]["pos"]
            dets = self._detector().detect(
                frame["rgb"], frame["depth"], frame["intrinsics"],
                frame["cam_pos"], frame["cam_rot"],
                ignore_world_points=[tcp_pos],
            )
            result["detections"] = [d.to_dict() if hasattr(d, "to_dict") else dict(d) for d in dets]
            self.stats["detections"] += 1
            if result["detections"]:
                self.medals.award("first_detect")
        else:
            result["detections"] = []
        depth = frame.get("depth")
        if depth is not None:
            dmin = float(np.min(depth[depth > 0])) if np.any(depth > 0) else 0.0
            dmax = float(np.max(depth)) or 1.0
            result["depth_stats"] = {"min_m": dmin, "max_m": dmax,
                                     "valid_ratio": float(np.mean(depth > 0))}
            if include_depth_image:
                import cv2
                norm = np.clip((depth - dmin) / max(dmax - dmin, 1e-6), 0, 1)
                depth_u8 = (norm * 255).astype(np.uint8)
                colored = cv2.applyColorMap(depth_u8, cv2.COLORMAP_JET)
                b64 = _image_b64(colored, fmt)
                result["depth_png_b64"] = b64  # 兼容旧字段名
                result["depth_image_b64"] = b64
        if include_image:
            import cv2
            rgb_bgr = cv2.cvtColor(frame["rgb"], cv2.COLOR_RGB2BGR)
            if result.get("detections"):
                for d in result["detections"]:
                    x, y, w, h = [int(v) for v in d.get("bbox", [0, 0, 0, 0])]
                    cv2.rectangle(rgb_bgr, (x, y), (x + w, y + h), (0, 255, 0), 1)
            b64 = _image_b64(rgb_bgr, fmt)
            result["rgb_png_b64"] = b64  # 兼容旧字段名
            result["rgb_image_b64"] = b64
        return result

    def vision_stream_frame(
        self,
        camera: str = "wrist_cam",
        width: int = 320,
        height: int = 240,
        *,
        quality: int = 80,
        channel: str = "rgb",
    ) -> tuple[bytes, float]:
        """渲染一帧低延迟 JPEG（供 Godot PiP 画中画与 MJPEG 实时预览流）。"""
        import cv2
        w = max(64, min(int(width), SETTINGS.vision_max_width))
        h = max(48, min(int(height), SETTINGS.vision_max_width))
        q = max(30, min(int(quality), 95))
        if channel == "depth":
            frame = self.engine.render_rgbd(camera, w, h)
            depth = frame["depth"]
            dmin = float(np.min(depth[depth > 0])) if np.any(depth > 0) else 0.0
            dmax = float(np.max(depth)) or 1.0
            norm = np.clip((depth - dmin) / max(dmax - dmin, 1e-6), 0.0, 1.0)
            bgr = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
        else:
            frame = self.engine.render_rgb(camera, w, h)
            bgr = cv2.cvtColor(frame["rgb"], cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            raise LabError("JPEG 编码失败", code="encode_failed")
        return buf.tobytes(), float(frame.get("sim_time", 0.0))

    def vision_segmentation(
        self,
        camera: str = "top_cam",
        width: int | None = None,
        height: int | None = None,
        *,
        include_image: bool = True,
    ) -> dict[str, Any]:
        """渲染实例分割图（按 MuJoCo geom id 着色），返回标签映射与像素统计。"""
        w = max(64, min(int(width or SETTINGS.default_vision_width), SETTINGS.vision_max_width))
        h = max(48, min(int(height or SETTINGS.default_vision_height), SETTINGS.vision_max_width))
        res = self.engine.render_segmentation(camera, w, h)
        seg = res["segmentation"]
        obj_ids = seg[:, :, 0]
        uniq, cnts = np.unique(obj_ids, return_counts=True)
        counts = {str(int(k)): int(v) for k, v in zip(uniq, cnts) if int(k) >= 0}
        labels = {str(k): v for k, v in res["labels"].items()}
        out: dict[str, Any] = {
            "camera": camera,
            "width": res["width"],
            "height": res["height"],
            "sim_time": res.get("sim_time", 0.0),
            "intrinsics": res["intrinsics"],
            "labels": labels,
            "counts": counts,
        }
        if include_image:
            # 确定性伪彩色映射：同一 geom id 颜色稳定
            vis = np.zeros((obj_ids.shape[0], obj_ids.shape[1], 3), dtype=np.uint8)
            for gid in uniq:
                ig = int(gid)
                if ig < 0:
                    continue
                mask = obj_ids == ig
                vis[mask, 0] = (ig * 67 + 41) % 210 + 35
                vis[mask, 1] = (ig * 131 + 83) % 210 + 35
                vis[mask, 2] = (ig * 197 + 19) % 210 + 35
            out["seg_png_b64"] = _png_b64(vis)
        return out

    def vision_pointcloud(
        self,
        camera: str = "top_cam",
        width: int | None = None,
        height: int | None = None,
        *,
        stride: int = 4,
        max_depth: float = 3.0,
    ) -> dict[str, Any]:
        """导出世界坐标系下的降采样彩色点云。"""
        w = max(64, min(int(width or SETTINGS.default_vision_width), SETTINGS.vision_max_width))
        h = max(48, min(int(height or SETTINGS.default_vision_height), SETTINGS.vision_max_width))
        step = max(1, min(int(stride), 16))
        pc = self.engine.render_pointcloud(
            camera, w, h, stride=step, max_depth=max(0.2, min(float(max_depth), 10.0))
        )
        return {
            "camera": pc["camera"],
            "width": pc["width"],
            "height": pc["height"],
            "stride": pc["stride"],
            "count": pc["count"],
            "sim_time": pc["sim_time"],
            "intrinsics": pc["intrinsics"],
            "points": np.round(pc["points"], 4).tolist(),
            "colors": pc["colors"].tolist(),
        }

    def _tool_down_quat(self) -> np.ndarray:
        """构造"工具轴朝下、且尽量接近当前姿态"的末端四元数。

        平行夹爪绕工具轴的自由度没有意义，直接套一个固定朝下姿态会让机械臂
        在抓取前多转 180°，本条函数把旋转量降到最小。
        """
        _, mat = self.engine.sim.tcp_pose()
        z_cur = mat[:, 2]
        z_des = np.array([0.0, 0.0, -1.0])
        v = np.cross(z_cur, z_des)
        c = float(np.dot(z_cur, z_des))
        nv = float(np.linalg.norm(v))
        if nv < 1e-8:
            r_align = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
        else:
            vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
            r_align = np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (nv * nv))
        r_new = r_align @ mat
        return mat_to_quat(r_new)

    def vision_pick(self, color: str | None = None, shape: str | None = None,
                    approach_h: float = 0.12, grasp_depth: float = 0.012,
                    camera: str = "top_cam", hint_xy=None) -> dict[str, Any]:
        """视觉引导抓取：真实图像 → 识别 → 三维定位 → IK → 接近 → 夹取 → 抬升 → 校验。

        hint_xy：可选的期望位置（米），在多个同色同形检测中挑选最接近的一个；
        识别本身仍完全来自 RGB-D 图像，hint 只用于消除歧义。
        """
        dets = self.detect(color=color, shape=shape, camera=camera)
        if not dets and hint_xy is None:
            raise LabError(f"视觉未找到目标（颜色={color}, 形状={shape}）", code="not_found")
        if not dets:
            raise LabError("视觉未找到任何候选目标", code="not_found")
        if hint_xy is not None:
            hx, hy = float(hint_xy[0]), float(hint_xy[1])
            dets = sorted(dets, key=lambda d: (d["pos_world"][0] - hx) ** 2 + (d["pos_world"][1] - hy) ** 2)
        target = dets[0]
        pos_world = np.array(target["pos_world"], dtype=np.float64)
        self.stats["depth_locations"] += 1
        self.medals.award("first_depth_locate")

        # 目标物体真实半高（用于计算夹取高度），仍用模型尺寸而非坐标
        obj = self._match_object(target)
        before_snap = self._object_snapshot(obj.object_id) if obj else None
        half_h = 0.02
        if obj is not None:
            half_h = obj.half_height()
        center_z = float(pos_world[2])
        grasp_z = max(0.02, center_z)
        down_quat = self._tool_down_quat()
        self.engine.controller.gripper_open()
        pre_pos = [float(pos_world[0]), float(pos_world[1]), float(grasp_z + approach_h)]
        down_pos = [float(pos_world[0]), float(pos_world[1]), float(grasp_z)]

        ik_pre = self.engine.kin.ik(np.array(pre_pos), target_quat=down_quat,
                                    q_seed=self.engine.sim.joint_positions())
        if not ik_pre.ok:
            raise LabError(f"预抓取位姿 IK 失败：{ik_pre.message}", code="ik_failed",
                           detail=ik_pre.to_dict())
        log: list[str] = []
        try:
            try:
                self.move_l(pre_pos, quat=down_quat, speed=0.12, label="视觉抓取：移动到目标上方")
            except LabError as exc:
                if exc.code not in ("joint_discontinuity", "cartesian_ik_failed"):
                    raise
                # 长距离接近时笛卡尔规划可能遇到 IK 分支切换：退化为关节空间移动
                ik_go = self.engine.kin.ik(np.array(pre_pos), target_quat=down_quat,
                                           q_seed=self.engine.sim.joint_positions())
                if not ik_go.ok:
                    raise
                self.move_j(ik_go.q, speed=0.9, label="视觉抓取：关节空间移动到目标上方")
            self.engine.controller.wait_motion(timeout=25)
            log.append("已到达目标上方")
            self.move_l(down_pos, quat=down_quat, speed=0.05, label="视觉抓取：下降到抓取高度")
            self.engine.controller.wait_motion(timeout=20)
            log.append("已下降到抓取高度")
            self.gripper_close()
            time.sleep(0.5)
            grasp = self.engine.sim.grasp_state()
            lift_pos = [float(pos_world[0]), float(pos_world[1]), float(grasp_z + 0.10)]
            self.move_l(lift_pos, quat=down_quat, speed=0.06, label="视觉抓取：抬升")
            self.engine.controller.wait_motion(timeout=20)
            log.append("已抬升")
        except LabError:
            raise
        except Exception as exc:
            raise LabError(f"视觉抓取运动失败：{exc}", code="motion_failed") from exc

        after = self._object_snapshot(obj.object_id) if obj else None
        before_z = before_snap["pos"][2] if before_snap is not None else (obj.pos[2] if obj else 0.0)
        lifted = False
        if after is not None and obj is not None:
            lifted = (after["pos"][2] - before_z) > 0.02
        self._grasp_check = {
            "contact": bool(grasp.get("contact")),
            "object_ids": grasp.get("object_ids", []),
            "force_n": grasp.get("force_n", 0.0),
            "lifted": lifted,
            "lift_m": (after["pos"][2] - before_z) if (after and obj) else None,
            "ts": time.time(),
        }
        if lifted:
            self.stats["grasps"] += 1
            self.stats["vision_grasps"] += 1
            self.medals.award("first_grasp")
            self.medals.award("first_vision_grasp")
        self._last_pick = {"target": target, "object": obj.to_dict() if obj else None,
                          "grasp_check": self._grasp_check, "log": log}
        return self._last_pick

    def _match_object(self, det: dict[str, Any]) -> ObjectSpec | None:
        """按检测结果匹配物体规格（用于尺寸/名称，不参与识别输出）。"""
        color = det.get("color")
        shape = det.get("shape")
        best: ObjectSpec | None = None
        best_d = 1e9
        wp = np.array(det.get("pos_world", [0, 0, 0]), dtype=np.float64)
        for o in self.scene.objects:
            if o.color != color:
                continue
            d = float(np.linalg.norm(np.array(o.pos, dtype=np.float64) - wp))
            if d < best_d:
                best_d = d
                best = o
        return best if best_d < 0.12 else None

    def _object_snapshot(self, object_id: str) -> dict[str, Any] | None:
        for o in self.engine.sim.snapshot()["objects"]:
            if o["id"] == object_id:
                return o
        return None

    def vision_servo(self, color: str, shape: str | None = None, iterations: int = 4,
                     tolerance: float = 0.01, camera: str = "top_cam") -> dict[str, Any]:
        """简单视觉伺服：用图像反馈迭代缩短末端到目标的像素/空间误差。

        俯视相机在机械臂靠近目标时会被遮挡，此时自动切换到腕部相机继续闭环
        （切换会写入日志与返回结果，不做静默降级）。
        """
        history: list[dict[str, Any]] = []
        cam = camera
        switched = False
        # 先在安全高度做 xy 闭环：夹爪贴着物体时会把俯视/侧视相机全挡住
        tcp0 = np.array(self.engine.sim.snapshot()["tcp"]["pos"])
        safe_z = 0.20
        if float(tcp0[2]) < safe_z - 0.01:
            self.move_l([float(tcp0[0]), float(tcp0[1]), safe_z], speed=0.10,
                        label="视觉伺服：抬升到安全高度")
            self.engine.controller.wait_motion(timeout=20)
            time.sleep(0.2)
        fallback = {"top_cam": ["side_cam", "wrist_cam"], "side_cam": ["wrist_cam"],
                    "wrist_cam": ["side_cam"]}
        for i in range(max(1, min(int(iterations), 14))):
            dets = self.detect(color=color, shape=shape, camera=cam)
            if not dets:
                for alt in fallback.get(cam, []):
                    self.engine.log("warn", "vision",
                                    f"相机 {cam} 看不到目标，切换到 {alt} 继续视觉伺服")
                    dets = self.detect(color=color, shape=shape, camera=alt)
                    if dets:
                        cam = alt
                        switched = True
                        break
            if not dets:
                # 已经推进过若干轮才丢失：返回部分结果并说明原因，而不是整条调用失败
                if history:
                    self.engine.log("warn", "vision",
                                    f"视觉伺服在第 {i} 轮丢失目标（相机 {cam}），返回已完成的收敛记录")
                    return {"converged": False, "lost_target": True,
                            "history": history, "final_error_m": history[-1]["error_m"],
                            "camera_used": cam, "switched_to_wrist": switched,
                            "message": f"目标在第 {i} 轮被遮挡/丢失，未能继续闭环"}
                raise LabError("视觉伺服：目标丢失", code="not_found",
                               detail={"iteration": i, "camera": cam, "switched": switched})
            det = dets[0]
            tcp_pos = np.array(self.engine.sim.snapshot()["tcp"]["pos"])
            target = np.array(det["pos_world"])
            err = float(np.linalg.norm(target[:2] - tcp_pos[:2]))
            history.append({"iteration": i, "error_m": err, "target": target.tolist(),
                            "tcp": tcp_pos.tolist(), "camera": cam})
            if err <= tolerance:
                break
            # 只改正 xy，步长限制在 25 mm，z 保持当前高度
            step = (target[:2] - tcp_pos[:2]) * 0.7
            norm = float(np.linalg.norm(step))
            if norm > 0.04:
                step *= 0.04 / norm
            new_pos = [float(tcp_pos[0] + step[0]), float(tcp_pos[1] + step[1]), float(tcp_pos[2])]
            self.move_l(new_pos, euler=None, speed=0.05, label=f"视觉伺服 {i + 1}")
            self.engine.controller.wait_motion(timeout=15)
            time.sleep(0.1)
        ok = bool(history) and history[-1]["error_m"] <= tolerance
        return {"converged": bool(ok), "lost_target": False, "history": history,
                "final_error_m": history[-1]["error_m"] if history else None,
                "camera_used": cam, "switched_to_wrist": switched}

    # ------------------------------------------------------------- 示教
    def demo_start(self, task: str = "free", meta: dict | None = None) -> dict[str, Any]:
        return self.recorder.start(task=task, meta=meta)

    def demo_pause(self) -> dict[str, Any]:
        return self.recorder.pause()

    def demo_resume(self) -> dict[str, Any]:
        return self.recorder.resume()

    def demo_stop(self, success: bool = False) -> dict[str, Any]:
        info = self.recorder.stop(success=success)
        demo_id = self.db.add_demonstration(
            name=info["name"], task=info["task"], file_path=info["path"],
            n_frames=info["n_frames"], duration_s=info["duration_s"],
            scene=info["scene"], meta=info["meta"], success=success,
        )
        info["id"] = demo_id
        self.stats["demos"] += 1
        self.medals.award("first_demo", note=f"{info['n_frames']} 帧")
        self.db.log("info", "demo", f"示教已保存：{info['name']}")
        return info

    def demo_cancel(self) -> None:
        self.recorder.cancel()

    def demo_status(self) -> dict[str, Any]:
        return self.recorder.status()

    def demos(self) -> list[dict[str, Any]]:
        return self.db.list_demonstrations(limit=SETTINGS.max_demos_listed)

    def demo_delete(self, demo_id: int) -> dict[str, Any]:
        demo = self.db.delete_demonstration(demo_id)
        if demo is None:
            raise LabError(f"示教 {demo_id} 不存在", code="not_found")
        try:
            Path(demo["file_path"]).unlink(missing_ok=True)
        except Exception:
            pass
        return {"deleted": demo_id}

    # ------------------------------------------------------------- 训练
    def training_start(self, demo_ids: list[int], config: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self._learning_available():
            raise LabError("PyTorch 或 app.learning 不可用，无法训练", code="learning_unavailable")
        from .learning.trainer import BCTrainer
        if self._trainer is not None and self._trainer.status().get("state") == "running":
            raise LabError("已有训练在进行中", code="busy")
        demos = [d for d in self.db.list_demonstrations(limit=1000) if d["id"] in demo_ids]
        if not demos:
            raise LabError("没有可用的示教数据（请先采集并保存示教）", code="no_data")
        paths = [d["file_path"] for d in demos]
        cfg = dict(config or {})
        cfg.setdefault("epochs", 30)
        cfg.setdefault("batch_size", 64)
        cfg.setdefault("lr", 1e-3)
        cfg.setdefault("val_ratio", 0.2)
        cfg.setdefault("hidden", [256, 256])
        cfg.setdefault("seed", 0)
        run_id = self.db.start_training({"config": cfg, "demo_ids": demo_ids})
        self._trainer = BCTrainer(paths, cfg, on_progress=self._on_training_progress)
        self._trainer._run_id = run_id
        self._trainer.demo_ids = list(demo_ids)
        self._trainer._config_snapshot = dict(cfg)
        self._trainer.start()
        self.stats["trains"] += 1
        self.db.log("info", "training", f"开始行为克隆训练：{len(paths)} 段示教，{cfg['epochs']} epochs")
        return {"run_id": run_id, "demo_count": len(paths), "config": cfg}

    def _on_training_progress(self, payload: dict[str, Any]) -> None:
        self._training_progress = payload

    def training_status(self) -> dict[str, Any]:
        if self._trainer is None:
            return {"state": "idle", "epoch": 0, "epochs": 0, "curve": []}
        st = self._trainer.status()
        run_id = getattr(self._trainer, "_run_id", 0) or 0
        if (
            st.get("state") in ("failed", "stopped")
            and not st.get("model_path")
            and run_id
            and run_id not in self._training_finalized
        ):
            try:
                self.db.finish_training(
                    run_id,
                    status=str(st.get("state")),
                    curve=st.get("curve", []),
                    train_loss=st.get("train_loss"),
                    val_loss=st.get("val_loss"),
                    error=st.get("message") or ("训练未产出模型" if st.get("state") == "failed" else "训练停止"),
                )
            finally:
                self._training_finalized.add(run_id)
        return st

    def training_stop(self) -> dict[str, Any]:
        if self._trainer is None:
            return {"state": "idle"}
        self._trainer.stop()
        # 等训练线程真正收尾（最多 3 秒），让调用方拿到终态而不是 running
        t0 = time.time()
        while time.time() - t0 < 3.0:
            st = self._trainer.status()
            if st.get("state") != "running":
                break
            time.sleep(0.1)
        st = self._trainer.status()
        run_id = getattr(self._trainer, "_run_id", 0) or 0
        if run_id and run_id not in self._training_finalized:
            try:
                self.db.finish_training(run_id, status="stopped",
                                        curve=st.get("curve", []),
                                        train_loss=st.get("train_loss"),
                                        val_loss=st.get("val_loss"),
                                        error="用户停止训练")
            finally:
                self._training_finalized.add(run_id)
            self.db.log("warn", "training", f"训练被停止（run {run_id}），已写入训练记录")
        return st

    def training_commit(self) -> dict[str, Any]:
        """训练结束后把结果写入数据库与模型列表（由前端在轮询到 done 后显式调用）。"""
        if self._trainer is None:
            raise LabError("没有训练任务", code="not_found")
        st = self._trainer.status()
        if st.get("state") == "running":
            raise LabError("训练仍在进行", code="busy")
        # 幂等：同一个 trainer 重复 commit 直接返回上一次结果，不重复建模型
        prev = getattr(self, "_last_commit", None)
        if prev is not None and prev.get("trainer") is self._trainer:
            return prev["result"]
        # BCTrainer 的完整结果在 result()；status() 顶层也有 model_path/loss（兼容两种）
        result = self._trainer.result() or {}
        model_path = result.get("model_path") or st.get("model_path")
        run_id = getattr(self._trainer, "_run_id", 0) or 0
        if not model_path:
            if run_id and run_id not in self._training_finalized:
                try:
                    self.db.finish_training(run_id, status="failed",
                                            curve=st.get("curve", []),
                                            train_loss=st.get("train_loss"),
                                            val_loss=st.get("val_loss"),
                                            error=st.get("message") or "训练未产出模型")
                finally:
                    self._training_finalized.add(run_id)
            raise LabError(
                f"训练未产出模型（state={st.get('state')}）：{st.get('message') or '未保存权重'}",
                code="no_model",
            )
        train_loss = result.get("train_loss", st.get("train_loss"))
        val_loss = result.get("val_loss", st.get("val_loss"))
        epochs = result.get("epochs", st.get("epochs"))
        curve = result.get("curve") or st.get("curve", [])
        model_id = self.db.add_model(
            name=Path(model_path).stem, path=model_path, kind="bc",
            meta={"config": getattr(self._trainer, "_config_snapshot", None),
                  "obs_dim": result.get("obs_dim"), "act_dim": result.get("act_dim"),
                  "n_train": result.get("n_train"), "n_val": result.get("n_val"),
                  "curve_points": len(curve),
                  "demo_ids": list(getattr(self._trainer, "demo_ids", []) or [])},
            train_loss=train_loss, val_loss=val_loss, epochs=epochs,
        )
        run_id = getattr(self._trainer, "_run_id", 0) or 0
        if run_id:
            self.db.finish_training(run_id, status=st.get("state", "done"), curve=curve,
                                    train_loss=train_loss, val_loss=val_loss,
                                    model_id=model_id)
            self._training_finalized.add(run_id)
        note = f"val_loss={val_loss:.5f}" if isinstance(val_loss, (int, float)) else ""
        self.medals.award("first_bc_train", note=note)
        self.db.log("info", "training", f"训练完成，模型已保存：{model_path}")
        out = {"saved": True, "model_id": model_id, "model_path": model_path,
               "train_loss": train_loss, "val_loss": val_loss, "epochs": epochs,
               "curve_points": len(curve), "result": result}
        self._last_commit = {"trainer": self._trainer, "result": out}
        return out

    def training_runs(self) -> list[dict[str, Any]]:
        return self.db.list_training_runs(limit=50)

    # ------------------------------------------------------------- 强化学习
    RL_TASKS = [
        {"id": "reach", "name": "末端到达", "desc": "随机目标点，PPO 学习六关节增量控制使 TCP 到达目标（1.5 cm 内）"},
        {"id": "push", "name": "物体推动", "desc": "把立方体推到随机目标区（3 cm 内），PPO 学习推动策略"},
    ]

    def rl_tasks(self) -> list[dict[str, Any]]:
        return [dict(t) for t in self.RL_TASKS]

    def rl_start(self, task: str = "reach", config: dict[str, Any] | None = None,
                 seed: int = 0) -> dict[str, Any]:
        from .learning.rl import OBS_DIM, RECOMMENDED_CONFIG, RLTrainer
        if task not in OBS_DIM:
            raise LabError(f"未知 RL 任务：{task}（可选 {sorted(OBS_DIM)}）", code="unknown_task")
        if self._rl is not None and self._rl.state == "running":
            raise LabError("强化学习训练已在运行", code="busy")
        rec = dict(RECOMMENDED_CONFIG)
        cfg = dict(config or {})
        # 默认采用实测能收敛的推荐配置；显式传入的字段优先
        if "env" not in cfg:
            cfg["env"] = dict(rec.get("env") or {})
        for key in ("lr", "lr_final_scale", "entropy_coef"):
            if key not in cfg and key in rec:
                cfg[key] = rec[key]
        cfg.setdefault("total_updates", int(rec.get("total_updates", 600)))
        trainer = RLTrainer(task=task, config=cfg, seed=int(seed))
        self._rl = trainer
        self._rl_commit_cache = None
        trainer.start()
        self.db.log("info", "rl", f"开始强化学习训练：{task}（{trainer.config.get('total_updates')} updates）")
        return trainer.status()

    def rl_status(self) -> dict[str, Any]:
        if self._rl is None:
            return {"state": "idle", "task": None, "update": 0, "total_updates": 0,
                    "curve": [], "message": "尚未开始强化学习训练", "eval": None}
        return self._rl.status()

    def rl_stop(self) -> dict[str, Any]:
        if self._rl is None:
            return self.rl_status()
        st = self._rl.stop()
        self.db.log("warn", "rl", "请求停止强化学习训练")
        return st

    def rl_commit(self) -> dict[str, Any]:
        if self._rl is None:
            raise LabError("尚未开始强化学习训练", code="no_model")
        res = self._rl.result() or {}
        model_path = res.get("model_path")
        if not model_path:
            raise LabError(
                f"强化学习未产出模型（state={self._rl.state}）：{self._rl.status().get('message') or '训练未完成'}",
                code="no_model",
            )
        if self._rl_commit_cache is not None and self._rl_commit_cache.get("model_path") == model_path:
            return self._rl_commit_cache
        st = self._rl.status()
        ev = res.get("eval") or {}
        model_id = self.db.add_model(
            name=Path(model_path).stem, path=str(model_path), kind="rl",
            meta={"task": res.get("task"), "obs_dim": st.get("obs_dim"),
                  "act_dim": st.get("act_dim"), "curve_points": len(res.get("curve", [])),
                  "eval": ev, "config": res.get("config")},
            epochs=int(st.get("update", 0)),
        )
        success = bool(float(ev.get("success_rate", 0.0)) > 0.5)
        try:
            duration = float(st.get("elapsed_s", 0.0))
        except (TypeError, ValueError):
            duration = 0.0
        self.db.add_benchmark(f"rl_{res.get('task', 'reach')}", success, duration, None,
                              {"eval": ev, "model_id": model_id,
                               "curve_tail": (res.get("curve") or [])[-3:],
                               "total_updates": st.get("total_updates")})
        note = f"eval 成功率={float(ev.get('success_rate', 0.0)) * 100:.0f}%"
        self.db.log("info", "rl", f"强化学习模型已保存：{model_path}（{note}）")
        out = {"saved": True, "model_id": model_id, "model_path": str(model_path),
               "task": res.get("task"), "eval": ev,
               "curve_points": len(res.get("curve", [])),
               "total_updates": st.get("total_updates"), "note": note}
        self._rl_commit_cache = out
        return out

    def rl_infer(self, model_id: int | None = None, episodes: int = 10) -> dict[str, Any]:
        """加载已登记的 RL 模型，在 RLEnv 里真跑若干个新回合评估（不是读缓存）。"""
        from .learning.rl import RLEnv, evaluate_policy, load_policy
        rec = self._rl_policy_record(model_id)
        policy = load_policy(rec["path"])
        env = RLEnv(task=str((rec.get("meta") or {}).get("task", "reach")),
                    config={"max_episode_steps": 400}, seed=int(time.time()) % 100000)
        result = evaluate_policy(env, lambda obs: policy.act(obs), episodes=max(1, min(int(episodes), 50)))
        self.stats["inferences"] += 1
        self.db.add_benchmark(f"rl_eval_{env.task}", bool(result.get("success_rate", 0.0) > 0.5),
                              float(result.get("mean_length", 0.0)) * 0.01, None,
                              {"eval": result, "model_id": rec["id"]})
        self.db.log("info", "rl", f"RL 模型 {rec['name']} 评估：成功率 {result.get('success_rate')}")
        return {"model_id": rec["id"], "model": rec["name"], "task": env.task, "eval": result}

    def _rl_policy_record(self, model_id: int | None = None) -> dict[str, Any]:
        rec = None
        if model_id is not None:
            rec = self.db.get_model(int(model_id))
        else:
            rec = next((m for m in self.db.list_models(limit=500) if m.get("kind") == "rl"), None)
        if rec is None:
            raise LabError("模型库里还没有 RL 模型（先用 /api/rl/commit 保存）", code="not_found")
        if not Path(rec["path"]).exists():
            raise LabError(f"RL 模型文件不存在：{rec['path']}", code="not_found")
        return rec

    def rl_play(self, model_id: int | None = None, steps: int = 500,
                record: bool = True) -> dict[str, Any]:
        """把 RL 策略接到实时 MuJoCo 仿真上：机械臂在 3D 视图里真实地追随机目标点。

        观测来自实时 snapshot（observation_from_snapshot），动作为关节增量，
        成功判定与训练一致：TCP 到目标 ≤ 2 cm。全程记录回放帧供训练回放页查看。
        """
        from .learning.rl import observation_from_snapshot, load_policy
        rec = self._rl_policy_record(model_id)
        task = str((rec.get("meta") or {}).get("task", "reach"))
        if task != "reach":
            raise LabError(f"实时演示目前只支持 reach（模型任务是 {task}）", code="unsupported")
        policy = load_policy(rec["path"])
        snap = self.engine.sim.snapshot()
        tcp0 = np.asarray(snap["tcp"]["pos"], dtype=np.float64)
        rng = np.random.default_rng(int(time.time()) % 100000)
        target = np.array([float(rng.uniform(0.28, 0.50)), float(rng.uniform(-0.18, 0.18)),
                           float(rng.uniform(0.12, 0.26))])
        if self.engine.controller.is_moving():
            self.engine.controller.stop()
        was_paused = bool(self.engine.sim.paused)
        self.engine.sim.set_paused(True)
        frames: list[dict[str, Any]] = []
        max_steps = max(50, min(int(steps), 1500))
        steps_run = 0
        success = False
        final_dist = float(np.linalg.norm(tcp0 - target))
        t_sim0 = float(self.engine.sim.snapshot()["sim_time"])
        t0 = time.time()
        self.engine.set_debug_marker("rl_target", target.tolist())
        try:
            for i in range(max_steps):
                snap = self.engine.sim.snapshot()
                obs = observation_from_snapshot(snap, target, task="reach")
                action = np.asarray(policy.act(obs), dtype=np.float64).reshape(-1)
                q = np.asarray([j["pos"] for j in snap["joints"]], dtype=np.float64)
                q_target = q + np.clip(action[:6], -1.0, 1.0) * 0.08
                grip = float(snap["gripper"]["opening_m"])
                self.engine.controller.apply_direct(q_target, grip)
                self.engine.sim.step_once(force=True)
                steps_run += 1
                snap = self.engine.sim.snapshot()
                if i % 2 == 0:
                    frames.append({
                        "t": round(float(snap["sim_time"]) - t_sim0, 5),
                        "q": [j["pos"] for j in snap["joints"]],
                        "qd": [j["vel"] for j in snap["joints"]],
                        "tcp": snap["tcp"],
                        "gripper": snap["gripper"]["opening_m"],
                        "action_q": [float(v) for v in q_target],
                        "action_gripper": grip,
                        "objects": [{"id": o["id"], "name": o["name"], "pos": o["pos"],
                                     "quat": o["quat"]} for o in snap["objects"]],
                        "bodies": snap.get("bodies", []),
                        "obs": [float(v) for v in obs],
                        "model_action": [float(v) for v in action],
                    })
                tcp = np.asarray(snap["tcp"]["pos"], dtype=np.float64)
                final_dist = float(np.linalg.norm(tcp - target))
                if final_dist <= 0.02:
                    success = True
                    break
                time.sleep(0.012)   # 让 3D 视图/状态推送跟得上，动作可见
        finally:
            self.engine.clear_debug_marker("rl_target")
            self.engine.sim.set_paused(was_paused)
        replay = None
        if record and frames:
            replay = self.replays.save(f"RL 实时演示 · {rec['name']}", frames,
                                       {"model_id": rec["id"], "task": task,
                                        "target": target.tolist(), "success": success,
                                        "final_distance_m": final_dist})
        self.db.add_benchmark("rl_play_reach", success, time.time() - t0, final_dist,
                              {"model_id": rec["id"], "target": target.tolist(),
                               "steps": steps_run, "replay_id": (replay or {}).get("id")})
        self.db.log("info", "rl",
                    f"RL 实时演示：{'成功' if success else '未达标'}，末端误差 {final_dist * 1000:.1f} mm")
        return {"model_id": rec["id"], "model": rec["name"], "task": task,
                "success": success, "final_distance_m": final_dist,
                "target": target.tolist(), "steps": steps_run,
                "elapsed_s": time.time() - t0, "replay": replay}

    # ------------------------------------------------------------- 模型
    def models(self) -> list[dict[str, Any]]:
        return self.db.list_models()

    def model_load(self, model_id: int) -> dict[str, Any]:
        if not self._learning_available():
            raise LabError("PyTorch 不可用，无法加载模型", code="learning_unavailable")
        rec = self.db.get_model(model_id)
        if rec is None:
            raise LabError(f"模型 {model_id} 不存在", code="not_found")
        if rec.get("kind") == "rl":
            raise LabError("该模型为 RL 强化学习策略，请在“AI 训练 → 强化学习”中评估或演示",
                           code="wrong_model_kind")
        from .learning.inference import PolicyRunner
        runner = PolicyRunner(rec["path"])
        self._loaded_policy = {"runner": runner, "model": rec}
        self.stats["model_loads"] += 1
        self.medals.award("first_model_load", note=rec["name"])
        self.db.log("info", "model", f"已加载模型 {rec['name']}")
        return {"model_id": model_id, "name": rec["name"], "path": rec["path"],
                "val_loss": rec.get("val_loss"), "train_loss": rec.get("train_loss"),
                "obs_dim": getattr(runner, "obs_dim", None), "act_dim": getattr(runner, "act_dim", None)}

    def model_infer(self, steps: int = 200, hz: float = 10.0,
                    model_id: int | None = None, record: bool = True) -> dict[str, Any]:
        """用加载好的策略真实控制机械臂执行一个回合，并记录逐帧回放数据。

        时间尺度：策略按 ``hz`` 频率给出动作，每个动作保持 ``1/hz`` 秒仿真时间
        （与 100 Hz 示教数据的时间尺度一致），期间物理照常推进（暂停用 force 步进）。
        日志与回放的 ``t`` 都是仿真时间，不是墙钟。
        """
        if model_id is not None:
            self.model_load(model_id)
        if self._loaded_policy is None:
            raise LabError("尚未加载模型，请先加载或训练一个模型", code="no_model")
        if not self._learning_available():
            raise LabError("PyTorch 不可用", code="learning_unavailable")
        with self.lock:
            if self._inferring:
                raise LabError("已有策略推理在进行中", code="conflict")
            self._inferring = True
        was_paused = False
        sim = self.engine.sim
        try:
            runner = self._loaded_policy["runner"]
            controller = self.engine.controller
            if controller.is_moving():
                controller.stop()
            was_paused = bool(sim.paused)
            sim.set_paused(True)
            t_sim0 = float(sim.data.time)
            init_objects = {o["name"]: (o["id"], np.array(o["pos"])) for o in sim.snapshot()["objects"]}
            scene_name0 = self.scene.name
            object_count0 = len(self.scene.objects)
            frames: list[dict[str, Any]] = []
            max_z: dict[str, float] = {name: float(p[1][2]) for name, p in init_objects.items()}
            steps_per_action = max(1, int(round(self.engine.control_hz / max(hz, 1.0))))
            interval = 1.0 / max(hz, 1.0)
            t0 = time.time()
            max_steps = max(1, min(int(steps), 2000))
            scene_changed = False
            for i in range(max_steps):
                obs = runner.build_obs(sim.snapshot(), runner.joint_names)
                action = np.asarray(runner.act(obs), dtype=np.float64).reshape(-1)
                if action.size < 7:
                    raise LabError(f"策略输出维度不足：{action.shape}", code="bad_model")
                controller.apply_direct(action[:6], float(action[6]))
                for _ in range(steps_per_action):
                    sim.step_once(force=True)
                snap = sim.snapshot()
                for o in snap["objects"]:
                    if o["name"] in max_z:
                        max_z[o["name"]] = max(max_z[o["name"]], float(o["pos"][2]))
                if self.scene.name != scene_name0 or len(self.scene.objects) != object_count0:
                    scene_changed = True
                frames.append({
                    "t": round(float(snap["sim_time"]) - t_sim0, 5),
                    "q": [j["pos"] for j in snap["joints"]],
                    "qd": [j["vel"] for j in snap["joints"]],
                    "tcp": snap["tcp"],
                    "gripper": snap["gripper"]["opening_m"],
                    "action_q": [float(v) for v in action[:6]],
                    "action_gripper": float(np.clip(action[6], 0.0, GRIPPER_OPEN_M)),
                    "objects": [{"id": o["id"], "name": o["name"], "pos": o["pos"], "quat": o["quat"]}
                                for o in snap["objects"]],
                    "bodies": snap.get("bodies", []),
                    "obs": [float(v) for v in obs],
                    "model_action": [float(v) for v in action],
                })
                deadline = t0 + interval * (i + 1)
                remaining = deadline - time.time()
                if remaining > 0:
                    time.sleep(remaining)
            final_objects = {o["name"]: (o["id"], np.array(o["pos"])) for o in sim.snapshot()["objects"]}
            moved: dict[str, Any] = {}
            lifted: dict[str, Any] = {}
            on_table: dict[str, Any] = {}
            for name, (_oid, p0) in init_objects.items():
                if name in final_objects:
                    p1 = final_objects[name][1]
                    moved[name] = float(np.linalg.norm(p1 - p0))
                    lifted[name] = float(max_z[name] - p0[2])
                    on_table[name] = bool(p1[2] > -0.05)
                else:
                    moved[name] = None
                    lifted[name] = None
                    on_table[name] = None
            lifted_ok = any(v is not None and v > 0.015 and on_table.get(k) is not False
                            for k, v in lifted.items())
            success = bool(lifted_ok and not scene_changed)
            self.stats["inferences"] += 1
            if success:
                self.medals.award("first_model_inference")
            replay = None
            if record and frames:
                replay = self.replays.save(
                    f"策略推理 {self._loaded_policy['model']['name']}", frames,
                    {"model_id": self._loaded_policy["model"]["id"], "success": success,
                     "object_displacement": moved, "object_max_lift": lifted,
                     "steps": len(frames), "hz": hz, "scene_changed": scene_changed},
                )
            self.db.log(
                "info", "inference",
                f"策略推理完成 success={success} steps={len(frames)}",
                {"displacement": moved, "max_lift": lifted, "on_table": on_table,
                 "scene_changed": scene_changed,
                 "model_id": self._loaded_policy["model"]["id"],
                 "elapsed_s": time.time() - t0},
            )
            if scene_changed:
                self.db.log("warn", "inference", "推理期间场景被重建，位移统计已标记为失效")
            return {"steps": len(frames), "success": success, "object_displacement": moved,
                    "object_max_lift": lifted, "on_table": on_table,
                    "scene_changed": scene_changed, "replay": replay,
                    "model": self._loaded_policy["model"]["name"],
                    "sim_duration_s": float(sim.data.time) - t_sim0,
                    "elapsed_s": time.time() - t0}
        finally:
            try:
                sim.set_paused(was_paused)
            except Exception:
                pass
            with self.lock:
                self._inferring = False

    # ------------------------------------------------------------- 回放
    def replay_list(self) -> list[dict[str, Any]]:
        return self.replays.list()

    def replay_frames(self, replay_id: int, start: int = 0, count: int = 300) -> dict[str, Any]:
        r = self.db.get_replay(replay_id)
        if r is not None:
            data = self.replays.read_frames(r["file_path"], start=start, count=count)
            data["meta"] = r
            return data
        raise LabError(f"回放 {replay_id} 不存在", code="not_found")

    # ------------------------------------------------------------- 节点
    def flow_save(self, name: str, graph: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(graph, dict):
            raise LabError("流程图必须是 JSON 对象", code="bad_argument")
        name = str(name).strip()
        if not name:
            raise LabError("流程名称不能为空", code="bad_argument")
        if len(name) > 120 or any(ch in name for ch in '\\/:*?"<>|'):
            raise LabError("流程名称不能包含路径字符或超过 120 字符", code="bad_argument")
        errors = self.flows.validate(graph)
        flow_id = self.db.save_flow(name, graph)
        return {"id": flow_id, "name": name, "errors": errors}

    def flow_list(self) -> list[dict[str, Any]]:
        return self.db.list_flows()

    def flow_get(self, name: str) -> dict[str, Any]:
        rec = self.db.get_flow(name)
        if rec is None:
            raise LabError(f"流程 {name} 不存在", code="not_found")
        return rec

    def flow_delete(self, name: str) -> dict[str, Any]:
        return {"deleted": self.db.delete_flow(name)}

    def flow_run(self, graph: dict[str, Any] | None = None, name: str | None = None) -> dict[str, Any]:
        if graph is not None and not isinstance(graph, dict):
            raise LabError("流程图必须是 JSON 对象", code="bad_argument")
        if graph is None:
            if name is None:
                raise LabError("必须提供流程图或流程名", code="bad_argument")
            graph = self.flow_get(name)["json"]
        return self.flows.start(graph)

    def flow_stop(self) -> dict[str, Any]:
        return self.flows.stop()

    def flow_status(self) -> dict[str, Any]:
        return self.flows.status()

    def flow_to_python(self, graph: dict[str, Any]) -> dict[str, Any]:
        try:
            code = self.flows.to_python(graph)
        except Exception as exc:
            raise LabError(f"流程转 Python 失败：{exc}", code="bad_argument") from exc
        return {"code": code}

    # ------------------------------------------------------------ 实验记录
    def create_experiment(self, name: str, notes: str = "", params: dict | None = None) -> dict[str, Any]:
        exp_id = self.db.create_experiment(name, self.get_scene(), params, notes)
        return {"id": exp_id, "name": name}

    def experiments(self) -> list[dict[str, Any]]:
        return self.db.list_experiments()

    def runs(self) -> list[dict[str, Any]]:
        return self.db.list_runs()

    def begin_run(self, kind: str, label: str) -> dict[str, Any]:
        run_id = self.db.start_run(kind, label)
        return {"id": run_id}

    def end_run(self, run_id: int, success: bool, metrics: dict | None = None,
                error: str | None = None) -> dict[str, Any]:
        self.db.finish_run(run_id, success=success, metrics=metrics or {}, error=error)
        return {"id": run_id, "success": success}

    # ------------------------------------------------------------- 勋章
    def medal_wall(self) -> dict[str, Any]:
        return {"items": self.medals.list_all(), "summary": self.medals.summary()}

    # ------------------------------------------------------------ 性能
    def progress(self) -> dict[str, Any]:
        """新手引导 / 任务清单用的真实进度（来自本会话统计与勋章记录）。"""
        medals = self.medals.summary()
        steps = [
            {"key": "move", "title": "让机械臂动一次", "hint": "机器人控制页拖动关节滑块，或点“应用全部关节”",
             "done": self.stats["trajectories"] >= 1, "count": self.stats["trajectories"]},
            {"key": "fk", "title": "算一次正运动学 FK", "hint": "运动学页 → 计算当前位姿 FK",
             "done": self.stats["fk_calls"] >= 1, "count": self.stats["fk_calls"]},
            {"key": "detect", "title": "识别一个物体", "hint": "RGB-D 视觉页 → 抓取 RGB-D 图像",
             "done": self.stats["detections"] >= 1, "count": self.stats["detections"]},
            {"key": "grasp", "title": "完成一次真实抓取", "hint": "视觉页选颜色/形状 → 视觉引导抓取",
             "done": self.stats["grasps"] >= 1, "count": self.stats["grasps"]},
            {"key": "demo", "title": "录一段示教", "hint": "示教系统页 → 开始录制 → 动几下 → 结束保存",
             "done": self.stats["demos"] >= 1, "count": self.stats["demos"]},
            {"key": "train", "title": "训练一个模型", "hint": "AI 训练页勾选示教 → 开始训练",
             "done": self.stats["trains"] >= 1, "count": self.stats["trains"]},
        ]
        return {"steps": steps, "medals": medals, "scene": self.scene.name,
                "objects": len(self.scene.objects),
                "next": next((s["title"] for s in steps if not s["done"]), "全部完成，试试 Benchmark 与自主实验")}

    def perf(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "control_hz": self.engine.control_hz,
            "state_hz": self.engine.state_hz,
            "physics_dt": self.engine.sim.physics_dt,
            "scene_objects": len(self.scene.objects),
            "low_end_mode": self.low_end_mode,
            "model": self.engine.sim.model.nbody,
        }
        try:
            import psutil
            p = psutil.Process()
            info["memory_mb"] = round(p.memory_info().rss / 1024 / 1024, 1)
            info["cpu_percent"] = p.cpu_percent(interval=None)
            info["threads"] = p.num_threads()
        except Exception:
            pass
        return info


# ------------------------------------------------------------------ 工具
def _policy_obs(snap: dict[str, Any]) -> np.ndarray:
    q = [j["pos"] for j in snap["joints"]]
    tcp = snap["tcp"]
    return np.array(q + tcp["pos"] + tcp["euler"] + [snap["gripper"]["opening_m"]],
                    dtype=np.float32)


def _png_b64(bgr_image) -> str:
    return _image_b64(bgr_image, "png")


def _image_b64(bgr_image, fmt: str = "jpeg") -> str:
    import base64
    import cv2
    fmt = (fmt or "jpeg").lower()
    if fmt == "jpg":
        fmt = "jpeg"
    if fmt == "jpeg":
        ok, buf = cv2.imencode(".jpg", bgr_image, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    else:
        ok, buf = cv2.imencode(".png", bgr_image)
    if not ok:
        raise LabError("图像编码失败", code="encode_failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")
