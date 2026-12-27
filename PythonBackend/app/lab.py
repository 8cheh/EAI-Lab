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
    PRESETS,
    PRESET_DESCRIPTIONS,
    ObjectSpec,
    SceneSpec,
    ZoneSpec,
    build_preset,
    COLOR_RGB,
    DEFAULT_SIZE,
)
from .simulation.simulator import HOME_QPOS, Simulator, euler_xyz_to_quat
from .tasks.task_spec import EpisodeTracker, TaskEvaluator, TaskSpec, materialize_scene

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
        self._base_scene = SceneSpec.from_dict(self.scene.to_dict())
        self.engine = SimulationEngine(self.scene, control_hz=SETTINGS.sim_control_hz,
                                       physics_dt=SETTINGS.sim_physics_dt,
                                       realtime=realtime, state_hz=SETTINGS.state_hz)
        self.task_tracker = EpisodeTracker()
        self.task_tracker.reset(self.engine.sim.snapshot())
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
        self.engine.add_tick_listener(self._on_sim_tick)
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
        if event == "motion_start" and payload.get("kind") in ("joint", "cartesian", "velocity", "collision_free"):
            self.stats["trajectories"] += 1
            self.medals.award("first_robot_control")
            self.medals.award("first_trajectory")

    def _on_sim_tick(self, _step_counter: int) -> None:
        # 每个 100 Hz 控制周期（合并内部全部物理子步的障碍接触）追踪回合统计，
        # 确保瞬时机械臂-障碍物碰撞与物体峰值高度在任意步进路径下都不会漏检。
        try:
            sim = self.engine.sim
            snap = sim.snapshot()
            self.task_tracker.update(
                snap,
                extra_obstacle_pairs=sim.last_step_obstacle_pairs(),
            )
        except Exception:
            pass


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
        snap["task_eval"] = self.evaluate_task(snap)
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
               label: str = "末端直线运动", check_obstacles: bool = True) -> dict[str, Any]:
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
            self.engine.controller.move_l(pos, euler=euler, quat=quat, speed=speed,
                                          label=label, check_obstacles=check_obstacles)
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
        self.task_tracker.reset(self.engine.sim.snapshot())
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

    def plan_cartesian(self, position, euler=None, speed: float = 0.1,
                       *, check_obstacles: bool = True) -> dict[str, Any]:
        from .planning.planning import plan_cartesian as _plan
        q_from = self.engine.sim.joint_positions()
        try:
            traj = _plan(self.engine.kin, q_from, self._as_float_array(position, "目标位置", 3),
                         target_euler=euler, max_linear_speed=speed,
                         check_obstacles=check_obstacles)
        except Exception as exc:
            raise LabError(str(exc), code=getattr(exc, "code", "planning_failed"),
                           detail=getattr(exc, "detail", {})) from exc
        self._last_trajectory = traj
        if traj.tcp_path:
            self.engine.set_debug_marker("trajectory", traj.tcp_path)
        return traj.to_summary()

    def plan_collision_free(
        self,
        q_goal=None,
        *,
        position=None,
        euler=None,
        quat=None,
        speed: float = 1.0,
        seed: int = 0,
        max_iters: int = 800,
        include_objects: bool = False,
        ignore_object_ids: tuple[str, ...] = (),
        label: str = "避障轨迹规划",
    ) -> dict[str, Any]:
        """基于 Bi-RRT-Connect 的无碰撞关节轨迹规划（支持传关节目标或笛卡尔位姿目标）。"""
        from .planning.planning import plan_collision_free as _plan_cf
        dof = self.engine.sim.binding.dof
        q_from = self.engine.sim.joint_positions()
        if include_objects:
            with self.engine.sim.lock:
                self.engine.kin.sync_free_qpos(self.engine.sim.data.qpos.copy())

        def _col_fn(q: np.ndarray) -> bool:
            return bool(self.engine.kin.is_state_colliding(
                q,
                include_obstacles=True,
                include_table=True,
                include_objects=include_objects,
                ignore_object_ids=ignore_object_ids,
            ))

        if q_goal is not None:
            q_tgt = self.engine.kin.clamp(self._as_float_array(q_goal, "目标关节角", dof))
        elif position is not None:
            pos = self._as_float_array(position, "目标位置", 3)
            tq = None
            te = None
            if quat is not None:
                qn = self._as_float_array(quat, "目标姿态（四元数）", 4)
                norm = float(np.linalg.norm(qn))
                if norm < 1e-6:
                    raise LabError("目标姿态四元数不能为零向量", code="bad_argument")
                tq = qn / norm
            elif euler is not None:
                te = self._as_float_array(euler, "目标姿态（RPY）", 3)
            else:
                tq = self._tool_down_quat()
            # 优先挑选无碰撞 IK 解
            best_q: np.ndarray | None = None
            last_res = None
            seeds = [q_from] + list(self.engine.kin.seeds)
            for s in seeds:
                res = self.engine.kin.ik(pos, target_euler=te, target_quat=tq, q_seed=s, use_seeds=False)
                last_res = res
                if res.ok and not _col_fn(res.q):
                    best_q = res.q
                    break
            if best_q is None:
                res = self.engine.kin.ik(pos, target_euler=te, target_quat=tq, q_seed=q_from)
                last_res = res
                if not res.ok:
                    raise LabError(res.message, code="ik_failed", detail=res.to_dict())
                best_q = res.q
            q_tgt = best_q
        else:
            raise LabError("需要提供 q_goal 或 position 参数", code="bad_argument")

        try:
            traj = _plan_cf(
                self.engine.kin,
                q_from,
                q_tgt,
                label=label,
                max_iters=max(50, min(int(max_iters), 3000)),
                seed=int(seed),
                speed_scale=float(speed),
                check_collision_fn=_col_fn,
            )
        except Exception as exc:
            raise LabError(str(exc), code=getattr(exc, "code", "planning_failed"),
                           detail=getattr(exc, "detail", {})) from exc
        self._last_trajectory = traj
        if traj.tcp_path:
            self.engine.set_debug_marker("trajectory", traj.tcp_path)
        summary = traj.to_summary()
        summary["meta"] = dict(traj.meta)
        return summary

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
            self._base_scene = SceneSpec.from_dict(scene.to_dict())
            self.engine.rebuild_scene(scene)
            self.task_tracker.reset(self.engine.sim.snapshot())
            return self.scene.to_dict()

    def _load_preset_locked(self, name: str) -> dict[str, Any]:
        """仅供已持有 self.lock 的内部流程调用（不额外检查 _inferring）。"""
        try:
            scene = build_preset(name)
        except KeyError as exc:
            raise LabError(str(exc), code="unknown_preset") from exc
        self.scene = scene
        self._base_scene = SceneSpec.from_dict(scene.to_dict())
        self.engine.rebuild_scene(scene)
        self.task_tracker.reset(self.engine.sim.snapshot())
        self.db.log("info", "scene", f"加载场景预设 {name}")
        return self.scene.to_dict()

    def load_preset(self, name: str) -> dict[str, Any]:
        with self.lock:
            self._ensure_scene_mutable()
            return self._load_preset_locked(name)

    # --------------------------------------------------------------- 任务引擎
    def evaluate_task(self, snapshot: dict[str, Any] | None = None) -> dict[str, Any]:
        snap = snapshot if snapshot is not None else self.engine.sim.snapshot()
        return TaskEvaluator.evaluate(snap, self.scene, self.task_tracker)

    def task_status(self) -> dict[str, Any]:
        snap = self.engine.sim.snapshot()
        ev = TaskEvaluator.evaluate(snap, self.scene, self.task_tracker)
        return {
            "scene": self.scene.name,
            "seed": self.scene.seed,
            "task": self.scene.task,
            "eval": ev,
            "tracker": self.task_tracker.stats(),
        }

    def set_task_spec(self, spec: dict[str, Any] | None) -> dict[str, Any]:
        with self.lock:
            self._ensure_scene_mutable()
            if spec is None:
                task_dict = None
            else:
                try:
                    task_dict = TaskSpec.from_dict(spec).to_dict()
                except Exception as exc:
                    raise LabError(f"任务规格无效：{exc}", code="bad_task") from exc
            changed = self.scene.task != task_dict
            self.scene.task = task_dict
            self.engine.sim.scene.task = task_dict
            self._base_scene.task = task_dict
            self.task_tracker.reset(self.engine.sim.snapshot())
            if changed:
                self.engine.notify_scene_updated()
            return self.task_status()

    def _reset_task_locked(
        self,
        *,
        seed: int | None = None,
        randomize: bool = False,
        object_jitter_xy: float | None = None,
        zone_jitter_xy: float | None = None,
    ) -> dict[str, Any]:
        """仅供已持有 self.lock 的内部流程调用（不对外暴露 _inferring=False 窗口）。"""
        mat_scene = materialize_scene(
            self._base_scene,
            seed=seed,
            randomize=bool(randomize),
            object_jitter_xy=object_jitter_xy,
            zone_jitter_xy=zone_jitter_xy,
        )
        prev_scene = self.engine.sim.scene
        cur_obj_ids = [o.object_id for o in prev_scene.objects]
        new_obj_ids = [o.object_id for o in mat_scene.objects]
        cur_fix_ids = [f.fixture_id for f in prev_scene.fixtures]
        new_fix_ids = [f.fixture_id for f in mat_scene.fixtures]
        prev_zones = [
            (tuple(float(v) for v in z.pos), float(z.radius), str(z.color), str(z.label))
            for z in prev_scene.zones
        ]
        new_zones = [
            (tuple(float(v) for v in z.pos), float(z.radius), str(z.color), str(z.label))
            for z in mat_scene.zones
        ]
        prev_objects = [
            (
                o.object_id,
                o.name,
                o.kind,
                o.color,
                float(o.size),
                o.height,
                tuple(float(v) for v in o.pos),
                tuple(float(v) for v in o.quat),
            )
            for o in prev_scene.objects
        ]
        new_objects = [
            (
                o.object_id,
                o.name,
                o.kind,
                o.color,
                float(o.size),
                o.height,
                tuple(float(v) for v in o.pos),
                tuple(float(v) for v in o.quat),
            )
            for o in mat_scene.objects
        ]
        scene_meta_changed = (
            prev_zones != new_zones
            or prev_objects != new_objects
            or prev_scene.seed != mat_scene.seed
            or prev_scene.task != mat_scene.task
        )
        can_hot_reset = (
            cur_obj_ids == new_obj_ids
            and cur_fix_ids == new_fix_ids
            and len(prev_scene.zones) == len(mat_scene.zones)
        )
        self.scene = mat_scene
        if can_hot_reset:
            self.engine.controller.stop()
            with self.engine.sim.lock:
                self.engine.sim.scene = mat_scene
                for idx, z in enumerate(mat_scene.zones):
                    self.engine.sim.update_zone(idx, z.pos, z.radius)
                self.engine.sim.reset(keep_objects=True)
            grip_init = None
            if isinstance(mat_scene.task, dict) and isinstance(mat_scene.task.get("init"), dict):
                grip_init = mat_scene.task["init"].get("gripper_open_m")
            self.engine.controller.gripper_target_m = (
                float(grip_init) if grip_init is not None else self.engine.controller.max_gripper_open_m
            )
            self._grasp_check = None
            self.task_tracker.reset(self.engine.sim.snapshot())
            if scene_meta_changed:
                self.engine.notify_scene_updated()
        else:
            self.engine.rebuild_scene(mat_scene)
            self._grasp_check = None
            self.task_tracker.reset(self.engine.sim.snapshot())
        return {
            "scene": self.scene.to_dict(),
            "task": self.task_status(),
        }

    def reset_task(
        self,
        *,
        seed: int | None = None,
        randomize: bool = False,
        object_jitter_xy: float | None = None,
        zone_jitter_xy: float | None = None,
    ) -> dict[str, Any]:
        """按可复现的 seed 与扰动条件重置场景、物体、目标区、机械臂及任务追踪器。"""
        with self.lock:
            self._ensure_scene_mutable()
            return self._reset_task_locked(
                seed=seed,
                randomize=randomize,
                object_jitter_xy=object_jitter_xy,
                zone_jitter_xy=zone_jitter_xy,
            )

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

    def detect_multiview(
        self,
        color: str | None = None,
        shape: str | None = None,
        *,
        cameras: list[str] | tuple[str, ...] | None = None,
        width: int | None = None,
        height: int | None = None,
        compensate_oblique: bool = True,
        allow_active_scan: bool = False,
    ) -> dict[str, Any]:
        """多视角目标检测：按 top_cam -> side_cam -> wrist_cam 依次排查遮挡盲区。

        - 俯视相机被遮挡时自动切侧视/腕部相机，并返回 ``camera_used`` 与 ``fallback_reason``；
        - 斜视角下自动沿相机水平视线补偿表面到物体中心的半宽偏移（保留 ``pos_world_raw`` 供溯源），
          且若因斜视投影导致形状误判，可按颜色放宽匹配并标注 ``shape_relaxed=True``。
        """
        if not self._vision_available():
            raise LabError("视觉模块不可用（OpenCV 或 app.vision 未就绪）", code="vision_unavailable")
        cam_order = list(cameras) if cameras else ["top_cam", "side_cam", "wrist_cam"]
        det_impl = self._detector()
        tried: list[dict[str, Any]] = []
        fallback_reason: str | None = None

        def _scan_camera(cam_name: str) -> tuple[list[dict[str, Any]], bool]:
            frame = self.capture_rgbd(cam_name, width, height)
            snap = self.engine.sim.snapshot()
            raw_dets = det_impl.detect(
                frame["rgb"], frame["depth"], frame["intrinsics"],
                frame["cam_pos"], frame["cam_rot"],
                ignore_world_points=[snap["tcp"]["pos"]],
            )
            items = [d.to_dict() if hasattr(d, "to_dict") else dict(d) for d in raw_dets]
            filtered = items
            if color:
                filtered = [d for d in filtered if d.get("color") == color]
            relaxed = False
            if shape:
                exact = [d for d in filtered if d.get("shape") == shape]
                if exact:
                    filtered = exact
                elif cam_name != "top_cam" and color and filtered:
                    # 斜视相机下立方体前/顶两面深度梯度易触发穹顶判据，放宽形状约束并显式标注
                    relaxed = True
                else:
                    filtered = []

            if compensate_oblique and cam_name != "top_cam" and filtered:
                cam_pos = np.asarray(frame["cam_pos"], dtype=np.float64).reshape(3)
                for item in filtered:
                    pw = np.asarray(item["pos_world"], dtype=np.float64).reshape(3)
                    item["pos_world_raw"] = [round(float(v), 6) for v in pw]
                    ray_xy = pw[:2] - cam_pos[:2]
                    norm_xy = float(np.linalg.norm(ray_xy))
                    if norm_xy > 1e-4:
                        # 沿相机水平视线方向向物体内部补偿约 12 mm（标准 40 mm 物体的前棱到中心偏移）
                        pw_comp = pw.copy()
                        pw_comp[:2] = pw[:2] + (ray_xy / norm_xy) * 0.012
                        item["pos_world"] = [round(float(v), 6) for v in pw_comp]
                        item["pos_base"] = [round(float(v), 6) for v in pw_comp]
                        item["oblique_compensated"] = True
            return filtered, relaxed

        for idx, cam_name in enumerate(cam_order):
            if cam_name == "wrist_cam" and allow_active_scan and idx > 0:
                # 主动将腕部相机移到前方中低扫描位姿以窥视遮挡棚下方
                scan_quat = self._tool_down_quat()
                ik_scan = self.engine.kin.ik(
                    np.array([0.34, 0.0, 0.22], dtype=np.float64),
                    target_quat=scan_quat,
                    q_seed=self.engine.sim.joint_positions(),
                )
                if ik_scan.ok and not self.engine.kin.is_state_colliding(ik_scan.q):
                    self.move_j(ik_scan.q, speed=1.0, label="多视角：腕部主动扫描位姿")
                    self.engine.controller.wait_motion(timeout=15)
                    time.sleep(0.15)
            try:
                found, relaxed = _scan_camera(cam_name)
            except Exception as exc:
                tried.append({"camera": cam_name, "count": 0, "error": str(exc)})
                continue
            tried.append({"camera": cam_name, "count": len(found), "shape_relaxed": relaxed})
            if found:
                if idx > 0:
                    fallback_reason = f"{cam_order[0]} 未检出目标（可能被遮挡），已自动切换至 {cam_name}"
                    self.engine.log("info", "vision", fallback_reason)
                self.stats["detections"] += 1
                self.medals.award("first_detect")
                self._last_vision = {
                    "camera": cam_name,
                    "count": len(found),
                    "detections": found,
                    "fallback_reason": fallback_reason,
                    "ts": time.time(),
                }
                return {
                    "detections": found,
                    "camera_used": cam_name,
                    "tried_cameras": tried,
                    "fallback_reason": fallback_reason,
                    "shape_relaxed": relaxed,
                }

        return {
            "detections": [],
            "camera_used": None,
            "tried_cameras": tried,
            "fallback_reason": "所有候选视角均未检出目标",
            "shape_relaxed": False,
        }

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
                    camera: str = "top_cam", hint_xy=None, *,
                    multiview: bool = False, lift_h: float = 0.10,
                    grasp_z_offset: float = 0.0, avoid_obstacles: bool = False) -> dict[str, Any]:
        """视觉引导抓取：真实图像 → 识别 → 三维定位 → IK → 接近 → 夹取 → 抬升 → 校验。

        hint_xy：可选的期望位置（米），在多个同色同形检测中挑选最接近的一个；
        识别本身仍完全来自 RGB-D 图像，hint 只用于消除歧义。
        """
        camera_used = camera
        fallback_reason: str | None = None
        if multiview:
            mv = self.detect_multiview(color=color, shape=shape)
            dets = mv["detections"]
            camera_used = mv["camera_used"] or camera
            fallback_reason = mv.get("fallback_reason")
        else:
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
        grasp_z = max(0.02, center_z + float(grasp_z_offset))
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
                if exc.code not in ("joint_discontinuity", "cartesian_ik_failed", "collision_detected"):
                    raise
                if avoid_obstacles or exc.code == "collision_detected":
                    self.plan_collision_free(position=pre_pos, quat=down_quat, speed=0.9,
                                             label="视觉抓取：避障移动到目标上方")
                    self.execute_last_plan()
                else:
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
            lift_pos = [float(pos_world[0]), float(pos_world[1]), float(grasp_z + float(lift_h))]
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
        self._last_pick = {
            "target": target,
            "object": obj.to_dict() if obj else None,
            "grasp_check": self._grasp_check,
            "log": log,
            "camera_used": camera_used,
            "fallback_reason": fallback_reason,
        }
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

    def collect_demos(
        self,
        task: str = "pick_place",
        *,
        n_episodes: int = 20,
        base_seed: int = 0,
        randomize: bool = True,
        object_jitter_xy: float | None = None,
        zone_jitter_xy: float | None = None,
    ) -> dict[str, Any]:
        """批量采集多条带随机初始条件的专家示教（严格经 TaskEvaluator 校验后入库）。"""
        from .learning.demo_collector import collect_demonstrations
        with self.lock:
            self._ensure_scene_mutable()
            self._inferring = True
        try:
            res = collect_demonstrations(
                self,
                task=task,
                n_episodes=n_episodes,
                base_seed=base_seed,
                randomize=randomize,
                object_jitter_xy=object_jitter_xy,
                zone_jitter_xy=zone_jitter_xy,
            )
        except ValueError as exc:
            raise LabError(str(exc), code="bad_argument") from exc
        finally:
            with self.lock:
                self._inferring = False
        self.db.log(
            "info",
            "demo",
            f"批量采集示教完成：{task} 成功 {res['collected']}/{res['requested']} 回合，共 {res['total_frames']} 帧",
        )
        return res

    # ------------------------------------------------------------- 训练
    def training_start(self, demo_ids: list[int], config: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self._learning_available():
            raise LabError("PyTorch 或 app.learning 不可用，无法训练", code="learning_unavailable")
        from .learning.trainer import BCTrainer, RECOMMENDED_BC_CONFIG
        if self._trainer is not None and self._trainer.status().get("state") == "running":
            raise LabError("已有训练在进行中", code="busy")
        demos = [d for d in self.db.list_demonstrations(limit=1000) if d["id"] in demo_ids]
        if not demos:
            raise LabError("没有可用的示教数据（请先采集并保存示教）", code="no_data")
        paths = [d["file_path"] for d in demos]
        raw_cfg = dict(config or {})
        cfg = dict(RECOMMENDED_BC_CONFIG)
        cfg["hidden"] = list(cfg["hidden"])
        cfg.update(raw_cfg)
        # 若调用方显式指定 proprio/raw 或示教场景缺少目标区，自动避免 task_state 缺目标区失败
        if "obs_mode" not in raw_cfg:
            has_task_context = all(
                isinstance(d.get("scene"), dict)
                and bool(d["scene"].get("objects"))
                and bool(d["scene"].get("zones"))
                for d in demos
            )
            if not has_task_context:
                cfg["obs_mode"] = "proprio"
        if raw_cfg.get("obs_mode") == "proprio" and "action_mode" not in raw_cfg:
            cfg["action_mode"] = "raw"
        if cfg.get("action_mode") == "raw" and "normalize_actions" not in raw_cfg:
            cfg["normalize_actions"] = False
            cfg["filter_idle"] = False
            cfg["stride"] = 1
        run_id = self.db.start_training({"config": cfg, "demo_ids": demo_ids})
        self._trainer = BCTrainer(paths, cfg, on_progress=self._on_training_progress)
        self._trainer._run_id = run_id
        self._trainer.demo_ids = list(demo_ids)
        self._trainer._config_snapshot = dict(cfg)
        self._trainer.start()
        self.stats["trains"] += 1
        self.db.log(
            "info",
            "training",
            f"开始行为克隆训练：{len(paths)} 段示教，{cfg['epochs']} epochs"
            f"（obs={cfg.get('obs_mode')}, act={cfg.get('action_mode')}）",
        )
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
                  "obs_mode": result.get("obs_mode"), "action_mode": result.get("action_mode"),
                  "policy_hz": result.get("policy_hz"),
                  "split_info": result.get("split_info"),
                  "best_val_loss": result.get("best_val_loss"),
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
        {"id": "reach", "name": "末端到达", "desc": "随机目标点，PPO（含观测归一化与超时自举）学习六关节增量控制使 TCP 到达目标（2 cm 内）"},
        {"id": "push", "name": "物体推动", "desc": "把立方体推到随机目标区（3 cm 内），PPO 通过 3D 背后推点塑形与 TCP 增量雅可比控制完成真实物理推动"},
    ]

    def rl_tasks(self) -> list[dict[str, Any]]:
        return [dict(t) for t in self.RL_TASKS]

    def rl_start(self, task: str = "reach", config: dict[str, Any] | None = None,
                 seed: int = 0) -> dict[str, Any]:
        from .learning.rl import OBS_DIM, RECOMMENDED_CONFIGS, RLTrainer
        if task not in OBS_DIM:
            raise LabError(f"未知 RL 任务：{task}（可选 {sorted(OBS_DIM)}）", code="unknown_task")
        if self._rl is not None and self._rl.state == "running":
            raise LabError("强化学习训练已在运行", code="busy")
        rec = dict(RECOMMENDED_CONFIGS[task])
        user_cfg = dict(config or {})
        cfg = dict(rec)
        # 深度合并 env 字典：保留该任务推荐的动作空间/观测版本/塑形设置，用户显式传入的字段优先
        merged_env = dict(rec.get("env") or {})
        if isinstance(user_cfg.get("env"), dict):
            merged_env.update(user_cfg["env"])
        cfg.update({k: v for k, v in user_cfg.items() if k != "env"})
        cfg["env"] = merged_env
        trainer = RLTrainer(task=task, config=cfg, seed=int(seed))
        self._rl = trainer
        self._rl_commit_cache = None
        trainer.start()
        self.db.log(
            "info",
            "rl",
            f"开始强化学习训练：{task}（{trainer.config.get('total_updates')} updates, "
            f"action_mode={merged_env.get('action_mode', 'joint_delta')}, "
            f"obs_version={merged_env.get('obs_version', 'v1')}）",
        )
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
        env_meta = (res.get("config") or {}).get("env") or {}
        model_id = self.db.add_model(
            name=Path(model_path).stem, path=str(model_path), kind="rl",
            meta={"task": res.get("task"), "obs_dim": st.get("obs_dim"),
                  "act_dim": st.get("act_dim"),
                  "action_mode": env_meta.get("action_mode", "joint_delta"),
                  "obs_version": env_meta.get("obs_version", "v1"),
                  "action_repeat": env_meta.get("action_repeat", 1),
                  "eval_seed": ev.get("eval_seed"),
                  "curve_points": len(res.get("curve", [])),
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

    def rl_infer(
        self,
        model_id: int | None = None,
        episodes: int = 10,
        eval_seed: int | None = None,
        *,
        task: str | None = None,
    ) -> dict[str, Any]:
        """加载已登记的 RL 模型，在 RLEnv 里真跑若干个新回合评估（支持固定 eval_seed 确定性复测）。"""
        from .learning.rl import RLEnv, evaluate_policy, load_policy
        rec = self._rl_policy_record(model_id, task=task)
        policy = load_policy(rec["path"])
        eff_task = str(policy.task or (rec.get("meta") or {}).get("task", "reach"))
        env_cfg = dict(policy.env_config) if policy.env_config else {"max_episode_steps": 400}
        env_cfg.setdefault("action_mode", policy.action_mode)
        env_cfg.setdefault("obs_version", policy.obs_version)
        env_cfg.setdefault("action_repeat", policy.action_repeat)
        init_seed = int(eval_seed) if eval_seed is not None else int(time.time_ns() & 0xFFFFFFFF)
        env = RLEnv(task=eff_task, config=env_cfg, seed=init_seed)
        result = evaluate_policy(
            env,
            lambda obs: policy.act(obs),
            episodes=max(1, min(int(episodes), 50)),
            eval_seed=int(eval_seed) if eval_seed is not None else None,
        )
        self.stats["inferences"] += 1
        self.db.add_benchmark(f"rl_eval_{env.task}", bool(result.get("success_rate", 0.0) > 0.5),
                              float(result.get("mean_length", 0.0)) * 0.01 * env.action_repeat, None,
                              {"eval": result, "model_id": rec["id"], "eval_seed": eval_seed})
        self.db.log("info", "rl", f"RL 模型 {rec['name']} 评估：成功率 {result.get('success_rate')}")
        return {
            "model_id": rec["id"],
            "model": rec["name"],
            "task": env.task,
            "action_mode": env.action_mode,
            "obs_version": env.obs_version,
            "eval_seed": eval_seed,
            "eval": result,
        }

    def _rl_policy_record(
        self,
        model_id: int | None = None,
        *,
        task: str | None = None,
    ) -> dict[str, Any]:
        rec = None
        if model_id is not None:
            rec = self.db.get_model(int(model_id))
        else:
            rl_models = [m for m in self.db.list_models(limit=500) if m.get("kind") == "rl"]
            if task:
                rec = next(
                    (m for m in rl_models if str((m.get("meta") or {}).get("task", "")) == str(task)),
                    None,
                )
                if rec is None:
                    raise LabError(
                        f"模型库里还没有 {task} 任务的 RL 模型（请先训练并保存）",
                        code="not_found",
                    )
            else:
                rec = rl_models[0] if rl_models else None
        if rec is None:
            raise LabError("模型库里还没有 RL 模型（先用 /api/rl/commit 保存）", code="not_found")
        if not Path(rec["path"]).exists():
            raise LabError(f"RL 模型文件不存在：{rec['path']}", code="not_found")
        return rec

    def rl_play(
        self,
        model_id: int | None = None,
        steps: int | None = None,
        record: bool = True,
        *,
        seed: int | None = None,
        realtime: bool = True,
        task: str | None = None,
    ) -> dict[str, Any]:
        """把 RL 策略接到实时 MuJoCo 仿真上：支持 reach（末端追随机目标）与 push（实时推物到目标区）。

        观测来自实时 snapshot（observation_from_snapshot，按检查点 obs_version 对齐），
        动作按检查点 action_mode（joint_delta 6 轴 / ee_delta 3 维雅可比 DLS）真实下发到 6 轴执行器。
        """
        import mujoco
        from .learning.rl import (
            ACT_DIM,
            EE_WORKSPACE_HIGH,
            EE_WORKSPACE_LOW,
            GRIPPER_OPEN_M,
            JOINT_HIGH,
            JOINT_LOW,
            PUSH_GOAL_HIGH,
            PUSH_GOAL_LOW,
            PUSH_GOAL_RADIUS,
            PUSH_MIN_OBJECT_GOAL_DIST,
            PUSH_OBJECT_HIGH,
            PUSH_OBJECT_LOW,
            ee_delta_joint_target,
            load_policy,
            observation_from_snapshot,
        )
        from .simulation.model_builder import FINGER_CLOSED, JOINT_NAMES
        from .simulation.simulator import MAX_CTRL_STEP

        rec = self._rl_policy_record(model_id, task=task)
        policy = load_policy(rec["path"])
        eff_task = str(policy.task or (rec.get("meta") or {}).get("task", "reach"))
        if eff_task not in ("reach", "push"):
            raise LabError(f"不支持的 RL 任务：{eff_task}", code="unsupported")

        env_cfg = dict(policy.env_config or {})
        action_mode = str(policy.action_mode or env_cfg.get("action_mode", "joint_delta"))
        obs_version = str(policy.obs_version or env_cfg.get("obs_version", "v1"))
        action_repeat = max(1, int(policy.action_repeat or env_cfg.get("action_repeat", 1)))
        action_scale = float(env_cfg.get("action_scale", 0.08))
        ee_scale = float(env_cfg.get("ee_action_scale", 0.025))
        ee_damping = float(env_cfg.get("ee_damping", 0.04))
        ee_rot_weight = float(env_cfg.get("ee_rot_weight", 0.4))
        ee_rot_gain = float(env_cfg.get("ee_rot_gain", 0.6))
        ee_lo = np.asarray(env_cfg.get("ee_workspace_low", EE_WORKSPACE_LOW), dtype=np.float64)
        ee_hi = np.asarray(env_cfg.get("ee_workspace_high", EE_WORKSPACE_HIGH), dtype=np.float64)
        slew_limit = float(env_cfg.get("slew_limit", MAX_CTRL_STEP))

        rng = np.random.default_rng(int(seed) if seed is not None else int(time.time_ns() & 0xFFFFFFFF))
        with self.lock:
            if self._inferring:
                raise LabError("已有策略推理或演示在进行中", code="conflict")
            self._inferring = True
        was_paused = bool(self.engine.sim.paused)

        try:
            if self.engine.controller.is_moving():
                self.engine.controller.stop()
            self.engine.sim.set_paused(True)

            if eff_task == "push":
                if self.scene.name != "push_goal" or not self.scene.objects or not self.scene.zones:
                    with self.lock:
                        self._load_preset_locked("push_goal")

            sim = self.engine.sim
            sim.set_paused(True)
            # 采样目标与初始化状态
            if eff_task == "push":
                lo_o = np.asarray(env_cfg.get("push_object_low", PUSH_OBJECT_LOW), dtype=np.float64)
                hi_o = np.asarray(env_cfg.get("push_object_high", PUSH_OBJECT_HIGH), dtype=np.float64)
                lo_g = np.asarray(env_cfg.get("push_goal_low", PUSH_GOAL_LOW), dtype=np.float64)
                hi_g = np.asarray(env_cfg.get("push_goal_high", PUSH_GOAL_HIGH), dtype=np.float64)
                min_dist = float(env_cfg.get("push_min_object_goal_dist", PUSH_MIN_OBJECT_GOAL_DIST))
                goal_radius = float(env_cfg.get("push_goal_radius", PUSH_GOAL_RADIUS))
                obj_xy = lo_o.copy()
                goal_xy = hi_g.copy()
                for _ in range(200):
                    cand_o = rng.uniform(lo_o, hi_o)
                    cand_g = rng.uniform(lo_g, hi_g)
                    if abs(float(cand_o[0]) - 0.364) < 0.075 and abs(float(cand_o[1])) < 0.075:
                        continue
                    obj_xy, goal_xy = cand_o, cand_g
                    if float(np.linalg.norm(cand_g - cand_o)) >= min_dist:
                        break
                sim.reset(keep_objects=True)
                obj0 = self.scene.objects[0]
                sim.set_object_pose(obj0.object_id, (float(obj_xy[0]), float(obj_xy[1]), obj0.half_height()))
                new_zone_pos = (float(goal_xy[0]), float(goal_xy[1]), 0.0015)
                sim.update_zone(0, new_zone_pos, radius=goal_radius)
                if self.scene.zones:
                    self.scene.zones[0].pos = new_zone_pos
                    self.scene.zones[0].radius = float(goal_radius)
                # 同步闭合夹爪（qpos + qvel=0 + ctrl + mj_forward）
                fl_id = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_left")
                fr_id = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_right")
                if fl_id >= 0 and fr_id >= 0:
                    sim.data.qpos[int(sim.model.jnt_qposadr[fl_id])] = FINGER_CLOSED
                    sim.data.qpos[int(sim.model.jnt_qposadr[fr_id])] = FINGER_CLOSED
                    sim.data.qvel[int(sim.model.jnt_dofadr[fl_id])] = 0.0
                    sim.data.qvel[int(sim.model.jnt_dofadr[fr_id])] = 0.0
                sim.set_gripper_opening(0.0)
                mujoco.mj_forward(sim.model, sim.data)
                self.task_tracker.reset(sim.snapshot())
                self.engine.notify_scene_updated()
                target = np.array([float(goal_xy[0]), float(goal_xy[1]), 0.0], dtype=np.float64)
                success_tol = float(env_cfg.get("push_success_m", 0.03))
                grip_cmd = 0.0
            else:
                # reach 训练时夹爪恒为张开状态；同步张开两指，避免此前跑过 push/闭合后触发观测分布偏移
                fl_id = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_left")
                fr_id = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_right")
                if fl_id >= 0 and fr_id >= 0:
                    sim.data.qpos[int(sim.model.jnt_qposadr[fl_id])] = 0.0
                    sim.data.qpos[int(sim.model.jnt_qposadr[fr_id])] = 0.0
                    sim.data.qvel[int(sim.model.jnt_dofadr[fl_id])] = 0.0
                    sim.data.qvel[int(sim.model.jnt_dofadr[fr_id])] = 0.0
                sim.set_gripper_opening(GRIPPER_OPEN_M)
                mujoco.mj_forward(sim.model, sim.data)
                cur_tcp = np.asarray(sim.snapshot()["tcp"]["pos"], dtype=np.float64)
                target = None
                best_dist = -1.0
                for _ in range(64):
                    cand = np.array([
                        float(rng.uniform(0.28, 0.50)),
                        float(rng.uniform(-0.18, 0.18)),
                        float(rng.uniform(0.12, 0.26)),
                    ], dtype=np.float64)
                    d_tcp = float(np.linalg.norm(cand - cur_tcp))
                    if d_tcp >= 0.10:
                        target = cand
                        break
                    if d_tcp > best_dist:
                        best_dist = d_tcp
                        target = cand
                assert target is not None
                success_tol = float(env_cfg.get("reach_success_m", 0.02))
                grip_cmd = GRIPPER_OPEN_M

            # 预查模型索引，供 ee_delta 雅可比控制使用
            qpos_adr = np.array(
                [int(sim.model.jnt_qposadr[mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, n)])
                 for n in JOINT_NAMES],
                dtype=np.int64,
            )
            dof_adr = np.array(
                [int(sim.model.jnt_dofadr[mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, n)])
                 for n in JOINT_NAMES],
                dtype=np.int64,
            )
            tcp_site_id = int(mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_SITE, "tcp"))
            jacp = np.zeros((3, sim.model.nv), dtype=np.float64)
            jacr = np.zeros((3, sim.model.nv), dtype=np.float64)

            snap = sim.snapshot()
            if eff_task == "push" and snap.get("objects"):
                final_dist = float(np.linalg.norm(np.asarray(snap["objects"][0]["pos"][:2]) - target[:2]))
            else:
                final_dist = float(np.linalg.norm(np.asarray(snap["tcp"]["pos"]) - target))

            frames: list[dict[str, Any]] = []
            default_cap = int(env_cfg.get("max_episode_steps", 120 if eff_task == "push" else 400))
            if steps is None:
                max_steps = max(20, default_cap)
            else:
                max_steps = max(20, min(int(steps), max(1500, default_cap)))
            steps_run = 0
            success = False
            t_sim0 = float(snap["sim_time"])
            t0 = time.time()
            marker_pos = [float(target[0]), float(target[1]), 0.02 if eff_task == "push" else float(target[2])]
            self.engine.set_debug_marker("rl_target", marker_pos)
            for i in range(max_steps):
                snap = sim.snapshot()
                obs = observation_from_snapshot(snap, target, task=eff_task, obs_version=obs_version)
                action = np.asarray(policy.act(obs), dtype=np.float64).reshape(-1)
                a_clip = np.clip(action, -1.0, 1.0)
                q_target = sim.joint_positions()

                if action_mode == "ee_delta":
                    cur_tcp = np.asarray(sim.data.site_xpos[tcp_site_id], dtype=np.float64)
                    step_target_tcp = np.clip(cur_tcp + a_clip[:3] * ee_scale, ee_lo, ee_hi)
                    for _sub in range(action_repeat):
                        q_target = ee_delta_joint_target(
                            sim.model,
                            sim.data,
                            tcp_site_id,
                            qpos_adr,
                            dof_adr,
                            step_target_tcp,
                            slew_limit=slew_limit,
                            damping=ee_damping,
                            rot_weight=ee_rot_weight,
                            rot_gain=ee_rot_gain,
                            jacp=jacp,
                            jacr=jacr,
                        )
                        self.engine.controller.apply_direct(q_target, grip_cmd)
                        sim.step_once(force=True)
                        if eff_task == "push":
                            self.task_tracker.update(
                                sim.snapshot(),
                                extra_obstacle_pairs=sim.last_step_obstacle_pairs(),
                            )
                else:
                    for _sub in range(action_repeat):
                        q_cur = np.asarray(sim.data.qpos[qpos_adr], dtype=np.float64)
                        prev_t = np.asarray(sim.data.ctrl[:ACT_DIM], dtype=np.float64)
                        desired = q_cur + a_clip[:ACT_DIM] * action_scale
                        q_target = np.clip(
                            prev_t + np.clip(desired - prev_t, -slew_limit, slew_limit),
                            JOINT_LOW,
                            JOINT_HIGH,
                        )
                        self.engine.controller.apply_direct(q_target, grip_cmd)
                        sim.step_once(force=True)
                        if eff_task == "push":
                            self.task_tracker.update(
                                sim.snapshot(),
                                extra_obstacle_pairs=sim.last_step_obstacle_pairs(),
                            )

                steps_run += 1
                snap = sim.snapshot()
                if action_repeat > 1 or i % 2 == 0:
                    frames.append({
                        "t": round(float(snap["sim_time"]) - t_sim0, 5),
                        "q": [j["pos"] for j in snap["joints"]],
                        "qd": [j["vel"] for j in snap["joints"]],
                        "tcp": snap["tcp"],
                        "gripper": snap["gripper"]["opening_m"],
                        "action_q": [float(v) for v in q_target],
                        "action_gripper": grip_cmd,
                        "objects": [{"id": o["id"], "name": o["name"], "pos": o["pos"],
                                     "quat": o["quat"]} for o in snap["objects"]],
                        "bodies": snap.get("bodies", []),
                        "obs": [float(v) for v in obs],
                        "model_action": [float(v) for v in action],
                    })
                if eff_task == "push":
                    obj_pos = np.asarray(snap["objects"][0]["pos"], dtype=np.float64)
                    final_dist = float(np.linalg.norm(obj_pos[:2] - target[:2]))
                else:
                    tcp = np.asarray(snap["tcp"]["pos"], dtype=np.float64)
                    final_dist = float(np.linalg.norm(tcp - target))
                if final_dist <= success_tol:
                    success = True
                    break
                if realtime:
                    time.sleep(0.012 if action_repeat == 1 else 0.025)
            if realtime and steps_run > 0:
                time.sleep(0.35)
        finally:
            self.engine.clear_debug_marker("rl_target")
            self.engine.sim.set_paused(was_paused)
            with self.lock:
                self._inferring = False

        replay = None
        if record and frames:
            replay = self.replays.save(f"RL 实时演示 · {rec['name']}", frames,
                                       {"model_id": rec["id"], "task": eff_task,
                                        "target": target.tolist(), "success": success,
                                        "final_distance_m": final_dist})
        self.db.add_benchmark(f"rl_play_{eff_task}", success, time.time() - t0, final_dist,
                              {"model_id": rec["id"], "target": target.tolist(),
                               "steps": steps_run, "action_mode": action_mode,
                               "replay_id": (replay or {}).get("id")})
        err_label = "物体距目标区" if eff_task == "push" else "末端误差"
        self.db.log("info", "rl",
                    f"RL 实时演示（{eff_task}）：{'成功' if success else '未达标'}，{err_label} {final_dist * 1000:.1f} mm")
        out: dict[str, Any] = {
            "model_id": rec["id"],
            "model": rec["name"],
            "task": eff_task,
            "action_mode": action_mode,
            "obs_version": obs_version,
            "success": success,
            "final_distance_m": final_dist,
            "target": target.tolist(),
            "steps": steps_run,
            "elapsed_s": time.time() - t0,
            "replay": replay,
        }
        if eff_task == "push" and snap.get("objects"):
            out["object_pos"] = list(snap["objects"][0]["pos"])
        return out

    # ------------------------------------------------------------- 模型
    def models(self) -> list[dict[str, Any]]:
        return self.db.list_models()

    def model_load(self, model_id: int) -> dict[str, Any]:
        if not self._learning_available():
            raise LabError("PyTorch 不可用，无法加载模型", code="learning_unavailable")
        with self.lock:
            if self._inferring:
                raise LabError("策略推理进行中，暂不可切换模型", code="conflict")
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
                    "obs_dim": getattr(runner, "obs_dim", None), "act_dim": getattr(runner, "act_dim", None),
                    "obs_mode": getattr(runner, "obs_mode", "proprio"),
                    "action_mode": getattr(runner, "action_mode", "raw"),
                    "policy_hz": getattr(runner, "policy_hz", 10.0)}

    def _resolve_policy_goal_and_object(self, runner) -> tuple[list[float] | None, str | None]:
        binding = getattr(runner, "task_binding", {}) or {}
        task = self.scene.task if isinstance(self.scene.task, dict) else {}
        target_obj = task.get("target_object") or binding.get("target_object")
        target_zone = task.get("target_zone") or binding.get("target_zone")
        goal_pos: list[float] | None = None
        if self.scene.zones:
            chosen = next((z for z in self.scene.zones if z.name == target_zone), self.scene.zones[0])
            goal_pos = [float(v) for v in chosen.pos]
        elif binding.get("goal_pos"):
            goal_pos = [float(v) for v in binding["goal_pos"]]
        return goal_pos, (str(target_obj) if target_obj else None)

    def _step_policy_interpolated(
        self,
        q_target: np.ndarray,
        grip_target: float,
        steps_per_action: int,
        tracker: EpisodeTracker,
        *,
        sync_lab_tracker: bool = False,
    ) -> None:
        """在每个策略步的物理子步内将执行器目标从当前控制量线性插值到 q_target，消除阶跃过冲。"""
        sim = self.engine.sim
        controller = self.engine.controller
        n_sub = max(1, int(steps_per_action))
        q_start = sim.current_targets()
        q_end = np.asarray(q_target, dtype=np.float64).reshape(q_start.shape)
        for sub in range(1, n_sub + 1):
            alpha = sub / float(n_sub)
            q_sub = q_start * (1.0 - alpha) + q_end * alpha
            controller.apply_direct(q_sub, grip_target)
            sim.step_once(force=True)
            sub_snap = sim.snapshot()
            extra_obs = sim.last_step_obstacle_pairs()
            tracker.update(sub_snap, extra_obstacle_pairs=extra_obs)
            if sync_lab_tracker:
                self.task_tracker.update(sub_snap, extra_obstacle_pairs=extra_obs)

    def model_infer(self, steps: int = 200, hz: float | None = None,
                    model_id: int | None = None, record: bool = True,
                    *, realtime: bool = True,
                    reset_before: bool | None = None,
                    seed: int | None = None) -> dict[str, Any]:
        """用加载好的策略真实控制机械臂执行一个回合，并以 TaskEvaluator 严格判定任务完成。

        当 ``reset_before=None``（默认）时：
        - 若策略绑定了任务场景且当前场景无任务目标，自动切到绑定场景并重置；
        - 若当前任务在推理前已处于 ``satisfied=True``（如刚跑完多回合评测或上次推理成功）
          或物体已掉离桌面，自动按新随机种子重置到合法初始状态，避免 0 位移假成功。
        """
        if not self._learning_available():
            raise LabError("PyTorch 不可用", code="learning_unavailable")
        with self.lock:
            if self._inferring:
                raise LabError("已有策略推理在进行中", code="conflict")
            if model_id is not None:
                self.model_load(model_id)
            if self._loaded_policy is None:
                raise LabError("尚未加载模型，请先加载或训练一个模型", code="no_model")
            runner = self._loaded_policy["runner"]
            model_rec = self._loaded_policy["model"]
            self._inferring = True

        was_paused = bool(self.engine.sim.paused)
        try:
            controller = self.engine.controller
            if controller.is_moving():
                controller.stop()
            self.engine.sim.set_paused(True)

            binding = getattr(runner, "task_binding", {}) or {}
            bound_preset = binding.get("scene_name")
            auto_reset = False
            need_reset = bool(reset_before is True)
            need_preset_switch = False
            if reset_before is not False:
                if bound_preset and bound_preset in PRESETS and self.scene.name != bound_preset:
                    if reset_before is True:
                        need_preset_switch = True
                    elif reset_before is None and getattr(runner, "obs_mode", "proprio") == "task_state":
                        need_preset_switch = True
                        need_reset = True
                if not need_reset and reset_before is None and self.scene.task:
                    pre_snap = self.engine.sim.snapshot()
                    pre_tracker = EpisodeTracker()
                    pre_tracker.reset(pre_snap)
                    pre_eval = TaskEvaluator.evaluate(pre_snap, self.scene, pre_tracker)
                    any_dropped = any(float(o["pos"][2]) < 0.005 for o in pre_snap.get("objects", []))
                    if pre_eval.get("satisfied") or any_dropped:
                        need_reset = True
            if need_preset_switch and bound_preset:
                with self.lock:
                    self._load_preset_locked(str(bound_preset))
            if need_reset and self.scene.task:
                eff_seed = int(seed) if seed is not None else int(time.time_ns() & 0x7FFFFFFF)
                with self.lock:
                    self._reset_task_locked(seed=eff_seed, randomize=True)
                for _ in range(15):
                    self.engine.sim.step_once(force=True)
                auto_reset = True

            sim = self.engine.sim
            sim.set_paused(True)
            eff_hz = float(hz) if hz is not None else float(getattr(runner, "policy_hz", 10.0) or 10.0)
            goal_pos, target_obj = self._resolve_policy_goal_and_object(runner)
            t_sim0 = float(sim.data.time)
            snap0 = sim.snapshot()
            init_objects = {o["name"]: (o["id"], np.array(o["pos"])) for o in snap0["objects"]}
            scene_name0 = self.scene.name
            object_count0 = len(self.scene.objects)
            frames: list[dict[str, Any]] = []
            max_z: dict[str, float] = {name: float(p[1][2]) for name, p in init_objects.items()}
            tracker = EpisodeTracker()
            tracker.reset(snap0)
            self.task_tracker.reset(snap0)
            steps_per_action = max(1, int(round(self.engine.control_hz / max(eff_hz, 1.0))))
            interval = 1.0 / max(eff_hz, 1.0)
            t0 = time.time()
            max_steps = max(1, min(int(steps), 2000))
            scene_changed = False
            satisfied_streak = 0
            last_task_eval: dict[str, Any] = TaskEvaluator.evaluate(snap0, self.scene, tracker)
            has_task = bool(last_task_eval.get("has_task"))

            for i in range(max_steps):
                cur_snap = sim.snapshot()
                obs = runner.build_obs(
                    cur_snap,
                    runner.joint_names,
                    goal_pos=goal_pos,
                    target_object_name=target_obj,
                )
                action = np.asarray(runner.act(obs), dtype=np.float64).reshape(-1)
                if action.size < 7:
                    raise LabError(f"策略输出维度不足：{action.shape}", code="bad_model")
                q_now = np.asarray([j["pos"] for j in cur_snap["joints"]], dtype=np.float64)
                q_target, grip_target = runner.decode_action(
                    action, q_now, max_gripper_m=float(sim.profile.gripper.max_width_m or GRIPPER_OPEN_M)
                )
                self._step_policy_interpolated(
                    q_target, grip_target, steps_per_action, tracker, sync_lab_tracker=True
                )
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
                    "action_q": [float(v) for v in q_target],
                    "action_gripper": float(grip_target),
                    "objects": [{"id": o["id"], "name": o["name"], "pos": o["pos"], "quat": o["quat"]}
                                for o in snap["objects"]],
                    "bodies": snap.get("bodies", []),
                    "obs": [float(v) for v in obs],
                    "model_action": [float(v) for v in action],
                })
                if has_task:
                    last_task_eval = TaskEvaluator.evaluate(snap, self.scene, tracker)
                    if last_task_eval.get("satisfied"):
                        satisfied_streak += 1
                        if satisfied_streak >= 5:
                            break
                    else:
                        satisfied_streak = 0
                if realtime:
                    deadline = t0 + interval * (i + 1)
                    remaining = deadline - time.time()
                    if remaining > 0:
                        time.sleep(remaining)

            final_snap = sim.snapshot()
            final_objects = {o["name"]: (o["id"], np.array(o["pos"])) for o in final_snap["objects"]}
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

            last_task_eval = TaskEvaluator.evaluate(final_snap, self.scene, tracker)
            if last_task_eval.get("has_task"):
                eval_mode = "task_evaluator"
                success = bool(last_task_eval["satisfied"] and not scene_changed)
            else:
                eval_mode = "heuristic_fallback"
                lifted_ok = any(v is not None and v > 0.015 and on_table.get(k) is not False
                                for k, v in lifted.items())
                success = bool(lifted_ok and not scene_changed)

            self.stats["inferences"] += 1
            if success:
                self.medals.award("first_model_inference")
            replay = None
            if record and frames:
                replay = self.replays.save(
                    f"策略推理 {model_rec['name']}", frames,
                    {"model_id": model_rec["id"], "success": success,
                     "eval_mode": eval_mode, "task_eval": last_task_eval,
                     "object_displacement": moved, "object_max_lift": lifted,
                     "steps": len(frames), "hz": eff_hz, "scene_changed": scene_changed},
                )
            self.db.log(
                "info", "inference",
                f"策略推理完成 success={success} ({eval_mode}) steps={len(frames)}",
                {"displacement": moved, "max_lift": lifted, "on_table": on_table,
                 "task_eval": last_task_eval, "eval_mode": eval_mode,
                 "scene_changed": scene_changed,
                 "model_id": model_rec["id"],
                 "elapsed_s": time.time() - t0},
            )
            if scene_changed:
                self.db.log("warn", "inference", "推理期间场景被重建，位移统计已标记为失效")
            return {"steps": len(frames), "success": success, "eval_mode": eval_mode,
                    "task_eval": last_task_eval, "auto_reset": auto_reset,
                    "object_displacement": moved, "object_max_lift": lifted,
                    "on_table": on_table, "scene_changed": scene_changed, "replay": replay,
                    "model": model_rec["name"],
                    "sim_duration_s": float(sim.data.time) - t_sim0,
                    "elapsed_s": time.time() - t0}
        finally:
            try:
                self.engine.sim.set_paused(was_paused)
            except Exception:
                pass
            with self.lock:
                self._inferring = False

    def model_eval(
        self,
        model_id: int | None = None,
        *,
        episodes: int = 10,
        eval_seed: int = 1000,
        randomize: bool = True,
        max_steps: int = 120,
        object_jitter_xy: float | None = None,
        preset: str | None = None,
    ) -> dict[str, Any]:
        """在固定测试种子集上运行 N 回合真实 MuJoCo 闭环评估，严格以 TaskEvaluator 统计成功率。"""
        with self.lock:
            if self._inferring:
                raise LabError("已有策略推理在进行中", code="conflict")
            if model_id is not None:
                self.model_load(model_id)
            if self._loaded_policy is None:
                raise LabError("尚未加载模型，请先加载或传入 model_id", code="no_model")
            runner = self._loaded_policy["runner"]
            rec = self._loaded_policy["model"]
            self._inferring = True

        was_paused = bool(self.engine.sim.paused)
        t0 = time.monotonic()
        per_episode: list[dict[str, Any]] = []
        successes = 0
        total_steps = 0

        try:
            controller = self.engine.controller
            if controller.is_moving():
                controller.stop()
            self.engine.sim.set_paused(True)

            binding = getattr(runner, "task_binding", {}) or {}
            target_preset = preset or binding.get("scene_name")
            if target_preset and target_preset in PRESETS and self.scene.name != target_preset:
                with self.lock:
                    self._load_preset_locked(str(target_preset))
            if not self.scene.task:
                raise LabError("当前场景未配置 TaskSpec 任务目标，无法执行任务级多回合评估", code="no_task")

            n_ep = max(1, min(int(episodes), 50))
            eff_hz = float(getattr(runner, "policy_hz", 10.0) or 10.0)
            steps_per_action = max(1, int(round(self.engine.control_hz / max(eff_hz, 1.0))))
            max_policy_steps = max(10, min(int(max_steps), 600))
            sim = self.engine.sim
            sim.set_paused(True)
            t0 = time.monotonic()

            for i in range(n_ep):
                seed = int(eval_seed) + i
                with self.lock:
                    self._reset_task_locked(
                        seed=seed,
                        randomize=bool(randomize),
                        object_jitter_xy=object_jitter_xy,
                    )
                for _ in range(15):
                    sim.step_once(force=True)
                snap0 = sim.snapshot()
                tracker = EpisodeTracker()
                tracker.reset(snap0)
                goal_pos, target_obj = self._resolve_policy_goal_and_object(runner)

                ep_steps = 0
                satisfied_streak = 0
                for step_idx in range(max_policy_steps):
                    cur_snap = sim.snapshot()
                    obs = runner.build_obs(
                        cur_snap,
                        runner.joint_names,
                        goal_pos=goal_pos,
                        target_object_name=target_obj,
                    )
                    action = np.asarray(runner.act(obs), dtype=np.float64).reshape(-1)
                    q_now = np.asarray([j["pos"] for j in cur_snap["joints"]], dtype=np.float64)
                    q_target, grip_target = runner.decode_action(
                        action, q_now, max_gripper_m=float(sim.profile.gripper.max_width_m or GRIPPER_OPEN_M)
                    )
                    self._step_policy_interpolated(q_target, grip_target, steps_per_action, tracker)
                    ep_steps = step_idx + 1
                    ev = TaskEvaluator.evaluate(sim.snapshot(), self.scene, tracker)
                    if ev["satisfied"]:
                        satisfied_streak += 1
                        if satisfied_streak >= 4:
                            break
                    else:
                        satisfied_streak = 0

                final_ev = TaskEvaluator.evaluate(sim.snapshot(), self.scene, tracker)
                ok = bool(final_ev["satisfied"])
                successes += int(ok)
                total_steps += ep_steps
                per_episode.append({
                    "seed": seed,
                    "success": ok,
                    "steps": ep_steps,
                    "progress": final_ev.get("progress", 0.0),
                    "metrics": final_ev.get("metrics", {}),
                    "predicates": final_ev.get("predicates", []),
                })
        finally:
            try:
                self.engine.sim.set_paused(was_paused)
            except Exception:
                pass
            with self.lock:
                self._inferring = False

        elapsed = time.monotonic() - t0
        rate = float(successes) / float(n_ep)
        mean_steps = float(total_steps) / float(n_ep)
        task_id = str((self.scene.task or {}).get("task_id", self.scene.name))
        self.db.add_benchmark(
            f"bc_eval_{task_id}",
            rate >= 0.7,
            elapsed,
            None,
            {
                "model_id": rec["id"],
                "model": rec["name"],
                "episodes": n_ep,
                "successes": successes,
                "success_rate": rate,
                "eval_seed": int(eval_seed),
                "randomize": bool(randomize),
                "mean_steps": round(mean_steps, 2),
            },
        )
        self.db.log(
            "info",
            "inference",
            f"BC 模型 {rec['name']} 闭环评估（{task_id}, seed={eval_seed}）："
            f"{successes}/{n_ep} ({rate * 100:.0f}%)",
        )
        return {
            "model_id": rec["id"],
            "model": rec["name"],
            "task": task_id,
            "scene": self.scene.name,
            "episodes": n_ep,
            "successes": successes,
            "success_rate": round(rate, 4),
            "eval_seed": int(eval_seed),
            "randomize": bool(randomize),
            "mean_steps": round(mean_steps, 2),
            "elapsed_s": round(elapsed, 3),
            "per_episode": per_episode,
        }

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
