"""机械臂控制器：把规划好的轨迹按控制周期送给 MuJoCo 执行（支持任意 N-DOF）。

控制器不计算物理，只负责：
- 每个控制周期采样轨迹、写执行器目标；
- 维护运动状态机（空闲 / 轨迹 / 速度模式 / 停止）；
- 提供夹爪、停止、等待等原子操作；
- 通过回调把运动完成/失败事件抛给上层（API、勋章、实验记录）。
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from ..kinematics.kinematics import Kinematics
from ..planning.planning import PlanningError, Trajectory, plan_cartesian, plan_joint
from ..simulation.model_builder import FINGER_CLOSED
from ..simulation.simulator import MAX_CTRL_STEP, Simulator

GRIPPER_OPEN_M = FINGER_CLOSED * 2.0  # 0.056 m（EAI-A6 默认开口，保持导出兼容）


@dataclass
class MotionState:
    kind: str = "idle"            # idle | joint | cartesian | velocity | gripping
    label: str = ""
    trajectory: Trajectory | None = None
    start_tick: int = 0
    progress: float = 0.0
    done: bool = False
    error: str | None = None
    velocities: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "label": self.label,
            "active": self.kind != "idle",
            "progress": round(float(self.progress), 4),
            "done": self.done,
            "error": self.error,
            "duration": self.trajectory.duration if self.trajectory else None,
        }


class RobotController:
    def __init__(self, sim: Simulator, kin: Kinematics, *, control_hz: float = 100.0) -> None:
        self.sim = sim
        self.kin = kin
        self.control_hz = control_hz
        self.lock = threading.RLock()
        self.motion = MotionState()
        self._tick_count = 0
        self.gripper_target_m = float(sim.profile.gripper.max_width_m or GRIPPER_OPEN_M)
        self._listeners: list[Callable[[str, dict[str, Any]], None]] = []
        self.last_error: str | None = None
        self.motion_history: list[dict[str, Any]] = []
        self._stop_flag = False

    @property
    def dof(self) -> int:
        return self.sim.binding.dof

    @property
    def max_gripper_open_m(self) -> float:
        return float(self.sim.profile.gripper.max_width_m)

    # ------------------------------------------------------------- 事件
    def add_listener(self, fn: Callable[[str, dict[str, Any]], None]) -> None:
        self._listeners.append(fn)

    def _emit(self, event: str, payload: dict[str, Any]) -> None:
        for fn in list(self._listeners):
            try:
                fn(event, payload)
            except Exception:  # pragma: no cover - 监听器异常不影响控制循环
                pass

    # ------------------------------------------------------------- 状态
    def is_moving(self) -> bool:
        with self.lock:
            return self.motion.kind != "idle"

    def state(self) -> dict[str, Any]:
        with self.lock:
            d = self.motion.to_dict()
            d["gripper_target_m"] = self.gripper_target_m
            d["last_error"] = self.last_error
            return d

    # ------------------------------------------------------------- 控制周期
    def tick(self) -> None:
        """由仿真循环每个控制周期调用一次。"""
        with self.lock:
            self._tick_count += 1
            if self.motion.kind == "idle":
                return

            if self.motion.kind == "velocity":
                self._tick_velocity()
                return

            if self.motion.trajectory is not None:
                t = (self._tick_count - self.motion.start_tick) / self.control_hz
                traj = self.motion.trajectory
                q, _qd = traj.sample(t)
                self.sim.set_joint_targets(q)
                self.motion.progress = min(1.0, t / max(traj.duration, 1e-6))
                if t >= traj.duration:
                    self._finish_motion(success=True)
                return

    def _tick_velocity(self) -> None:
        vel = self.motion.velocities
        if vel is None:
            self._finish_motion(success=True)
            return
        q = self.sim.joint_positions()
        dt = 1.0 / self.control_hz
        q_next = q + vel * dt
        clamped = q_next.copy()
        hit_limit = False
        lower = self.sim.binding.arm_lower
        upper = self.sim.binding.arm_upper
        for i in range(self.dof):
            lo, hi = float(lower[i]), float(upper[i])
            if clamped[i] <= lo + 1e-4 or clamped[i] >= hi - 1e-4:
                hit_limit = True
            clamped[i] = min(max(clamped[i], lo), hi)
        self.sim.set_joint_targets(clamped)
        self.motion.progress = min(1.0, self.motion.progress + dt / 30.0)
        if hit_limit:
            self._finish_motion(success=True, note="到达关节限位")
        elif self._stop_flag:
            self._finish_motion(success=True, note="速度模式已停止")

    def _finish_motion(self, *, success: bool, note: str | None = None) -> None:
        kind = self.motion.kind
        label = self.motion.label
        traj = self.motion.to_dict()
        self.motion.kind = "idle"
        self.motion.done = True
        self.motion.progress = 1.0
        self.motion.trajectory = None
        self.motion.velocities = None
        self._stop_flag = False
        q = self.sim.joint_positions()
        self.sim.set_joint_targets(q)  # 保持当前位置，避免松劲
        event = {
            "kind": kind,
            "label": label,
            "success": success,
            "note": note,
            "q": [float(v) for v in q],
            "trajectory": traj,
        }
        self.motion_history.append(event)
        if len(self.motion_history) > 200:
            self.motion_history.pop(0)
        self._emit("motion_done", event)

    # ------------------------------------------------------------- 运动指令
    def move_j(self, q: np.ndarray, *, speed: float = 1.0, label: str | None = None) -> dict[str, Any]:
        with self.lock:
            q_target = self.kin.clamp(np.asarray(q, dtype=np.float64).reshape(self.dof))
            q_now = self.sim.joint_positions()
            traj = plan_joint(
                q_now,
                q_target,
                label=label or "关节运动",
                speed_scale=speed,
                kin=self.kin,
            )
            self.motion = MotionState(
                kind="joint",
                label=traj.label,
                trajectory=traj,
                start_tick=self._tick_count,
            )
            self._stop_flag = False
            self._emit("motion_start", {
                "kind": "joint",
                "label": traj.label,
                "duration": traj.duration,
                "q_from": q_now.tolist(),
                "q_to": q_target.tolist(),
                "tcp_path": traj.tcp_path,
            })
            return self.state()

    def move_l(
        self,
        position,
        *,
        euler=None,
        quat=None,
        speed: float = 0.1,
        label: str | None = None,
        check_obstacles: bool = True,
    ) -> dict[str, Any]:
        """笛卡尔直线运动到目标位姿。会先规划（逐点 IK），规划失败抛 PlanningError。"""
        with self.lock:
            q_now = self.sim.joint_positions()
            pos = np.asarray(position, dtype=np.float64).reshape(3)
            try:
                traj = plan_cartesian(
                    self.kin,
                    q_now,
                    pos,
                    target_euler=euler,
                    target_quat=quat,
                    label=label or "末端直线运动",
                    max_linear_speed=speed,
                    check_obstacles=check_obstacles,
                )
            except PlanningError as exc:
                self.last_error = str(exc)
                self._emit("motion_error", {
                    "label": label or "末端直线运动",
                    "error": str(exc),
                    "code": exc.code,
                    "detail": exc.detail,
                })
                raise
            self.motion = MotionState(
                kind="cartesian",
                label=traj.label,
                trajectory=traj,
                start_tick=self._tick_count,
            )
            self._stop_flag = False
            self._emit("motion_start", {
                "kind": "cartesian",
                "label": traj.label,
                "duration": traj.duration,
                "target": pos.tolist(),
                "tcp_path": traj.tcp_path,
            })
            return self.state()

    def execute_trajectory(self, traj: Trajectory, *, label: str | None = None) -> dict[str, Any]:
        """执行已经规划好的离散轨迹（保留规划阶段的采样与跳变检查结果）。"""
        with self.lock:
            if not isinstance(traj, Trajectory):
                raise TypeError("只能执行 Trajectory 轨迹对象")
            self.motion = MotionState(
                kind=traj.kind,
                label=label or traj.label,
                trajectory=traj,
                start_tick=self._tick_count,
            )
            self._stop_flag = False
            self._emit("motion_start", {
                "kind": traj.kind,
                "label": traj.label,
                "duration": traj.duration,
                "waypoints": len(traj.waypoints),
                "tcp_path": traj.tcp_path,
            })
            return self.state()

    def move_velocity(self, velocities, *, label: str = "关节速度控制") -> dict[str, Any]:
        with self.lock:
            v = np.asarray(velocities, dtype=np.float64).reshape(self.dof)
            self.motion = MotionState(
                kind="velocity",
                label=label,
                velocities=v.copy(),
                start_tick=self._tick_count,
            )
            self._stop_flag = False
            self._emit("motion_start", {
                "kind": "velocity",
                "label": label,
                "velocities": v.tolist(),
            })
            return self.state()

    def stop(self) -> dict[str, Any]:
        with self.lock:
            was = self.motion.kind
            if was == "idle":
                return self.state()
            self._stop_flag = True
            q = self.sim.joint_positions()
            self.sim.set_joint_targets(q)
            self.motion.kind = "idle"
            self.motion.done = True
            self.motion.trajectory = None
            self.motion.velocities = None
            self._emit("motion_stopped", {"was": was})
            return self.state()

    # ------------------------------------------------------------- 夹爪
    def gripper(self, opening_m: float) -> dict[str, Any]:
        with self.lock:
            max_w = self.max_gripper_open_m
            self.gripper_target_m = float(min(max(opening_m, 0.0), max_w)) if max_w > 0 else 0.0
            self.sim.set_gripper_opening(self.gripper_target_m)
            self._emit("gripper", {"opening_m": self.gripper_target_m})
            return {"opening_m": self.gripper_target_m}

    def gripper_open(self) -> dict[str, Any]:
        return self.gripper(self.max_gripper_open_m)

    def gripper_close(self) -> dict[str, Any]:
        return self.gripper(0.0)

    def apply_direct(self, q: np.ndarray, gripper_opening: float) -> None:
        """直接把关节目标与夹爪目标写入执行器（策略推理/闭环控制用）。"""
        with self.lock:
            q_arr = np.asarray(q, dtype=np.float64).reshape(self.dof)
            prev = self.sim.current_targets()
            limited = prev + np.clip(q_arr - prev, -MAX_CTRL_STEP, MAX_CTRL_STEP)
            self.sim.set_joint_targets(limited)
            max_w = self.max_gripper_open_m
            self.gripper_target_m = float(np.clip(gripper_opening, 0.0, max_w)) if max_w > 0 else 0.0
            self.sim.set_gripper_opening(self.gripper_target_m)

    # ------------------------------------------------------------- 便捷动作
    def home(self, *, speed: float = 1.0) -> dict[str, Any]:
        q_home = self.sim.profile.default_home_qpos()
        return self.move_j(q_home, speed=speed, label="回到初始位姿")

    def jog_joint(self, index: int, delta_rad: float) -> dict[str, Any]:
        q = self.sim.joint_positions()
        q[index] += float(delta_rad)
        jname = self.sim.profile.arm_joints[index]
        return self.move_j(q, speed=0.6, label=f"{jname} 点动")

    def wait_motion(self, timeout: float = 30.0, poll: float = 0.02) -> bool:
        """阻塞等待当前运动结束（供用户脚本/节点流程使用）。"""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            with self.lock:
                if self.motion.kind == "idle":
                    return True
            time.sleep(poll)
        return False
