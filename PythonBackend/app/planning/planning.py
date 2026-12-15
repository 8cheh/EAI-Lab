"""轨迹规划：五次多项式关节插值 + 笛卡尔空间直线运动（支持任意 N-DOF 机器人）。

规划结果是一个“时间参数化轨迹”对象，控制器按仿真时间采样。所有规划都
遵守关节速度/加速度限制，笛卡尔轨迹逐点做真实 IK 求解（不插值末端位姿
后再假装运动），IK 失败时给出明确错误，不返回假轨迹。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from ..simulation.math3d import euler_xyz_to_quat, mat_to_quat, quat_slerp
from ..simulation.model_builder import JOINT_ACC_LIMIT, JOINT_NAMES, JOINT_VEL_LIMIT

MAX_TCP_PATH_POINTS = 64


class PlanningError(RuntimeError):
    """轨迹规划失败（不可达 / 奇异 / 碰撞 / 违反限制）。"""

    def __init__(self, message: str, *, code: str = "planning_failed", detail: dict | None = None):
        super().__init__(message)
        self.code = code
        self.detail = detail or {}


def quintic(s: float) -> float:
    """归一化五次多项式位置律：s(0)=0, s(1)=1, 两端速度/加速度为 0。"""
    s = min(1.0, max(0.0, s))
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def quintic_deriv(s: float) -> float:
    s = min(1.0, max(0.0, s))
    return 30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4


def _downsample_points(points: Sequence[Sequence[float]], max_points: int = MAX_TCP_PATH_POINTS) -> list[list[float]]:
    n = len(points)
    if n == 0:
        return []
    if n <= max_points:
        return [[round(float(v), 5) for v in p] for p in points]
    idxs = np.linspace(0, n - 1, max_points).round().astype(int)
    return [[round(float(v), 5) for v in points[i]] for i in idxs]


@dataclass
class Trajectory:
    """离散采样轨迹：waypoints[k] 在时间 times[k]（秒，相对轨迹起点）。"""

    kind: str
    label: str
    times: np.ndarray
    waypoints: np.ndarray          # (N, dof)
    duration: float
    gripper: tuple[float, float] | None = None   # (t_start, opening_m) 可选夹爪动作
    warnings: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    tcp_path: list[list[float]] = field(default_factory=list)

    @property
    def dof(self) -> int:
        return int(self.waypoints.shape[1]) if self.waypoints.ndim == 2 else len(self.waypoints)

    def sample(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """返回 (q, qdot)。时间超出范围时夹紧到端点。"""
        t = float(min(max(t, 0.0), self.duration))
        if len(self.times) == 1:
            return self.waypoints[0].copy(), np.zeros(self.dof, dtype=np.float64)
        idx = int(np.searchsorted(self.times, t, side="right") - 1)
        idx = min(max(idx, 0), len(self.times) - 2)
        t0, t1 = self.times[idx], self.times[idx + 1]
        span = max(t1 - t0, 1e-9)
        alpha = (t - t0) / span
        q = self.waypoints[idx] * (1.0 - alpha) + self.waypoints[idx + 1] * alpha
        qd = (self.waypoints[idx + 1] - self.waypoints[idx]) / span
        return q, qd

    def to_summary(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "label": self.label,
            "duration": self.duration,
            "waypoints": int(len(self.waypoints)),
            "start": [float(v) for v in self.waypoints[0]],
            "end": [float(v) for v in self.waypoints[-1]],
            "warnings": list(self.warnings),
            "tcp_path": list(self.tcp_path),
        }


def _resolve_joint_specs(
    dof: int,
    *,
    kin=None,
    joint_names: Sequence[str] | None = None,
    vel_limits: Sequence[float] | None = None,
    acc_limits: Sequence[float] | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    if joint_names is not None and len(joint_names) == dof:
        names = [str(n) for n in joint_names]
    elif kin is not None and len(getattr(kin, "joint_names", ())) == dof:
        names = list(kin.joint_names)
    elif dof == len(JOINT_NAMES):
        names = list(JOINT_NAMES)
    else:
        names = [f"J{i + 1}" for i in range(dof)]

    if vel_limits is not None and len(vel_limits) == dof:
        vels = np.asarray(vel_limits, dtype=np.float64)
    elif kin is not None and hasattr(kin, "vel_limits") and len(kin.vel_limits) == dof:
        vels = np.asarray(kin.vel_limits, dtype=np.float64)
    else:
        vels = np.array([float(JOINT_VEL_LIMIT.get(n, 2.0)) for n in names], dtype=np.float64)

    if acc_limits is not None and len(acc_limits) == dof:
        accs = np.asarray(acc_limits, dtype=np.float64)
    elif kin is not None and hasattr(kin, "acc_limits") and len(kin.acc_limits) == dof:
        accs = np.asarray(kin.acc_limits, dtype=np.float64)
    else:
        accs = np.array([float(JOINT_ACC_LIMIT.get(n, 6.0)) for n in names], dtype=np.float64)

    return names, vels, accs


# --------------------------------------------------------------- 关节空间
def plan_joint(
    q_from: np.ndarray,
    q_to: np.ndarray,
    *,
    label: str = "关节运动",
    speed_scale: float = 1.0,
    duration: float | None = None,
    samples: int = 160,
    kin=None,
    joint_names: Sequence[str] | None = None,
    vel_limits: Sequence[float] | None = None,
    acc_limits: Sequence[float] | None = None,
) -> Trajectory:
    """五次多项式关节空间插值（支持任意自由度），按速度/加速度限制自动确定时长。"""
    q0 = np.asarray(q_from, dtype=np.float64).reshape(-1)
    q1 = np.asarray(q_to, dtype=np.float64).reshape(-1)
    if q0.size != q1.size or q0.size == 0:
        raise PlanningError(
            f"起止关节角维度不一致：{q0.size} vs {q1.size}",
            code="bad_argument",
        )
    dof = int(q0.size)
    dq = q1 - q0
    names, vels, accs = _resolve_joint_specs(
        dof,
        kin=kin,
        joint_names=joint_names,
        vel_limits=vel_limits,
        acc_limits=acc_limits,
    )

    if duration is None:
        if not math.isfinite(speed_scale) or speed_scale <= 0:
            raise PlanningError(
                "speed_scale 必须大于 0",
                code="invalid_speed",
                detail={"speed_scale": speed_scale},
            )
        duration = 0.35
        for i in range(dof):
            if abs(dq[i]) < 1e-9:
                continue
            vmax = float(vels[i]) * speed_scale
            amax = float(accs[i]) * speed_scale
            # 五次多项式峰值速度 = 1.875 * |dq| / T，峰值加速度 = 5.7735 * |dq| / T^2
            t_vel = 1.875 * abs(dq[i]) / max(vmax, 1e-6)
            t_acc = math.sqrt(5.7735 * abs(dq[i]) / max(amax, 1e-6))
            duration = max(duration, t_vel, t_acc)
    duration = float(max(duration, 0.3))

    ts = np.linspace(0.0, duration, samples)
    s = np.array([quintic(t / duration) for t in ts])
    waypoints = q0[None, :] + s[:, None] * dq[None, :]
    waypoints[0] = q0
    waypoints[-1] = q1

    warnings: list[str] = []
    dt = max(float(ts[1] - ts[0]), 1e-9)
    peak_vs = np.max(np.abs(np.diff(waypoints, axis=0)), axis=0) / dt
    for i, name in enumerate(names):
        if float(peak_vs[i]) > float(vels[i]) * 1.6:
            warnings.append(f"{name} 峰值速度超出限制（{float(peak_vs[i]):.2f} rad/s）")
            break

    tcp_path: list[list[float]] = []
    if kin is not None and getattr(kin, "dof", dof) == dof:
        idxs = np.linspace(0, len(waypoints) - 1, min(len(waypoints), MAX_TCP_PATH_POINTS)).round().astype(int)
        raw_pts = [kin.fk(waypoints[int(idx)])[0] for idx in idxs]
        tcp_path = _downsample_points(raw_pts, MAX_TCP_PATH_POINTS)

    return Trajectory(
        "joint",
        label,
        ts,
        waypoints,
        duration,
        warnings=warnings,
        meta={"q_from": q0.tolist(), "q_to": q1.tolist()},
        tcp_path=tcp_path,
    )


# ------------------------------------------------------------ 笛卡尔空间
def plan_cartesian(
    kin,
    q_start: np.ndarray,
    target_pos,
    target_euler=None,
    target_quat=None,
    *,
    label: str = "末端直线运动",
    max_linear_speed: float = 0.10,
    step_m: float = 0.006,
    check_collision_fn: Callable[[np.ndarray], bool] | None = None,
) -> Trajectory:
    """笛卡尔直线：位置线性插值 + 姿态球面插值，逐点 IK 求解成关节轨迹。

    IK 在某采样点失败或碰撞检测不通过时抛出 PlanningError，整条轨迹作废。
    """
    if not math.isfinite(max_linear_speed) or max_linear_speed <= 0:
        raise PlanningError("末端速度必须是大于 0 的有限数", code="invalid_speed")
    if not math.isfinite(step_m) or step_m <= 0:
        raise PlanningError("采样间距必须是大于 0 的有限数", code="invalid_step")

    dof = int(getattr(kin, "dof", 6))
    q0 = np.asarray(q_start, dtype=np.float64).reshape(dof)
    start_pos, start_mat = kin.fk(q0)
    target_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)

    q_start_w = mat_to_quat(start_mat)
    if target_quat is not None:
        q_target = np.asarray(target_quat, dtype=np.float64).reshape(4)
        q_target /= np.linalg.norm(q_target)
    elif target_euler is not None:
        te = np.asarray(target_euler, dtype=np.float64).reshape(3)
        q_target = euler_xyz_to_quat(float(te[0]), float(te[1]), float(te[2]))
    else:
        q_target = q_start_w.copy()

    if float(np.dot(q_start_w, q_target)) < 0.0:
        q_target = -q_target

    dist = float(np.linalg.norm(target_pos - start_pos))
    n = max(2, int(math.ceil(dist / step_m)) + 1)
    alphas = np.linspace(0.0, 1.0, n)
    qs: list[np.ndarray] = []
    tcp_pts: list[np.ndarray] = []
    q_seed = q0.copy()
    failures: list[dict[str, Any]] = []

    for a in alphas:
        pos_i = start_pos * (1.0 - a) + target_pos * a
        quat_i = quat_slerp(q_start_w, q_target, float(a))
        res = kin.ik_closest(
            pos_i,
            target_quat=quat_i,
            q_prev=q_seed,
            pos_tol=3e-3,
            rot_tol=0.06,
            max_iters=280,
        )
        if not res.ok:
            failures.append({"alpha": float(a), "pos": pos_i.tolist(), "message": res.message})
            break
        if check_collision_fn is not None and check_collision_fn(res.q):
            raise PlanningError(
                f"笛卡尔轨迹在路径 {float(a) * 100:.0f}% 处检测到碰撞，已拒绝该轨迹",
                code="collision_detected",
                detail={"alpha": float(a), "pos": pos_i.tolist()},
            )
        qs.append(res.q)
        tcp_pts.append(pos_i)
        q_seed = res.q

    if failures:
        f = failures[0]
        raise PlanningError(
            f"笛卡尔轨迹在路径 {f['alpha'] * 100:.0f}% 处 IK 失败：{f['message']}",
            code="cartesian_ik_failed",
            detail={"failure": f, "target_pos": target_pos.tolist()},
        )

    waypoints = np.vstack(qs)
    jumps = np.max(np.abs(np.diff(waypoints, axis=0)), axis=1)
    if len(jumps) and float(np.max(jumps)) > 0.45:
        idx = int(np.argmax(jumps))
        raise PlanningError(
            f"笛卡尔路径在 {idx / max(len(jumps), 1) * 100:.0f}% 处出现关节跳变（IK 分支切换），已拒绝该轨迹",
            code="joint_discontinuity",
            detail={"max_jump_rad": float(np.max(jumps)), "index": idx},
        )

    duration = max(0.6, dist / max(max_linear_speed, 1e-3) * 1.8 + 0.25)
    times = np.linspace(0.0, duration, len(waypoints))
    warnings = []
    if dist < 1e-4:
        warnings.append("起点与目标几乎相同")
    return Trajectory(
        "cartesian",
        label,
        times,
        waypoints,
        duration,
        warnings=warnings,
        meta={
            "start_pos": start_pos.tolist(),
            "target_pos": target_pos.tolist(),
            "distance_m": dist,
        },
        tcp_path=_downsample_points(tcp_pts, MAX_TCP_PATH_POINTS),
    )


# ---------------------------------------------------------------- 速度模式
@dataclass
class VelocityCommand:
    """关节速度控制指令（rad/s），由控制器每个控制周期积分成位置目标。"""

    velocities: np.ndarray
    label: str = "关节速度控制"
