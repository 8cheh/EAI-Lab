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
from ..tasks.task_spec import fixture_world_aabb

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
def _has_scene_obstacles(kin) -> bool:
    binding = getattr(kin, "binding", None)
    if binding is None:
        return False
    return "obstacle" in binding.geom_roles.values()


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
    check_obstacles: bool = True,
) -> Trajectory:
    """笛卡尔直线：位置线性插值 + 姿态球面插值，逐点 IK 求解成关节轨迹。

    IK 在某采样点失败或碰撞检测不通过时抛出 PlanningError，整条轨迹作废。
    当场景存在静态障碍物且 ``check_obstacles=True`` 时，自动检测机械臂/夹爪与障碍物干涉。
    """
    if not math.isfinite(max_linear_speed) or max_linear_speed <= 0:
        raise PlanningError("末端速度必须是大于 0 的有限数", code="invalid_speed")
    if not math.isfinite(step_m) or step_m <= 0:
        raise PlanningError("采样间距必须是大于 0 的有限数", code="invalid_step")

    effective_collision_fn = check_collision_fn
    if effective_collision_fn is None and check_obstacles and _has_scene_obstacles(kin):
        if hasattr(kin, "is_state_colliding"):
            effective_collision_fn = lambda q: bool(
                kin.is_state_colliding(q, include_obstacles=True, include_table=False)
            )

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
        if effective_collision_fn is not None and effective_collision_fn(res.q):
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


# ------------------------------------------------------------ 避障轨迹规划
def _edge_free(
    q_a: np.ndarray,
    q_b: np.ndarray,
    check_collision_fn: Callable[[np.ndarray], bool],
    resolution: float = 0.05,
) -> bool:
    dist = float(np.linalg.norm(q_b - q_a))
    steps = max(1, int(math.ceil(dist / max(resolution, 1e-3))))
    for i in range(1, steps + 1):
        alpha = i / float(steps)
        q = q_a * (1.0 - alpha) + q_b * alpha
        if check_collision_fn(q):
            return False
    return True


def _time_parameterize_path(
    path: Sequence[np.ndarray],
    *,
    kin,
    label: str,
    kind: str = "collision_free",
    speed_scale: float = 1.0,
    samples: int = 180,
    meta: dict[str, Any] | None = None,
) -> Trajectory:
    """沿已验证无碰撞的分段关节路径做弧长五次多项式时间参数化。

    所有重采样点严格落在验证过的直线关节段上，绝不因样条过冲撞入障碍物，
    且起止速度与加速度平滑为零。
    """
    pts = [np.asarray(p, dtype=np.float64).reshape(-1) for p in path]
    dof = int(pts[0].size)
    names, vels, accs = _resolve_joint_specs(dof, kin=kin)
    if not math.isfinite(speed_scale) or speed_scale <= 0:
        raise PlanningError("speed_scale 必须大于 0", code="invalid_speed")

    seg_lens = [float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1)]
    cum = [0.0]
    for sl in seg_lens:
        cum.append(cum[-1] + sl)
    total_len = cum[-1]

    # 按各段最慢关节速度/加速度估算总时长
    duration = 0.45
    total_abs_dq = np.zeros(dof, dtype=np.float64)
    for i in range(len(pts) - 1):
        total_abs_dq += np.abs(pts[i + 1] - pts[i])
    for j in range(dof):
        if total_abs_dq[j] < 1e-9:
            continue
        vmax = float(vels[j]) * speed_scale
        amax = float(accs[j]) * speed_scale
        t_vel = 1.875 * float(total_abs_dq[j]) / max(vmax, 1e-6)
        t_acc = math.sqrt(5.7735 * float(total_abs_dq[j]) / max(amax, 1e-6))
        duration = max(duration, t_vel, t_acc)
    duration = float(max(duration, 0.45))

    n_samples = max(20, int(samples))
    ts = np.linspace(0.0, duration, n_samples)
    waypoints = np.zeros((n_samples, dof), dtype=np.float64)
    if total_len < 1e-9:
        waypoints[:] = pts[0]
    else:
        for k, t in enumerate(ts):
            arc = quintic(float(t) / duration) * total_len
            seg_idx = 0
            while seg_idx < len(seg_lens) - 1 and cum[seg_idx + 1] < arc:
                seg_idx += 1
            sl = seg_lens[seg_idx]
            local = 0.0 if sl < 1e-12 else (arc - cum[seg_idx]) / sl
            local = min(1.0, max(0.0, local))
            waypoints[k] = pts[seg_idx] * (1.0 - local) + pts[seg_idx + 1] * local
        waypoints[0] = pts[0]
        waypoints[-1] = pts[-1]

    tcp_path: list[list[float]] = []
    if kin is not None and getattr(kin, "dof", dof) == dof:
        idxs = np.linspace(0, len(waypoints) - 1, min(len(waypoints), MAX_TCP_PATH_POINTS)).round().astype(int)
        raw_pts = [kin.fk(waypoints[int(idx)])[0] for idx in idxs]
        tcp_path = _downsample_points(raw_pts, MAX_TCP_PATH_POINTS)

    out_meta = {
        "q_from": pts[0].tolist(),
        "q_to": pts[-1].tolist(),
        "path_nodes": len(pts),
        "joint_length_rad": round(total_len, 4),
    }
    if meta:
        out_meta.update(meta)
    return Trajectory(
        kind=kind,
        label=label,
        times=ts,
        waypoints=waypoints,
        duration=duration,
        warnings=[],
        meta=out_meta,
        tcp_path=tcp_path,
    )


def plan_collision_free(
    kin,
    q_start: Sequence[float] | np.ndarray,
    q_goal: Sequence[float] | np.ndarray,
    *,
    label: str = "避障轨迹规划",
    max_iters: int = 800,
    step_rad: float = 0.22,
    edge_resolution: float = 0.05,
    shortcut_rounds: int = 60,
    seed: int = 0,
    speed_scale: float = 1.0,
    check_collision_fn: Callable[[np.ndarray], bool] | None = None,
) -> Trajectory:
    """关节空间 Bi-directional RRT-Connect 避障规划 + 随机剪枝 + 五次多项式时间参数化。

    所有状态与连边均通过真实 MuJoCo 碰撞检测（含桌面、障碍物与自碰撞）。
    """
    dof = int(getattr(kin, "dof", 6))
    q0 = kin.clamp(np.asarray(q_start, dtype=np.float64).reshape(dof))
    q1 = kin.clamp(np.asarray(q_goal, dtype=np.float64).reshape(dof))
    col_fn = check_collision_fn or (
        lambda q: bool(kin.is_state_colliding(q, include_obstacles=True, include_table=True))
    )

    if col_fn(q0):
        raise PlanningError("避障规划失败：起始关节姿态已处于碰撞状态", code="collision_detected",
                            detail={"where": "start"})
    if col_fn(q1):
        raise PlanningError("避障规划失败：目标关节姿态已处于碰撞状态", code="collision_detected",
                            detail={"where": "goal"})

    # 快速路径：关节直线已无碰撞
    if _edge_free(q0, q1, col_fn, resolution=edge_resolution):
        return _time_parameterize_path(
            [q0, q1],
            kin=kin,
            label=label,
            speed_scale=speed_scale,
            meta={"planner": "direct_free", "rrt_iters": 0},
        )

    rng = np.random.default_rng(int(seed))
    lower = np.asarray(kin.lower, dtype=np.float64)
    upper = np.asarray(kin.upper, dtype=np.float64)

    # 双树：nodes 存储关节角，parents 存储父下标
    tree_a_nodes: list[np.ndarray] = [q0]
    tree_a_parents: list[int] = [-1]
    tree_b_nodes: list[np.ndarray] = [q1]
    tree_b_parents: list[int] = [-1]

    def nearest_idx(nodes: list[np.ndarray], q: np.ndarray) -> int:
        arr = np.asarray(nodes, dtype=np.float64)
        dists = np.linalg.norm(arr - q[None, :], axis=1)
        return int(np.argmin(dists))

    def step_toward(q_from: np.ndarray, q_to: np.ndarray, step: float) -> np.ndarray:
        diff = q_to - q_from
        d = float(np.linalg.norm(diff))
        if d <= step:
            return q_to.copy()
        return q_from + diff * (step / d)

    def extend(nodes: list[np.ndarray], parents: list[int], q_target: np.ndarray) -> tuple[str, int]:
        idx = nearest_idx(nodes, q_target)
        q_near = nodes[idx]
        q_new = step_toward(q_near, q_target, step_rad)
        if _edge_free(q_near, q_new, col_fn, resolution=edge_resolution):
            nodes.append(q_new)
            parents.append(idx)
            new_idx = len(nodes) - 1
            if float(np.linalg.norm(q_new - q_target)) < 1e-6:
                return "reached", new_idx
            return "advanced", new_idx
        return "trapped", idx

    def connect(nodes: list[np.ndarray], parents: list[int], q_target: np.ndarray) -> tuple[str, int]:
        status = "advanced"
        last_idx = -1
        while status == "advanced":
            status, last_idx = extend(nodes, parents, q_target)
        return status, last_idx

    def extract(nodes: list[np.ndarray], parents: list[int], idx: int) -> list[np.ndarray]:
        seq: list[np.ndarray] = []
        cur = idx
        while cur >= 0:
            seq.append(nodes[cur])
            cur = parents[cur]
        seq.reverse()
        return seq

    # 启发式高抬避障点（肩肘略回收，便于跨越桌面隔板）
    mid_q = 0.5 * (q0 + q1)
    high_bias = mid_q.copy()
    if dof >= 3:
        high_bias[1] = float(np.clip(min(q0[1], q1[1]) - 0.35, lower[1], upper[1]))
        high_bias[2] = float(np.clip(min(q0[2], q1[2]) - 0.35, lower[2], upper[2]))

    connected_path: list[np.ndarray] | None = None
    swapped = False
    used_iters = 0
    for it in range(1, max(10, int(max_iters)) + 1):
        used_iters = it
        p = float(rng.random())
        if p < 0.12:
            q_rand = tree_b_nodes[0].copy()
        elif p < 0.25:
            q_rand = np.clip(high_bias + rng.normal(0.0, 0.25, size=dof), lower, upper)
        else:
            q_rand = rng.uniform(lower, upper)

        st_a, idx_a = extend(tree_a_nodes, tree_a_parents, q_rand)
        if st_a != "trapped":
            q_new = tree_a_nodes[idx_a]
            st_b, idx_b = connect(tree_b_nodes, tree_b_parents, q_new)
            if st_b == "reached":
                path_a = extract(tree_a_nodes, tree_a_parents, idx_a)
                path_b = extract(tree_b_nodes, tree_b_parents, idx_b)
                path_b.reverse()
                raw = path_a + path_b[1:]
                if swapped:
                    raw.reverse()
                connected_path = raw
                break

        # 交替扩展两棵树
        tree_a_nodes, tree_b_nodes = tree_b_nodes, tree_a_nodes
        tree_a_parents, tree_b_parents = tree_b_parents, tree_a_parents
        swapped = not swapped

    if connected_path is None:
        raise PlanningError(
            f"Bi-RRT-Connect 在 {max_iters} 次迭代内未找到无碰撞路径",
            code="no_collision_free_path",
            detail={"max_iters": max_iters, "tree_sizes": [len(tree_a_nodes), len(tree_b_nodes)]},
        )

    # 随机路径剪枝（Random Shortcutting）
    path = list(connected_path)
    for _ in range(max(0, int(shortcut_rounds))):
        if len(path) <= 2:
            break
        i = int(rng.integers(0, len(path) - 2))
        j = int(rng.integers(i + 2, len(path)))
        if _edge_free(path[i], path[j], col_fn, resolution=edge_resolution):
            path = path[:i + 1] + path[j:]

    return _time_parameterize_path(
        path,
        kin=kin,
        label=label,
        speed_scale=speed_scale,
        meta={
            "planner": "bi_rrt_connect",
            "rrt_iters": used_iters,
            "raw_nodes": len(connected_path),
            "shortcut_nodes": len(path),
        },
    )


def _segment_hits_box_2d(
    p0: np.ndarray,
    p1: np.ndarray,
    box_min_xy: np.ndarray,
    box_max_xy: np.ndarray,
) -> bool:
    """精确二维线段与轴对齐矩形相交判定（Liang-Barsky Slab 算法）。"""
    tmin, tmax = 0.0, 1.0
    d = p1 - p0
    for i in (0, 1):
        di = float(d[i])
        p0i = float(p0[i])
        bmin = float(box_min_xy[i])
        bmax = float(box_max_xy[i])
        if abs(di) < 1e-12:
            if p0i < bmin or p0i > bmax:
                return False
        else:
            t1 = (bmin - p0i) / di
            t2 = (bmax - p0i) / di
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return False
    return True


def plan_clearance_transport(
    kin,
    q_start: Sequence[float] | np.ndarray,
    target_pos: Sequence[float] | np.ndarray,
    target_quat: Sequence[float] | np.ndarray,
    fixtures: Sequence[Any],
    *,
    held_height_m: float = 0.04,
    clearance_margin_m: float = 0.055,
    max_safe_z: float = 0.34,
    speed_scale: float = 0.85,
    seed: int = 0,
    label: str = "越障搬运规划",
) -> Trajectory:
    """面向手持物体的越障搬运规划：检测路径上的障碍高度并自动生成安全越障通道。"""
    dof = int(getattr(kin, "dof", 6))
    q0 = kin.clamp(np.asarray(q_start, dtype=np.float64).reshape(dof))
    p0, _ = kin.fk(q0)
    p1 = np.asarray(target_pos, dtype=np.float64).reshape(3)
    tquat = np.asarray(target_quat, dtype=np.float64).reshape(4)
    tquat = tquat / max(float(np.linalg.norm(tquat)), 1e-12)

    col_fn = lambda q: bool(kin.is_state_colliding(q, include_obstacles=True, include_table=True))

    # 计算横跨起点到目标线段上所有可能干涉的障碍物最大顶面高度（含旋转后的三维世界包围盒）
    max_obs_top = 0.0
    pad_xy = 0.055
    for fix in fixtures:
        lo, hi = fixture_world_aabb(fix)
        bot_z = float(lo[2])
        top_z = float(hi[2])
        # 仅考虑位于桌面下方空间、且可能挡住搬运高度的障碍物（忽略高空遮挡棚）
        if bot_z > 0.20:
            continue
        bmin = np.array([float(lo[0]) - pad_xy, float(lo[1]) - pad_xy], dtype=np.float64)
        bmax = np.array([float(hi[0]) + pad_xy, float(hi[1]) + pad_xy], dtype=np.float64)
        if _segment_hits_box_2d(p0[:2], p1[:2], bmin, bmax):
            max_obs_top = max(max_obs_top, top_z)

    # EAI-A6 夹爪指尖位于 TCP 下方 37 mm；安全高度需覆盖障碍顶面 + 物体高度 + 37 mm 指尖余量 + 安全边距
    safe_z = max(float(p0[2]), float(p1[2]))
    if max_obs_top > 0.0:
        obs_required_z = max_obs_top + float(held_height_m) + float(clearance_margin_m) + 0.037
        if obs_required_z > float(max_safe_z):
            raise PlanningError(
                f"越障搬运所需安全高度 {obs_required_z:.3f} m 超出安全工作空间上限 {float(max_safe_z):.3f} m"
                f"（障碍顶面 {max_obs_top:.3f} m），已拒绝不安全轨迹",
                code="clearance_exceeded",
                detail={
                    "required_safe_z_m": round(obs_required_z, 4),
                    "max_safe_z_m": round(float(max_safe_z), 4),
                    "max_obs_top_m": round(max_obs_top, 4),
                    "held_height_m": float(held_height_m),
                    "clearance_margin_m": float(clearance_margin_m),
                },
            )
        safe_z = max(safe_z, obs_required_z)

    via_positions: list[np.ndarray] = []
    if max_obs_top > 0.0:
        if float(p0[2]) < safe_z - 1e-3:
            via_positions.append(np.array([float(p0[0]), float(p0[1]), safe_z], dtype=np.float64))
        via_positions.append(
            np.array([float(0.5 * (p0[0] + p1[0])), float(0.5 * (p0[1] + p1[1])), safe_z], dtype=np.float64)
        )
        if float(p1[2]) < safe_z - 1e-3:
            via_positions.append(np.array([float(p1[0]), float(p1[1]), safe_z], dtype=np.float64))
        via_positions.append(p1)
    else:
        via_positions = [p1]

    # 逐点求解无碰撞 IK，并用碰撞安全校验串联
    q_chain: list[np.ndarray] = [q0]
    q_prev = q0
    for idx, vp in enumerate(via_positions):
        ik = kin.ik_closest(vp, target_quat=tquat, q_prev=q_prev, pos_tol=3e-3, rot_tol=0.06)
        if not ik.ok:
            ik = kin.ik(vp, target_quat=tquat, q_seed=q_prev, pos_tol=4e-3, rot_tol=0.08)
        if not ik.ok:
            raise PlanningError(
                f"越障搬运第 {idx + 1} 个途径点 IK 失败：{ik.message}",
                code="cartesian_ik_failed",
                detail={"via_index": idx, "pos": vp.tolist()},
            )
        q_next = ik.q
        if not _edge_free(q_prev, q_next, col_fn, resolution=0.05):
            # 若相邻途径点直连碰障碍，自动退回 Bi-RRT-Connect 拼接
            sub = plan_collision_free(
                kin, q_prev, q_next, seed=seed + idx, speed_scale=speed_scale, check_collision_fn=col_fn
            )
            step_stride = max(1, len(sub.waypoints) // 16)
            q_chain.extend(list(sub.waypoints[step_stride::step_stride]))
            if not np.allclose(q_chain[-1], q_next):
                q_chain.append(q_next)
        else:
            q_chain.append(q_next)
        q_prev = q_next

    return _time_parameterize_path(
        q_chain,
        kin=kin,
        label=label,
        speed_scale=speed_scale,
        meta={"planner": "clearance_transport", "safe_z_m": round(safe_z, 4), "max_obs_top_m": round(max_obs_top, 4)},
    )


# ---------------------------------------------------------------- 速度模式
@dataclass
class VelocityCommand:
    """关节速度控制指令（rad/s），由控制器每个控制周期积分成位置目标。"""

    velocities: np.ndarray
    label: str = "关节速度控制"
