"""轨迹规划与运动学测试：五次多项式关节轨迹、DLS IK、笛卡尔直线规划。

使用真实 MuJoCo 模型与真实 IK 求解器（无 mock）。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.kinematics.kinematics import Kinematics  # noqa: E402
from app.planning.planning import PlanningError, plan_cartesian, plan_joint  # noqa: E402
from app.simulation.model_builder import JOINT_NAMES, JOINT_VEL_LIMIT  # noqa: E402
from app.simulation.scene import build_preset  # noqa: E402
from app.simulation.simulator import HOME_QPOS, Simulator  # noqa: E402

JOINT_TARGET = np.array([0.30, 0.75, 1.85, 0.10, 0.35, 0.15], dtype=np.float64)


@pytest.fixture()
def kin() -> Kinematics:
    sim = Simulator(build_preset("basic"), realtime=False)
    return Kinematics(sim.model)


def _peak_joint_speeds(traj) -> np.ndarray:
    dt = float(traj.times[1] - traj.times[0])
    assert dt > 0.0
    return np.max(np.abs(np.diff(traj.waypoints, axis=0)), axis=0) / dt


# ------------------------------------------------------------ 关节空间规划
def test_plan_joint_endpoints_duration_and_speed_limits() -> None:
    q0 = HOME_QPOS.copy()
    q1 = JOINT_TARGET
    traj = plan_joint(q0, q1)

    assert traj.kind == "joint"
    assert traj.duration > 0.3
    assert len(traj.waypoints) == 160
    assert len(traj.times) == 160
    assert len(traj.times) == len(traj.waypoints)

    # 端点必须精确等于起点/终点
    assert np.allclose(traj.waypoints[0], q0, atol=1e-12)
    assert np.allclose(traj.waypoints[-1], q1, atol=1e-12)
    assert traj.times[0] == pytest.approx(0.0)
    assert traj.times[-1] == pytest.approx(traj.duration)
    q_start, _ = traj.sample(0.0)
    q_end, _ = traj.sample(traj.duration)
    assert np.allclose(q_start, q0, atol=1e-12)
    assert np.allclose(q_end, q1, atol=1e-12)

    # 每个关节的峰值速度都不超过 1.6 倍速度上限（与实现中的告警阈值一致）
    peaks = _peak_joint_speeds(traj)
    for i, name in enumerate(JOINT_NAMES):
        assert peaks[i] <= JOINT_VEL_LIMIT[name] * 1.6, (
            f"{name} 峰值速度 {peaks[i]:.3f} rad/s 超过上限的 1.6 倍"
        )
    assert traj.warnings == []


def test_plan_joint_speed_scale_affects_duration() -> None:
    q0 = HOME_QPOS.copy()
    q1 = JOINT_TARGET
    fast = plan_joint(q0, q1, speed_scale=1.5)
    slow = plan_joint(q0, q1, speed_scale=0.3)

    assert slow.duration > fast.duration
    assert slow.duration > fast.duration * 1.5
    assert float(np.max(_peak_joint_speeds(slow))) < float(np.max(_peak_joint_speeds(fast)))


# --------------------------------------------------------------------- IK
def test_ik_reachable_target_and_fk_check(kin: Kinematics) -> None:
    target = np.array([0.34, -0.08, 0.18], dtype=np.float64)
    result = kin.ik(target, target_euler=(math.pi, 0.0, 0.0), q_seed=HOME_QPOS)

    assert result.ok is True, result.message
    assert result.reachable is True
    assert result.pos_error_m < 3e-3
    assert result.rot_error_rad < 0.05

    pos, _mat = kin.fk(result.q)
    fk_error = float(np.linalg.norm(pos - target))
    assert fk_error < 0.003, f"FK 复核误差 {fk_error * 1000:.2f} mm"
    assert kin.joint_limits_ok(result.q)


def test_ik_unreachable_target_reports_error(kin: Kinematics) -> None:
    target = np.array([2.0, 0.0, 0.5], dtype=np.float64)
    result = kin.ik(target, q_seed=HOME_QPOS)

    assert result.ok is False
    assert result.reachable is False
    assert "工作空间" in result.message, result.message
    assert result.pos_error_m > 0.1


def test_ik_closest_continuity_along_short_path(kin: Kinematics) -> None:
    path = [
        (0.360, -0.01, 0.12),
        (0.365, -0.02, 0.14),
        (0.370, -0.03, 0.16),
        (0.375, -0.04, 0.18),
        (0.380, -0.05, 0.20),
    ]
    q_prev = HOME_QPOS.copy()
    solutions: list[np.ndarray] = []
    for point in path:
        result = kin.ik_closest(np.asarray(point, dtype=np.float64), q_prev=q_prev)
        assert result.ok is True, f"{point} IK 失败：{result.message}"
        assert result.pos_error_m < 3e-3
        assert kin.joint_limits_ok(result.q)
        solutions.append(np.asarray(result.q, dtype=np.float64))
        q_prev = result.q

    for prev, nxt in zip(solutions, solutions[1:]):
        jump = float(np.max(np.abs(nxt - prev)))
        assert jump < 0.35, f"相邻 IK 解关节跳变 {jump:.3f} rad"


# ------------------------------------------------------------ 笛卡尔空间规划
def test_plan_cartesian_reaches_target(kin: Kinematics) -> None:
    q0 = HOME_QPOS.copy()
    target = np.array([0.32, 0.05, 0.22], dtype=np.float64)
    traj = plan_cartesian(kin, q0, target)

    assert traj.kind == "cartesian"
    assert traj.duration > 0.5
    assert np.allclose(traj.waypoints[0], q0, atol=1e-9)

    pos, _mat = kin.fk(traj.waypoints[-1])
    error = float(np.linalg.norm(pos - target))
    assert error < 0.008, f"笛卡尔轨迹末端误差 {error * 1000:.2f} mm"


def test_plan_cartesian_unreachable_raises(kin: Kinematics) -> None:
    target = np.array([2.0, 0.0, 0.5], dtype=np.float64)
    with pytest.raises(PlanningError) as excinfo:
        plan_cartesian(kin, HOME_QPOS.copy(), target)
    assert excinfo.value.code in ("cartesian_ik_failed", "planning_failed")
    assert excinfo.value.detail
