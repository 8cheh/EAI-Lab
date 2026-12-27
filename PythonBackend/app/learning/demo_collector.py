"""批量专家示教采集器（用于行为克隆多回合随机初始条件数据集构建）。

核心特性：
- 全程在真实 MuJoCo 物理上步进（无假动画、无插值作弊），仅关闭墙钟等待以高吞吐运行；
- 专家轨迹采用一致的竖直朝下末端姿态与平滑连续 IK 分支，保证状态到动作映射呈单峰
  马尔可夫结构，利于行为克隆策略稳定泛化；
- 每回合结束后严格经 ``TaskEvaluator`` 校验，仅保存真实完成任务的示教并入库。
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np

from ..planning.planning import PlanningError, plan_clearance_transport, plan_joint
from ..robot.controller import GRIPPER_OPEN_M
from ..simulation.math3d import euler_xyz_to_quat
from ..tasks.task_spec import EpisodeTracker, TaskEvaluator

SUPPORTED_COLLECT_TASKS: dict[str, dict[str, Any]] = {
    "pick_place": {
        "preset": "pick_place",
        "title": "抓取并放置",
        "default_jitter_xy": 0.045,
    },
    "push_goal": {
        "preset": "push_goal",
        "title": "接触推动到位",
        "default_jitter_xy": 0.03,
    },
    "obstacle_pick_place": {
        "preset": "obstacle_transport",
        "title": "避障搬运",
        "default_jitter_xy": 0.03,
    },
}

_DOWN_QUAT = euler_xyz_to_quat(math.pi, 0.0, math.pi)


def _step_and_record(
    lab,
    tracker: EpisodeTracker,
    q_target: np.ndarray,
    grip_opening: float,
) -> dict[str, Any]:
    """下发真实 MuJoCo 执行器指令 -> 推进一个 100 Hz 控制周期 -> 录帧并更新任务追踪器。"""
    sim = lab.engine.sim
    sim.set_joint_targets(q_target)
    sim.set_gripper_opening(grip_opening)
    # 先录当前状态与本周期即将执行的动作，再步进物理，形成标准 (s_t, a_t) 对
    snap_before = sim.snapshot()
    lab.recorder.record_frame(
        snap_before,
        action_q=[float(v) for v in q_target],
        action_gripper=float(grip_opening),
        include_bodies=False,
    )
    sim.step_once(force=True)
    snap_after = sim.snapshot()
    tracker.update(snap_after, extra_obstacle_pairs=sim.last_step_obstacle_pairs())
    return snap_after


def _follow_joint_segment(
    lab,
    tracker: EpisodeTracker,
    q_goal: np.ndarray,
    grip_opening: float,
    *,
    speed_scale: float = 1.6,
    min_steps: int = 22,
    max_steps: int = 75,
) -> None:
    sim = lab.engine.sim
    kin = lab.engine.kin
    q0 = sim.joint_positions()
    q1 = kin.clamp(np.asarray(q_goal, dtype=np.float64))
    traj = plan_joint(q0, q1, speed_scale=speed_scale, kin=kin)
    n_steps = int(np.clip(round(traj.duration * lab.engine.control_hz), min_steps, max_steps))
    for i in range(1, n_steps + 1):
        t = traj.duration * (i / float(n_steps))
        qt, _ = traj.sample(t)
        _step_and_record(lab, tracker, qt, grip_opening)


def _follow_cartesian_segment(
    lab,
    tracker: EpisodeTracker,
    target_pos: np.ndarray,
    grip_opening: float,
    *,
    speed_mps: float = 0.22,
    min_steps: int = 20,
    max_steps: int = 55,
) -> bool:
    sim = lab.engine.sim
    kin = lab.engine.kin
    p0, _ = sim.tcp_pose()
    p1 = np.asarray(target_pos, dtype=np.float64).reshape(3)
    dist = float(np.linalg.norm(p1 - p0))
    n_steps = int(np.clip(
        math.ceil(dist / max(speed_mps / lab.engine.control_hz, 1e-4)),
        min_steps,
        max_steps,
    ))
    q_prev = sim.joint_positions()
    # 沿笛卡尔路径取稀疏关键点做热启动 IK（速度快 ~6x 且保持唯一平滑分支），再线性细插
    n_knots = max(3, min(10, n_steps // 4 + 1))
    knot_qs: list[np.ndarray] = [q_prev.copy()]
    ok = True
    for k in range(1, n_knots + 1):
        a = k / float(n_knots)
        pi = p0 * (1.0 - a) + p1 * a
        res = kin.ik(pi, target_quat=_DOWN_QUAT, q_seed=q_prev, max_iters=50,
                     pos_tol=2e-3, rot_tol=0.04, use_seeds=False)
        if not res.ok:
            res = kin.ik_closest(pi, target_quat=_DOWN_QUAT, q_prev=q_prev, pos_tol=3e-3, rot_tol=0.06)
        if not res.ok:
            ok = False
            break
        knot_qs.append(res.q)
        q_prev = res.q
    if not ok:
        ik_end = kin.ik_closest(p1, target_quat=_DOWN_QUAT, q_prev=sim.joint_positions(), pos_tol=3e-3, rot_tol=0.06)
        if not ik_end.ok:
            return False
        _follow_joint_segment(lab, tracker, ik_end.q, grip_opening, speed_scale=1.4, min_steps=min_steps)
        return True
    for i in range(1, n_steps + 1):
        a = i / float(n_steps)
        s = 10 * a ** 3 - 15 * a ** 4 + 6 * a ** 5
        pos_f = s * n_knots
        idx = min(n_knots - 1, int(math.floor(pos_f)))
        frac = pos_f - idx
        qt = knot_qs[idx] * (1.0 - frac) + knot_qs[idx + 1] * frac
        _step_and_record(lab, tracker, qt, grip_opening)
    return True


def _hold(lab, tracker: EpisodeTracker, n_steps: int, grip_opening: float) -> None:
    q_hold = lab.engine.sim.current_targets()
    for _ in range(int(n_steps)):
        _step_and_record(lab, tracker, q_hold, grip_opening)


def _target_object_and_zone(lab) -> tuple[dict[str, Any], np.ndarray]:
    snap = lab.engine.sim.snapshot()
    objs = snap["objects"]
    task = lab.scene.task or {}
    t_obj_name = task.get("target_object")
    obj = next((o for o in objs if o["name"] == t_obj_name), objs[0])
    t_zone_name = task.get("target_zone")
    zones = lab.scene.zones
    zone = next((z for z in zones if z.name == t_zone_name), zones[0])
    return obj, np.asarray(zone.pos, dtype=np.float64)


def _expert_pick_place(lab, tracker: EpisodeTracker) -> bool:
    sim = lab.engine.sim
    kin = lab.engine.kin
    obj, goal = _target_object_and_zone(lab)
    ox, oy, _ = [float(v) for v in obj["pos"]]
    gx, gy = float(goal[0]), float(goal[1])
    open_m = float(sim.profile.gripper.max_width_m or GRIPPER_OPEN_M)

    # 0) 先竖直抬离初始低位（HOME 末端仅 ~5.7 cm，直接斜移会扫倒 x<0.45 的物体）
    p0, _ = sim.tcp_pose()
    if float(p0[2]) < 0.125:
        if not _follow_cartesian_segment(
            lab, tracker, np.array([float(p0[0]), float(p0[1]), 0.14], dtype=np.float64), open_m,
            speed_mps=0.26, min_steps=16, max_steps=28,
        ):
            return False

    # 1) 移动到物体正上方 (z=0.135)
    ik_above = kin.ik(
        np.array([ox, oy, 0.135], dtype=np.float64),
        target_quat=_DOWN_QUAT,
        q_seed=sim.joint_positions(),
        max_iters=160,
        pos_tol=2e-3,
        rot_tol=0.04,
        use_seeds=False,
    )
    if not ik_above.ok:
        ik_above = kin.ik_closest(np.array([ox, oy, 0.135]), target_quat=_DOWN_QUAT, q_prev=sim.joint_positions())
    if not ik_above.ok:
        return False
    _follow_joint_segment(lab, tracker, ik_above.q, open_m, speed_scale=1.5, min_steps=24, max_steps=46)

    # 2) 垂直下降至抓取高度 (TCP z=0.042 -> 指尖距桌面 5 mm，稳定包夹 40 mm 立方体不碰桌)
    if not _follow_cartesian_segment(lab, tracker, np.array([ox, oy, 0.042]), open_m,
                                     speed_mps=0.22, min_steps=22, max_steps=38):
        return False

    # 3) 闭合夹爪并持稳确认触觉接触
    _hold(lab, tracker, 24, 0.0)
    if not sim.grasp_state().get("contact"):
        return False

    # 4) 垂直抬升至安全搬运高度 (z=0.135)
    if not _follow_cartesian_segment(lab, tracker, np.array([ox, oy, 0.135]), 0.0,
                                     speed_mps=0.22, min_steps=22, max_steps=38):
        return False

    # 5) 平滑搬运至目标区上方 (z=0.135)
    ik_goal_above = kin.ik(
        np.array([gx, gy, 0.135], dtype=np.float64),
        target_quat=_DOWN_QUAT,
        q_seed=sim.joint_positions(),
        max_iters=160,
        pos_tol=2e-3,
        rot_tol=0.04,
        use_seeds=False,
    )
    if not ik_goal_above.ok:
        ik_goal_above = kin.ik_closest(np.array([gx, gy, 0.135]), target_quat=_DOWN_QUAT, q_prev=sim.joint_positions())
    if not ik_goal_above.ok:
        return False
    _follow_joint_segment(lab, tracker, ik_goal_above.q, 0.0, speed_scale=1.4, min_steps=32, max_steps=56)

    # 6) 下降至释放高度 (z=0.044)
    if not _follow_cartesian_segment(lab, tracker, np.array([gx, gy, 0.044]), 0.0,
                                     speed_mps=0.18, min_steps=24, max_steps=40):
        return False

    # 7) 明确松开夹爪并垂直撤离
    _hold(lab, tracker, 22, open_m)
    if not _follow_cartesian_segment(lab, tracker, np.array([gx, gy, 0.13]), open_m,
                                     speed_mps=0.24, min_steps=20, max_steps=34):
        return False
    _hold(lab, tracker, 16, open_m)
    return True


def _expert_obstacle_pick_place(lab, tracker: EpisodeTracker) -> bool:
    sim = lab.engine.sim
    kin = lab.engine.kin
    obj, goal = _target_object_and_zone(lab)
    ox, oy, _ = [float(v) for v in obj["pos"]]
    gx, gy = float(goal[0]), float(goal[1])
    open_m = float(sim.profile.gripper.max_width_m or GRIPPER_OPEN_M)

    ik_above = kin.ik_closest(
        np.array([ox, oy, 0.13], dtype=np.float64),
        target_quat=_DOWN_QUAT,
        q_prev=sim.joint_positions(),
    )
    if not ik_above.ok:
        return False
    _follow_joint_segment(lab, tracker, ik_above.q, open_m, speed_scale=1.2, min_steps=45)
    if not _follow_cartesian_segment(lab, tracker, np.array([ox, oy, 0.040]), open_m, speed_mps=0.12, min_steps=35):
        return False
    _hold(lab, tracker, 28, 0.0)
    if not sim.grasp_state().get("contact"):
        return False
    if not _follow_cartesian_segment(lab, tracker, np.array([ox, oy, 0.14]), 0.0, speed_mps=0.14, min_steps=30):
        return False

    try:
        traj = plan_clearance_transport(
            kin,
            sim.joint_positions(),
            np.array([gx, gy, 0.16], dtype=np.float64),
            _DOWN_QUAT,
            lab.scene.fixtures,
            held_height_m=0.04,
            clearance_margin_m=0.055,
            speed_scale=1.0,
        )
    except PlanningError:
        return False
    n_steps = max(60, int(round(traj.duration * lab.engine.control_hz)))
    for i in range(1, n_steps + 1):
        qt, _ = traj.sample(traj.duration * (i / float(n_steps)))
        _step_and_record(lab, tracker, qt, 0.0)

    if not _follow_cartesian_segment(lab, tracker, np.array([gx, gy, 0.044]), 0.0, speed_mps=0.10, min_steps=38):
        return False
    _hold(lab, tracker, 22, open_m)
    if not _follow_cartesian_segment(lab, tracker, np.array([gx, gy, 0.14]), open_m, speed_mps=0.14, min_steps=30):
        return False
    _hold(lab, tracker, 18, open_m)
    return True


def _expert_push_goal(lab, tracker: EpisodeTracker) -> bool:
    sim = lab.engine.sim
    kin = lab.engine.kin
    push_z = 0.052

    for _stroke in range(2):
        obj, goal = _target_object_and_zone(lab)
        oxy = np.asarray(obj["pos"][:2], dtype=np.float64)
        gxy = np.asarray(goal[:2], dtype=np.float64)
        vec = gxy - oxy
        dist = float(np.linalg.norm(vec))
        if dist <= 0.020:
            break
        u = vec / max(dist, 1e-6)
        behind = oxy - u * 0.058
        end_xy = gxy - u * 0.022

        ik_above = kin.ik_closest(
            np.array([behind[0], behind[1], 0.13], dtype=np.float64),
            target_quat=_DOWN_QUAT,
            q_prev=sim.joint_positions(),
        )
        if not ik_above.ok:
            return False
        _follow_joint_segment(lab, tracker, ik_above.q, 0.0, speed_scale=1.2, min_steps=40)
        if not _follow_cartesian_segment(
            lab, tracker, np.array([behind[0], behind[1], push_z]), 0.0, speed_mps=0.10, min_steps=30
        ):
            return False
        if not _follow_cartesian_segment(
            lab, tracker, np.array([end_xy[0], end_xy[1], push_z]), 0.0, speed_mps=0.08, min_steps=55
        ):
            return False
        _hold(lab, tracker, 12, 0.0)
        if not _follow_cartesian_segment(
            lab, tracker, np.array([end_xy[0], end_xy[1], 0.13]), 0.0, speed_mps=0.12, min_steps=28
        ):
            return False

    _hold(lab, tracker, 20, 0.0)
    return True


_EXPERTS: dict[str, Callable[[Any, EpisodeTracker], bool]] = {
    "pick_place": _expert_pick_place,
    "push_goal": _expert_push_goal,
    "obstacle_pick_place": _expert_obstacle_pick_place,
}


def collect_demonstrations(
    lab,
    task: str = "pick_place",
    *,
    n_episodes: int = 20,
    base_seed: int = 0,
    randomize: bool = True,
    object_jitter_xy: float | None = None,
    zone_jitter_xy: float | None = None,
) -> dict[str, Any]:
    """在真实 MuJoCo 中批量采集多条带独立初始种子的专家示教并入库。

    仅保存通过 ``TaskEvaluator.evaluate()`` 严格判定的成功回合；失败回合自动取消不污染数据集。
    """
    if task not in SUPPORTED_COLLECT_TASKS:
        raise ValueError(f"不支持批量采集的任务：{task}（可选 {sorted(SUPPORTED_COLLECT_TASKS)}）")
    spec = SUPPORTED_COLLECT_TASKS[task]
    expert_fn = _EXPERTS[task]
    n_ep = max(1, min(int(n_episodes), 100))
    jitter = float(object_jitter_xy) if object_jitter_xy is not None else float(spec["default_jitter_xy"])

    if lab.engine.controller.is_moving():
        lab.engine.controller.stop()
    was_paused = bool(lab.engine.sim.paused)
    lab.engine.sim.set_paused(True)

    t0 = time.monotonic()
    demo_ids: list[int] = []
    demo_paths: list[str] = []
    per_episode: list[dict[str, Any]] = []
    total_frames = 0

    try:
        if hasattr(lab, "_load_preset_locked"):
            with lab.lock:
                lab._load_preset_locked(spec["preset"])
        else:
            lab.load_preset(spec["preset"])
        lab.engine.sim.set_paused(True)

        for i in range(n_ep):
            seed = int(base_seed) + i
            if hasattr(lab, "_reset_task_locked"):
                with lab.lock:
                    lab._reset_task_locked(
                        seed=seed,
                        randomize=bool(randomize),
                        object_jitter_xy=jitter if randomize else 0.0,
                        zone_jitter_xy=zone_jitter_xy,
                    )
            else:
                lab.reset_task(
                    seed=seed,
                    randomize=bool(randomize),
                    object_jitter_xy=jitter if randomize else 0.0,
                    zone_jitter_xy=zone_jitter_xy,
                )
            # 先静置 15 步让物体稳定落桌
            for _ in range(15):
                lab.engine.sim.step_once(force=True)
            tracker = EpisodeTracker()
            tracker.reset(lab.engine.sim.snapshot())

            lab.recorder.start(
                task=task,
                meta={"collector": "expert_batch", "seed": seed, "randomize": bool(randomize)},
                attach_tick_listener=False,
            )
            try:
                ran_ok = bool(expert_fn(lab, tracker))
                ev = TaskEvaluator.evaluate(lab.engine.sim.snapshot(), lab.scene, tracker)
                ok = bool(ran_ok and ev["satisfied"])
            except Exception as exc:
                lab.recorder.cancel()
                per_episode.append({"seed": seed, "success": False, "error": str(exc)})
                continue

            if ok:
                info = lab.demo_stop(success=True)
                demo_ids.append(int(info["id"]))
                demo_paths.append(str(info["path"]))
                total_frames += int(info["n_frames"])
                per_episode.append({
                    "seed": seed,
                    "success": True,
                    "demo_id": int(info["id"]),
                    "n_frames": int(info["n_frames"]),
                    "metrics": ev.get("metrics", {}),
                })
            else:
                lab.recorder.cancel()
                per_episode.append({
                    "seed": seed,
                    "success": False,
                    "eval": ev,
                })
    finally:
        lab.engine.sim.set_paused(was_paused)

    elapsed = time.monotonic() - t0
    return {
        "task": task,
        "preset": spec["preset"],
        "requested": n_ep,
        "collected": len(demo_ids),
        "failed": n_ep - len(demo_ids),
        "base_seed": int(base_seed),
        "randomize": bool(randomize),
        "total_frames": total_frames,
        "elapsed_s": round(elapsed, 3),
        "demo_ids": demo_ids,
        "demo_paths": demo_paths,
        "episodes": per_episode,
    }
