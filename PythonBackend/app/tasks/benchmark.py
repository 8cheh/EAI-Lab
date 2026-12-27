"""标准 Benchmark 任务：全部使用真实仿真与真实视觉，成功率/耗时/误差都来自实测。"""
from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np

from ..lab import LabError, Laboratory
from ..planning.planning import PlanningError, plan_clearance_transport
from .multi_place import choose_slot, clear_column

TASKS: dict[str, dict[str, Any]] = {
    "single_grasp": {
        "name": "单物体抓取",
        "description": "视觉识别并抓取一个红色立方体，抬升 10 cm 后判定是否抓起。",
        "preset": "pick_place",
    },
    "pick_place": {
        "name": "抓取并放置",
        "description": "抓取红色立方体放到目标区域中心，测量放置误差。",
        "preset": "pick_place",
    },
    "multi_grasp": {
        "name": "多物体抓取",
        "description": "依次抓取场景中 3 个物体并放入目标区域，统计完成数。",
        "preset": "vision",
    },
    "precision_place": {
        "name": "精确放置",
        "description": "把物体放到目标区中心，误差需 < 10 mm。",
        "preset": "pick_place",
    },
    "vision_grasp": {
        "name": "视觉引导抓取",
        "description": "仅依赖 RGB-D 识别结果完成一次抓取。",
        "preset": "vision",
    },
    "stack3": {
        "name": "连续堆叠",
        "description": "把 3 个立方体叠成稳定的一摞。",
        "preset": "stacking",
    },
    "occluded_grasp": {
        "name": "遮挡与杂乱抓取",
        "description": "目标红方块被顶棚物理遮挡，自动切多视角识别并无碰撞抓出放入目标区。",
        "preset": "clutter_occluded",
    },
    "obstacle_pick_place": {
        "name": "避障搬运",
        "description": "抓取红方块并经越障/避障轨迹跨越中间隔板放至目标区，全程零障碍碰撞。",
        "preset": "obstacle_transport",
    },
    "color_sorting": {
        "name": "多区域颜色分拣",
        "description": "视觉识别 4 个红/蓝物体并按颜色分别分拣放入红区与蓝区。",
        "preset": "sorting",
    },
    "peg_insertion": {
        "name": "接触约束插销入槽",
        "description": "抓取 34×34×60 mm 插销，高精度对位并竖直插入 ±5.5 mm 窄间隙插槽。",
        "preset": "peg_insertion",
    },
    "push_goal": {
        "name": "接触推动到位",
        "description": "保持物体贴桌不离台，用闭合夹爪将红方块推入目标区。",
        "preset": "push_goal",
    },
}


def _settle(lab: Laboratory, steps: int = 60) -> None:
    """让场景静止（真实物理步进，不是插值动画）。"""
    sim = lab.engine.sim
    for _ in range(steps):
        sim.step_once()


def _park(lab: Laboratory, *, lift_first: bool = False) -> None:
    """把机械臂移到不遮挡俯视相机的停放姿态，再重新识别目标。"""
    if lift_first:
        # vision 初始位姿贴近黄球，直接关节回零会让夹指横扫球体。
        x, y, z = lab.engine.sim.snapshot()["tcp"]["pos"]
        if z < 0.15:
            lab.move_l([x, y, 0.15], speed=0.08, label="Benchmark：垂直抬离桌面")
            if not lab.engine.controller.wait_motion(timeout=10):
                raise LabError("停放前抬升超时", code="motion_timeout")
    lab.move_j([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], speed=1.2, label="Benchmark：移到停放位姿")
    lab.engine.controller.wait_motion(timeout=20)
    time.sleep(0.2)


def _scene_objects(lab: Laboratory) -> list[dict[str, Any]]:
    return lab.engine.sim.snapshot()["objects"]


def _zone_center(lab: Laboratory) -> np.ndarray:
    zones = lab.get_scene().get("zones") or []
    if not zones:
        return np.array([0.32, -0.20, 0.0])
    return np.array(zones[0]["pos"], dtype=np.float64)


def _pick_and_lift(lab: Laboratory, color: str, shape: str, lift: float = 0.10,
                   hint_xy=None, *, multiview: bool = False, approach_h: float = 0.12,
                   grasp_z_offset: float = 0.0, avoid_obstacles: bool = False) -> dict[str, Any]:
    before = {o["id"]: np.array(o["pos"]) for o in _scene_objects(lab)}
    picked = lab.vision_pick(
        color=color,
        shape=shape,
        approach_h=approach_h,
        hint_xy=hint_xy,
        multiview=multiview,
        lift_h=lift,
        grasp_z_offset=grasp_z_offset,
        avoid_obstacles=avoid_obstacles,
    )
    time.sleep(0.2)
    after = {o["id"]: np.array(o["pos"]) for o in _scene_objects(lab)}
    lifted_ids = [oid for oid in before if oid in after and after[oid][2] - before[oid][2] > lift * 0.45]
    tcp = np.array(lab.engine.sim.snapshot()["tcp"]["pos"])
    hold_offset_z = 0.018
    half_h = 0.02
    if lifted_ids:
        oid = lifted_ids[0]
        hold_offset_z = float(tcp[2] - after[oid][2])
        for o in lab.scene.objects:
            if o.object_id == oid:
                half_h = o.half_height()
                break
    return {"picked": picked, "lifted": lifted_ids, "target": picked.get("object"),
            "object_id": lifted_ids[0] if lifted_ids else None,
            "hold_offset_z": hold_offset_z, "half_h": half_h,
            "camera_used": picked.get("camera_used"),
            "fallback_reason": picked.get("fallback_reason")}


def _obj_pos(lab: Laboratory, object_id: str) -> np.ndarray | None:
    for o in _scene_objects(lab):
        if o["id"] == object_id:
            return np.array(o["pos"])
    return None


def _goto_above(lab: Laboratory, xy: np.ndarray, z: float, label: str) -> None:
    """先用关节空间移动到目标上方（避免长距离笛卡尔路径的 IK 分支跳变），
    之后只剩短距离下降由笛卡尔直线完成。"""
    q_now = lab.engine.sim.joint_positions()
    quat = lab._tool_down_quat()
    res = lab.engine.kin.ik(np.array([float(xy[0]), float(xy[1]), float(z)]),
                            target_quat=quat, q_seed=q_now)
    if res.ok:
        lab.move_j(res.q, speed=0.9, label=label)
        lab.engine.controller.wait_motion(timeout=25)
        time.sleep(0.1)
    else:
        lab.move_l([float(xy[0]), float(xy[1]), float(z)], speed=0.06, label=label)
        lab.engine.controller.wait_motion(timeout=30)


def _align_held_object(lab: Laboratory, target_xy: np.ndarray, object_id: str,
                       tolerance: float = 0.003, rounds: int = 4) -> None:
    """闭环对位：用真实状态把夹持中的物体中心移到目标 xy 上方。

    只修正位置，不参与物体识别（识别始终来自 RGB-D 视觉）。短距离微调用
    关节空间 IK 完成，避免小位移笛卡尔规划在奇异附近发生 IK 分支跳变。
    """
    quat = lab._tool_down_quat()
    for _ in range(rounds):
        obj = _obj_pos(lab, object_id)
        if obj is None:
            return
        delta = np.array([target_xy[0] - obj[0], target_xy[1] - obj[1]])
        if float(np.linalg.norm(delta)) < tolerance:
            return
        cur = np.array(lab.engine.sim.snapshot()["tcp"]["pos"])
        tgt = np.array([cur[0] + delta[0] * 0.8, cur[1] + delta[1] * 0.8, cur[2]])
        q_now = lab.engine.sim.joint_positions()
        res = lab.engine.kin.ik(tgt, target_quat=quat, q_seed=q_now)
        if res.ok:
            lab.move_j(res.q, speed=0.6, label="Benchmark：对位物体")
            lab.engine.controller.wait_motion(timeout=20)
        else:
            lab.move_l(tgt.tolist(), speed=0.03, label="Benchmark：对位物体（笛卡尔）")
            lab.engine.controller.wait_motion(timeout=20)
        time.sleep(0.12)


def _place_at(lab: Laboratory, target_xy: np.ndarray, *, hold_offset_z: float = 0.018,
              half_h: float = 0.02, object_id: str | None = None,
              layout: list[np.ndarray] | None = None, target: dict[str, Any] | None = None,
              radius: float | None = None) -> None:
    if layout is None:
        return _release_at(lab, target_xy, hold_offset_z=hold_offset_z,
                           half_h=half_h, object_id=object_id)

    assert target is not None and radius is not None
    sim = lab.engine.sim
    opening = sim.profile.gripper.max_width_m
    objects = _scene_objects(lab)
    held = next((o for o in objects if o["id"] == object_id), None)
    if held is None:
        raise LabError("放置物体已消失", code="missing")
    xy, points = choose_slot(target_xy, radius, held, objects, opening, layout)
    if xy is None:
        raise LabError("目标区无安全落点", code="no_clear_slot")
    layout[:] = points
    target["planned_xy"] = xy.tolist()

    def check_path():
        # 下降和撤离均沿同一竖直通道，分别在运动前复核最新占用。
        if not clear_column(xy, held, _scene_objects(lab), opening):
            raise LabError("放置通道被占用", code="blocked_column")

    # 仅记录意外接触，不把手指正常夹持和物体触桌记作碰撞。
    seen = set()

    def observe(_step):
        for c in sim.contacts():
            pair = (c["geom1"], c["geom2"])
            roles = {c["role1"], c["role2"]}
            if roles == {"object", "table"} or pair in seen:
                continue
            if "object" not in roles and "table" not in roles:
                continue
            if (object_id in {sim.binding.geom_object_id.get(c["geom1_id"]),
                               sim.binding.geom_object_id.get(c["geom2_id"])}
                    and any(gid in sim.binding.finger_geom_ids
                            for gid in (c["geom1_id"], c["geom2_id"]))):
                continue
            seen.add(pair)
            target["collisions"].append({"pair": list(pair), "force_n": c["force"]})

    lab.engine.add_tick_listener(observe)
    try:
        _release_at(lab, xy, hold_offset_z=hold_offset_z, half_h=half_h,
                    object_id=object_id, ball=held["kind"] == "sphere", check_path=check_path)
    finally:
        lab.engine.remove_tick_listener(observe)


def _release_at(lab: Laboratory, target_xy: np.ndarray, *, hold_offset_z: float = 0.018,
                half_h: float = 0.02, object_id: str | None = None,
                ball: bool = False, check_path: Callable[[], None] | None = None) -> None:
    # 依据"夹持时 TCP 与物体中心的固定偏移"计算释放高度，避免把物体压进桌面
    release_h = float(half_h + 0.004 + hold_offset_z)
    if check_path is not None:
        # A6 指尖在 TCP 下 37 mm；低位跟踪和撤离起步下沉约 4 mm。
        # 蓝球在低位实测夹持偏移约 21 mm，补偿下沉后让球刚好触桌。
        release_h = max(release_h, half_h + 0.025 if ball else 0.044)
    tcp = np.array(lab.engine.sim.snapshot()["tcp"]["pos"])
    above_z = float(max(tcp[2], release_h + 0.10))
    _goto_above(lab, target_xy, above_z, "Benchmark：移动到目标上方")
    if object_id is not None:
        _align_held_object(lab, target_xy, object_id)
    if check_path is not None:
        check_path()
    lab.move_l([float(target_xy[0]), float(target_xy[1]), float(release_h)],
               speed=0.02 if ball else 0.03, label="Benchmark：下降到释放高度")
    lab.engine.controller.wait_motion(timeout=25)
    time.sleep(0.55 if ball else 0.3)
    # 分阶段释放：先张到"物体宽度 + 8 mm"（避免反而把物体夹紧），停一下再全开
    gap = min(0.056, float(2 * half_h) + 0.008)
    if ball:
        # 指面物理间距约为指令开度 + 2 mm。在接触终点附近缓慢卸力，
        # 避免夹持弹性突然释放引入水平滚动。
        for extra in (-0.006, -0.003, -0.002, 0.002):
            lab.gripper(2 * half_h + extra)
            time.sleep(0.15)
    lab.gripper(gap)
    time.sleep(0.35)
    lab.gripper_open()
    time.sleep(0.9)
    if check_path is not None:
        check_path()
    lab.move_l([float(target_xy[0]), float(target_xy[1]), float(release_h + 0.14)],
               speed=0.08, label="Benchmark：抬升")
    lab.engine.controller.wait_motion(timeout=25)


def _place_on_stack(lab: Laboratory, target_xy: np.ndarray, res: dict[str, Any],
                    center_z: float) -> None:
    """把夹持中的物体放到指定中心高度（用于堆叠），release_z 由夹持偏移反推。"""
    release_z = float(center_z + res["hold_offset_z"])
    tcp = np.array(lab.engine.sim.snapshot()["tcp"]["pos"])
    above_z = float(max(tcp[2], release_z + 0.08))
    _goto_above(lab, target_xy, above_z, "堆叠：移动到上方")
    if res.get("object_id"):
        _align_held_object(lab, target_xy, res["object_id"], tolerance=0.004)
    lab.move_l([float(target_xy[0]), float(target_xy[1]), release_z], speed=0.02,
               label="堆叠：下降到放置高度")
    lab.engine.controller.wait_motion(timeout=30)
    time.sleep(0.3)
    # 分阶段释放：先张到比物体略宽，再全开，避免拖带或反向夹紧
    gap = min(0.056, 2.0 * float(res.get("half_h", 0.016)) + 0.008)
    lab.gripper(gap)
    time.sleep(0.35)
    lab.gripper_open()
    time.sleep(0.8)
    lab.move_l([float(target_xy[0]), float(target_xy[1]), float(release_z + 0.12)],
               speed=0.08, label="堆叠：抬升")
    lab.engine.controller.wait_motion(timeout=30)


def _settled_objects(
    lab: Laboratory, ids: set[str],
) -> tuple[dict[str, list[float]], dict[str, str]]:
    """连续 5 次采样位置变化不超过 1 mm，最多等待 200 个控制周期。"""
    history = {oid: [] for oid in ids}
    for sample in range(41):
        snap = lab.engine.sim.snapshot()
        objects = {o["id"]: o["pos"] for o in snap["objects"]}
        held = set(snap["grasp"]["object_ids"])
        failures = {}
        for oid, samples in history.items():
            if oid not in objects or oid in held:
                samples.clear()
                failures[oid] = "missing" if oid not in objects else "not_released"
                continue
            samples.append(tuple(objects[oid]))
            if len(samples) > 5:
                samples.pop(0)
            if len(samples) < 5 or any(math.dist(samples[0], p) > 0.001 for p in samples):
                failures[oid] = "unstable"
        if not failures or sample == 40:
            return objects, failures
        _settle(lab, 5)


def _multi_grasp(lab: Laboratory, metrics: dict[str, Any]) -> list[str]:
    zones = lab.get_scene().get("zones")
    if not zones:
        metrics.update(targets=[], reason="场景中没有目标区域")
        return []
    zone = zones[0]
    center = np.array(zone["pos"][:2], dtype=float)
    radius = float(zone["radius"])
    targets = []
    metrics.update(targets=targets, zone=zone["pos"], radius_m=radius)
    attempted: set[str] = set()
    heights: dict[str, float] = {}
    layout: list[np.ndarray] = []

    def evaluate() -> list[str]:
        positions, failures = _settled_objects(lab, set(heights))
        placed = []
        for target in targets:
            oid = target["id"]
            pos = positions.get(oid)
            distance = math.dist(pos[:2], center) if pos is not None else None
            target["distance_m"] = distance
            target["final_pos"] = pos
            if pos is not None and target["planned_xy"] is not None:
                target["placement_error_m"] = math.dist(pos[:2], target["planned_xy"])
            if oid not in heights:
                continue
            reason = failures.get(oid)
            if reason is None:
                # 场景桌面为 z=0，允许接触求解产生少量高度误差。
                if not math.isclose(pos[2], heights[oid], abs_tol=0.003):
                    reason = "off_table"
                elif not math.isfinite(distance) or distance > radius:
                    reason = "outside_zone"
                else:
                    placed.append(target["name"])
            target["reason"] = reason
        return placed

    for _attempt in range(6):
        obj = next((o for o in _scene_objects(lab)
                    if o["id"] not in attempted and math.dist(o["pos"][:2], center) > 0.08), None)
        if obj is None:
            break
        oid = obj["id"]
        attempted.add(oid)
        target = dict(id=oid, name=obj["name"], lifted_ids=[], reason=None,
                      planned_xy=None, placement_error_m=None, collisions=[])
        targets.append(target)
        kind = "cube" if obj["kind"] == "stack_cube" else obj["kind"]
        try:
            _park(lab, lift_first=_attempt == 0)
            res = _pick_and_lift(lab, obj["color"], kind, lift=0.06,
                                 hint_xy=(obj["pos"][0], obj["pos"][1]))
            target["lifted_ids"] = res["lifted"]
            if not res["lifted"]:
                target["reason"] = "not_lifted"
                metrics.setdefault("errors", []).append(f"{obj['name']} 未被夹起")
                continue
            _place_at(lab, center, hold_offset_z=res["hold_offset_z"],
                      half_h=res["half_h"], object_id=res["object_id"],
                      layout=layout, target=target, radius=radius)
            if res["object_id"] != oid or res["lifted"] != [oid]:
                target["reason"] = "wrong_object"
                continue
            heights[oid] = res["half_h"]
            placed = evaluate()
            if target["reason"] in ("missing", "not_released", "unstable"):
                del heights[oid]
            if len(placed) >= 3:
                break
        except LabError as exc:
            heights.pop(oid, None)
            target["reason"] = exc.code
            metrics.setdefault("errors", []).append(f"{obj['name']}: {exc}")
            if exc.code in ("no_clear_slot", "blocked_column"):
                break
    return evaluate()


def _run_occluded_grasp(lab: Laboratory, metrics: dict[str, Any]) -> tuple[bool, float | None]:
    """遮挡与杂乱抓取：先确认 top_cam 被挡，再切多视角定位抓出并放入目标区。"""
    lab.task_tracker.reset(lab.engine.sim.snapshot())
    top_red = lab.detect(color="red", camera="top_cam")
    metrics["top_cam_red_count"] = len(top_red)

    res = _pick_and_lift(
        lab, "red", "cube",
        lift=0.07, approach_h=0.08, multiview=True, avoid_obstacles=True,
    )
    metrics["camera_used"] = res.get("camera_used")
    metrics["fallback_reason"] = res.get("fallback_reason")
    metrics["lifted"] = res["lifted"]
    if not res["lifted"]:
        metrics["reason"] = "遮挡场景抓取失败"
        return False, None

    # 先保持低高度从遮挡棚下方向前撤出，避免抬高碰棚顶
    zone = _zone_center(lab)
    down_quat = lab._tool_down_quat()
    exit_pos = [0.33, -0.06, 0.11]
    try:
        lab.move_l(exit_pos, quat=down_quat, speed=0.08, label="遮挡抓取：低位撤出棚下")
    except LabError:
        lab.plan_collision_free(position=exit_pos, quat=down_quat, speed=0.8, label="遮挡抓取：避障撤出棚下")
        lab.execute_last_plan()
    lab.engine.controller.wait_motion(timeout=25)

    _release_at(lab, zone[:2], hold_offset_z=res["hold_offset_z"],
                half_h=res["half_h"], object_id=res["object_id"])
    _settle(lab, 60)
    lab.task_tracker.update(lab.engine.sim.snapshot())
    ev = lab.evaluate_task()
    metrics["task_eval"] = ev
    err = ev.get("metrics", {}).get("min_error_m")
    return bool(ev["satisfied"]), (float(err) if err is not None else None)


def _run_obstacle_pick_place(lab: Laboratory, metrics: dict[str, Any]) -> tuple[bool, float | None]:
    """避障搬运：视觉抓取红方块 -> 越障搬运规划跨越隔板 -> 放置 -> 严格零障碍碰撞校验。"""
    lab.task_tracker.reset(lab.engine.sim.snapshot())
    res = _pick_and_lift(
        lab, "red", "cube",
        lift=0.09, approach_h=0.10, avoid_obstacles=True,
    )
    metrics["lifted"] = res["lifted"]
    if not res["lifted"]:
        metrics["reason"] = "抓取阶段失败"
        return False, None

    zone = _zone_center(lab)
    down_quat = lab._tool_down_quat()
    q_now = lab.engine.sim.joint_positions()
    above_target = np.array([float(zone[0]), float(zone[1]), 0.18], dtype=np.float64)
    try:
        traj = plan_clearance_transport(
            lab.engine.kin,
            q_now,
            above_target,
            down_quat,
            lab.scene.fixtures,
            held_height_m=float(res["half_h"] * 2.0),
            clearance_margin_m=0.055,
            speed_scale=0.85,
            label="避障搬运：越过隔板",
        )
    except PlanningError as exc:
        raise LabError(str(exc), code=exc.code, detail=exc.detail) from exc
    metrics["transport_meta"] = dict(traj.meta)
    lab._last_trajectory = traj
    if traj.tcp_path:
        lab.engine.set_debug_marker("trajectory", traj.tcp_path)
    lab.engine.controller.execute_trajectory(traj)
    if not lab.engine.controller.wait_motion(timeout=30):
        raise LabError("越障搬运轨迹执行超时", code="motion_timeout")
    time.sleep(0.15)

    _release_at(lab, zone[:2], hold_offset_z=res["hold_offset_z"],
                half_h=res["half_h"], object_id=res["object_id"])
    _settle(lab, 60)
    lab.task_tracker.update(lab.engine.sim.snapshot())
    ev = lab.evaluate_task()
    metrics["task_eval"] = ev
    err = ev.get("metrics", {}).get("min_error_m")
    return bool(ev["satisfied"]), (float(err) if err is not None else None)


def _run_color_sorting(lab: Laboratory, metrics: dict[str, Any]) -> tuple[bool, float | None]:
    """多区域颜色分拣：依次识别并按颜色分流至红区 / 蓝区（每区防碰撞排布）。"""
    lab.task_tracker.reset(lab.engine.sim.snapshot())
    task_dict = lab.scene.task or {}
    mapping: dict[str, str] = {"red": "zone_red", "blue": "zone_blue"}
    for pred in task_dict.get("predicates") or []:
        if pred.get("kind") == "all_sorted":
            mapping = dict((pred.get("params") or {}).get("mapping") or mapping)
            break
    zones_by_name = {z.name: z for z in lab.scene.zones}
    layouts: dict[str, list[np.ndarray]] = {zn: [] for zn in zones_by_name}
    targets_log: list[dict[str, Any]] = []
    metrics["targets"] = targets_log

    # 按初始位置从外向内顺序抓取，避免扫碰其他物体
    objs_initial = sorted(_scene_objects(lab), key=lambda o: (-float(o["pos"][0]), float(o["pos"][1])))
    for idx, obj in enumerate(objs_initial):
        color = str(obj["color"])
        zname = mapping.get(color)
        if not zname or zname not in zones_by_name:
            continue
        zone = zones_by_name[zname]
        zcenter = np.array(zone.pos[:2], dtype=np.float64)
        rec: dict[str, Any] = {
            "id": obj["id"], "name": obj["name"], "color": color, "target_zone": zname,
            "lifted_ids": [], "planned_xy": None, "collisions": [], "reason": None,
        }
        targets_log.append(rec)
        kind = "cube" if obj["kind"] == "stack_cube" else obj["kind"]
        try:
            _park(lab, lift_first=(idx == 0))
            cur_obj = _obj_pos(lab, obj["id"])
            hint = (float(cur_obj[0]), float(cur_obj[1])) if cur_obj is not None else (obj["pos"][0], obj["pos"][1])
            res = _pick_and_lift(lab, color, kind, lift=0.09, hint_xy=hint)
            rec["lifted_ids"] = res["lifted"]
            if not res["lifted"]:
                rec["reason"] = "not_lifted"
                continue
            _place_at(
                lab, zcenter,
                hold_offset_z=res["hold_offset_z"],
                half_h=res["half_h"],
                object_id=res["object_id"],
                layout=layouts[zname],
                target=rec,
                radius=float(zone.radius),
            )
        except LabError as exc:
            rec["reason"] = exc.code
            metrics.setdefault("errors", []).append(f"{obj['name']}: {exc}")

    _settle(lab, 60)
    lab.task_tracker.update(lab.engine.sim.snapshot())
    ev = lab.evaluate_task()
    metrics["task_eval"] = ev
    err = ev.get("metrics", {}).get("max_sort_error_m")
    return bool(ev["satisfied"]), (float(err) if err is not None else None)


def _run_peg_insertion(lab: Laboratory, metrics: dict[str, Any]) -> tuple[bool, float | None]:
    """接触约束插销入槽：高位夹持插销上部 -> 精确闭环对位 -> 分段竖直缓慢入槽释放。"""
    lab.task_tracker.reset(lab.engine.sim.snapshot())
    # 60 mm 高插销：抓在顶部附近（grasp_z ≈ 0.071），使指尖（TCP 下 37 mm）落在 z≈34 mm，
    # 即使插销完全落底（z_bot=0）指尖也高于 30 mm 插槽围壁，实现无卡阻纯接触入槽。
    res = _pick_and_lift(
        lab, "red", "cube",
        lift=0.09, approach_h=0.09, grasp_z_offset=0.011,
    )
    metrics["lifted"] = res["lifted"]
    if not res["lifted"]:
        metrics["reason"] = "插销抓取失败"
        return False, None

    zone = _zone_center(lab)
    slot_xy = zone[:2]
    peg_id = res["object_id"]
    half_h = float(res["half_h"])
    hold_offset_z = float(res["hold_offset_z"])
    down_quat = lab._tool_down_quat()

    # 1) 移到插槽正上方并做第一轮精密对位（< 1.5 mm）
    above_z = float(max(0.16, 0.07 + half_h + hold_offset_z))
    _goto_above(lab, slot_xy, above_z, "插销入槽：移至插槽上方")
    if peg_id is not None:
        _align_held_object(lab, slot_xy, peg_id, tolerance=0.0015, rounds=6)

    # 2) 下降至插槽口上方 6 mm 处做二次对位（防止下移过程引入微量摆偏）
    entry_z = float(0.036 + half_h + hold_offset_z)
    lab.move_l([float(slot_xy[0]), float(slot_xy[1]), entry_z], quat=down_quat,
               speed=0.03, label="插销入槽：下降至槽口对准位", check_obstacles=False)
    lab.engine.controller.wait_motion(timeout=25)
    time.sleep(0.15)
    if peg_id is not None:
        _align_held_object(lab, slot_xy, peg_id, tolerance=0.0012, rounds=5)

    # 3) 极低速竖直受控插入到底部（离开桌面 2 mm 释放，避免硬压）
    cur_tcp = np.array(lab.engine.sim.snapshot()["tcp"]["pos"])
    seat_z = float(half_h + 0.002 + hold_offset_z)
    lab.move_l([float(cur_tcp[0]), float(cur_tcp[1]), seat_z], quat=down_quat,
               speed=0.015, label="插销入槽：竖直缓慢插入", check_obstacles=False)
    lab.engine.controller.wait_motion(timeout=25)
    time.sleep(0.35)

    # 4) 分段松开夹爪并垂直撤出
    lab.gripper(0.044)
    time.sleep(0.3)
    lab.gripper_open()
    time.sleep(0.5)
    lab.move_l([float(cur_tcp[0]), float(cur_tcp[1]), float(seat_z + 0.11)], quat=down_quat,
               speed=0.04, label="插销入槽：垂直撤出", check_obstacles=False)
    lab.engine.controller.wait_motion(timeout=25)

    _settle(lab, 60)
    lab.task_tracker.update(lab.engine.sim.snapshot())
    ev = lab.evaluate_task()
    metrics["task_eval"] = ev
    err = ev.get("metrics", {}).get("insert_xy_error_m")
    return bool(ev["satisfied"]), (float(err) if err is not None else None)


def _run_push_goal(lab: Laboratory, metrics: dict[str, Any]) -> tuple[bool, float | None]:
    """接触推动到位：闭合夹爪在桌面多冲程闭环推动红方块进入目标区（全程不离桌）。"""
    lab.task_tracker.reset(lab.engine.sim.snapshot())
    lab.gripper_close()
    time.sleep(0.35)
    zone = _zone_center(lab)
    goal_xy = zone[:2]
    down_quat = lab._tool_down_quat()
    push_z = 0.052  # TCP 52 mm -> 指尖 15 mm，正中推动 40 mm 方块且不擦桌
    strokes: list[dict[str, Any]] = []
    metrics["strokes"] = strokes

    for stroke in range(3):
        # 每次推动前抬至安全高度，用真实视觉定位红方块
        tcp_now = np.array(lab.engine.sim.snapshot()["tcp"]["pos"])
        if float(tcp_now[2]) < 0.14:
            lab.move_l([float(tcp_now[0]), float(tcp_now[1]), 0.16], quat=down_quat,
                       speed=0.10, label=f"推动：第 {stroke + 1} 次抬升观察")
            lab.engine.controller.wait_motion(timeout=15)
        _park(lab, lift_first=False)
        dets = lab.detect(color="red", shape="cube", camera="top_cam")
        if not dets:
            dets = lab.detect(color="red", camera="top_cam")
        if not dets:
            metrics["reason"] = "视觉未检测到红方块"
            break
        obj_xy = np.array(dets[0]["pos_world"][:2], dtype=np.float64)
        vec = goal_xy - obj_xy
        dist = float(np.linalg.norm(vec))
        strokes.append({"stroke": stroke + 1, "start_xy": obj_xy.tolist(), "dist_m": round(dist, 4)})
        if dist <= 0.020:
            break
        u = vec / max(dist, 1e-6)
        behind_xy = obj_xy - u * 0.058
        # 指面到中心约 0.024 m，略超前推 4 mm 克服末端静摩擦
        end_xy = goal_xy - u * 0.022

        _goto_above(lab, behind_xy, 0.14, f"推动：移至方块后方({stroke + 1})")
        lab.move_l([float(behind_xy[0]), float(behind_xy[1]), push_z], quat=down_quat,
                   speed=0.05, label=f"推动：下降至推点({stroke + 1})")
        lab.engine.controller.wait_motion(timeout=20)
        lab.move_l([float(end_xy[0]), float(end_xy[1]), push_z], quat=down_quat,
                   speed=0.045, label=f"推动：水平推向目标区({stroke + 1})")
        lab.engine.controller.wait_motion(timeout=25)
        time.sleep(0.2)
        lab.move_l([float(end_xy[0]), float(end_xy[1]), 0.15], quat=down_quat,
                   speed=0.08, label=f"推动：抬离({stroke + 1})")
        lab.engine.controller.wait_motion(timeout=15)

    _settle(lab, 60)
    lab.task_tracker.update(lab.engine.sim.snapshot())
    ev = lab.evaluate_task()
    metrics["task_eval"] = ev
    err = ev.get("metrics", {}).get("push_error_m")
    return bool(ev["satisfied"]), (float(err) if err is not None else None)


def _award(task: str, success: bool, duration: float, error_m: float | None,
           metrics: dict[str, Any], lab: Laboratory) -> None:
    lab.stats["benchmarks"] += 1
    lab.db.add_benchmark(task, success, duration, error_m, metrics)
    if success:
        lab._bench_streak[task] = lab._bench_streak.get(task, 0) + 1
        if lab._bench_streak[task] >= 3:
            lab.medals.award("streak_3", note=f"{task} 连续 3 次成功")
        best = lab._bench_best.get(task)
        if best is None or duration < best:
            lab._bench_best[task] = duration
            lab.medals.award("benchmark_record", note=f"{task}: {duration:.2f}s")
        if error_m is not None and error_m < 0.010:
            lab.medals.award("high_precision", note=f"{task} 误差 {error_m * 1000:.1f} mm")
    else:
        lab._bench_streak[task] = 0


def run_benchmark(lab: Laboratory, task: str) -> dict[str, Any]:
    if task not in TASKS:
        raise LabError(f"未知 Benchmark 任务：{task}（可选 {list(TASKS)}）", code="unknown_task")
    was_paused = bool(lab.engine.sim.paused)
    lab.engine.sim.set_paused(False)
    try:
        return _run_benchmark_inner(lab, task)
    finally:
        lab.engine.sim.set_paused(was_paused)


def _run_benchmark_inner(lab: Laboratory, task: str) -> dict[str, Any]:
    spec = TASKS[task]
    lab.load_preset(spec["preset"])
    _settle(lab, 60)
    t0 = time.time()
    error_m: float | None = None
    metrics: dict[str, Any] = {"preset": spec["preset"]}
    success = False
    try:
        if task == "single_grasp":
            res = _pick_and_lift(lab, "red", "cube")
            success = bool(res["lifted"])
            metrics["lifted"] = res["lifted"]
            if not success:
                metrics["reason"] = "物体未被夹起"
        elif task in ("pick_place", "precision_place"):
            res = _pick_and_lift(lab, "red", "cube")
            if not res["lifted"]:
                metrics["reason"] = "抓取阶段失败，无法放置"
            else:
                zone = _zone_center(lab)
                _place_at(lab, zone[:2], hold_offset_z=res["hold_offset_z"],
                          half_h=res["half_h"], object_id=res["object_id"])
                time.sleep(0.8)
                objs = [o for o in _scene_objects(lab) if o["kind"] == "cube"]
                if not objs:
                    metrics["reason"] = "场景中没有立方体"
                else:
                    obj = min(objs, key=lambda o: float(np.linalg.norm(
                        np.array(o["pos"][:2]) - zone[:2])))
                    error_m = float(np.linalg.norm(np.array(obj["pos"][:2]) - zone[:2]))
                    threshold = 0.010 if task == "precision_place" else 0.030
                    success = error_m < threshold
                    metrics["final_pos"] = obj["pos"]
                    metrics["zone"] = zone.tolist()
                    metrics["threshold_m"] = threshold
                    if success:
                        lab.stats["places"] += 1
                        lab.medals.award("first_place", note=f"误差 {error_m * 1000:.1f} mm")
        elif task == "multi_grasp":
            done = _multi_grasp(lab, metrics)
            metrics["placed"] = done
            metrics["placed_count"] = len(done)
            success = len(done) >= 3
            if done:
                lab.stats["places"] += len(done)
        elif task == "vision_grasp":
            _park(lab)
            res = _pick_and_lift(lab, "green", "cube", lift=0.08)
            success = bool(res["lifted"])
            metrics["lifted"] = res["lifted"]
            if success:
                lab.medals.award("first_vision_grasp")
        elif task == "stack3":
            zone = _zone_center(lab)
            cube_h = 0.032
            placed: list[dict[str, Any]] = []
            targets = sorted(_scene_objects(lab), key=lambda o: -float(o["pos"][1]))[:3]
            for target in targets:
                try:
                    _park(lab)
                    res = _pick_and_lift(lab, target["color"], "cube", lift=0.05,
                                         hint_xy=(target["pos"][0], target["pos"][1]))
                    if not res["lifted"]:
                        metrics.setdefault("errors", []).append(f"{target['name']} 未被夹起")
                        continue
                    # 以"当前堆叠最高点"为目标，逐层往上放
                    stacked_now = [o for o in _scene_objects(lab)
                                   if abs(o["pos"][0] - zone[0]) < 0.06
                                   and abs(o["pos"][1] - zone[1]) < 0.06 and o["pos"][2] > 0.008]
                    if stacked_now:
                        top = max(stacked_now, key=lambda o: float(o["pos"][2]))
                        target_xy = np.array([float(top["pos"][0]), float(top["pos"][1])])
                        center_z = float(top["pos"][2]) + cube_h
                        metrics.setdefault("placements", []).append(
                            {"cube": target["name"], "target": target_xy.tolist(),
                             "center_z": center_z, "top_of": top["name"],
                             "top_pos": [float(v) for v in top["pos"]]})
                    else:
                        target_xy = zone[:2]
                        center_z = cube_h / 2.0 + 0.0015
                        metrics.setdefault("placements", []).append(
                            {"cube": target["name"], "target": target_xy.tolist(),
                             "center_z": center_z, "top_of": None})
                    _place_on_stack(lab, target_xy, res, center_z)
                    _settle(lab, 30)
                    o = _obj_pos(lab, res["object_id"]) if res.get("object_id") else None
                    if o is not None:
                        placed.append({"id": res["object_id"], "pos": [float(v) for v in o]})
                        print(f"[stack3] 放置后 {target['name']} 实际位置 "
                              f"({o[0]:.3f},{o[1]:.3f},{o[2]:.3f}) "
                              f"xy误差={np.linalg.norm(o[:2]-target_xy)*1000:.1f}mm "
                              f"z误差={(o[2]-center_z)*1000:.1f}mm")
                    else:
                        print(f"[stack3] 物体在放置后消失：{res.get('object_id')}")
                except LabError as exc:
                    metrics.setdefault("errors", []).append(str(exc))
            cubes = [o for o in _scene_objects(lab)
                     if abs(o["pos"][0] - zone[0]) < 0.06 and abs(o["pos"][1] - zone[1]) < 0.06
                     and o["pos"][2] > 0.008]
            zs = sorted(float(o["pos"][2]) for o in cubes)
            success = (len(zs) >= 3 and zs[1] - zs[0] > 0.018 and zs[2] - zs[1] > 0.018)
            metrics["stack_heights"] = zs
            metrics["placed_objects"] = len(placed)
            if success:
                lab.stats["stacks"] += 1
                lab.medals.award("first_stack")
                lab.medals.award("hard_task")
        elif task == "occluded_grasp":
            success, error_m = _run_occluded_grasp(lab, metrics)
            if success:
                lab.stats["places"] += 1
                lab.medals.award("hard_task", note="遮挡与杂乱抓取通过")
        elif task == "obstacle_pick_place":
            success, error_m = _run_obstacle_pick_place(lab, metrics)
            if success:
                lab.stats["places"] += 1
                lab.medals.award("hard_task", note="避障搬运通过")
        elif task == "color_sorting":
            success, error_m = _run_color_sorting(lab, metrics)
            if success:
                lab.stats["places"] += 4
                lab.medals.award("hard_task", note="多区域颜色分拣通过")
        elif task == "peg_insertion":
            success, error_m = _run_peg_insertion(lab, metrics)
            if success:
                lab.stats["places"] += 1
                lab.medals.award("hard_task", note="接触约束插销入槽通过")
        elif task == "push_goal":
            success, error_m = _run_push_goal(lab, metrics)
            if success:
                lab.stats["places"] += 1
                lab.medals.award("hard_task", note="接触推动到位通过")
        else:  # pragma: no cover
            raise LabError(f"任务 {task} 未实现", code="not_implemented")
    except LabError as exc:
        metrics["error"] = str(exc)
        metrics["error_code"] = exc.code
        success = False
    duration = time.time() - t0
    _award(task, success, duration, error_m, metrics, lab)
    return {
        "task": task,
        "name": spec["name"],
        "success": bool(success),
        "duration_s": round(duration, 3),
        "error_m": error_m,
        "metrics": metrics,
        "stats": lab.db.benchmark_success_rate(task),
    }
