"""M1/M2 验收测试：问题驱动场景、静态障碍语义、多视角防遮挡检测、Bi-RRT-Connect 避障规划、
声明式 TaskEvaluator 正负判定与固定种子可复现初始化。

所有物理与视觉测试均基于真实 MuJoCo 引擎与真实 RGB-D 渲染，不使用 mock。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api.server import create_app  # noqa: E402
from app.data.db import Database  # noqa: E402
from app.kinematics.kinematics import Kinematics  # noqa: E402
from app.lab import Laboratory  # noqa: E402
from app.planning.planning import (  # noqa: E402
    PlanningError,
    plan_cartesian,
    plan_clearance_transport,
    plan_collision_free,
)
from app.simulation.math3d import euler_xyz_to_quat  # noqa: E402
from app.simulation.scene import (  # noqa: E402
    PRESETS,
    FixtureSpec,
    ObjectSpec,
    SceneSpec,
    ZoneSpec,
    build_preset,
)
from app.simulation.simulator import Simulator  # noqa: E402
from app.tasks.task_spec import (  # noqa: E402
    EpisodeTracker,
    TaskEvaluator,
    TaskSpec,
    fixture_world_aabb,
    materialize_scene,
)

NEW_PRESETS = (
    "clutter_occluded",
    "obstacle_transport",
    "sorting",
    "peg_insertion",
    "push_goal",
)


# ------------------------------------------------------------ 1. 新场景编译与物理稳定
@pytest.mark.parametrize("preset", NEW_PRESETS)
def test_new_presets_compile_stable_and_semantics(preset: str) -> None:
    scene = build_preset(preset)
    # 序列化往返保持 fixtures / task / zone 颜色标签完整
    roundtrip = SceneSpec.from_dict(scene.to_dict())
    assert len(roundtrip.objects) == len(scene.objects)
    assert len(roundtrip.fixtures) == len(scene.fixtures)
    assert len(roundtrip.zones) == len(scene.zones)
    assert roundtrip.task is not None
    ts = TaskSpec.from_dict(roundtrip.task)
    assert len(ts.predicates) >= 1

    sim = Simulator(roundtrip, realtime=False)
    for _ in range(60):
        sim.step_once()
    snap = sim.snapshot()
    kin = Kinematics(sim.model, profile=sim.profile, binding=sim.binding)
    assert not kin.is_state_colliding(sim.joint_positions()), f"{preset} 初始姿态存在碰撞"
    assert snap["collision"]["count"] == 0, f"{preset} 静止时出现异常碰撞: {snap['collision']}"

    # 物体全部稳定静止在桌面上
    for obj in snap["objects"]:
        assert obj["pos"][2] > 0.008, f"{preset} 物体掉落桌面: {obj}"

    # 静态工装障碍物必须具有 obstacle 语义角色且标记为 static
    disp = sim.display_model(scene_revision=1)
    by_name = {b["name"]: b for b in disp["bodies"]}
    for fix in scene.fixtures:
        bname = f"fixture_{fix.fixture_id}"
        assert bname in by_name, f"{preset} 缺少导出工装刚体 {bname}"
        assert by_name[bname]["role"] == "obstacle"
        assert by_name[bname]["static"] is True

    # push_goal 启动时夹爪应处于闭合态
    if preset == "push_goal":
        assert snap["gripper"]["opening_m"] < 0.005


def test_sorting_colored_zones_and_peg_dimensions() -> None:
    sorting = build_preset("sorting")
    colors = {z.name: z.color for z in sorting.zones}
    assert colors == {"zone_red": "red", "zone_blue": "blue"}
    labels = {z.name: z.label for z in sorting.zones}
    assert labels["zone_red"] == "红区"
    assert labels["zone_blue"] == "蓝区"

    peg_scene = build_preset("peg_insertion")
    peg = peg_scene.objects[0]
    assert peg.name == "red_peg"
    assert peg.height == pytest.approx(0.060)
    assert peg.half_height() == pytest.approx(0.030)
    assert peg.size_tuple() == pytest.approx((0.017, 0.017, 0.030))


# ------------------------------------------------------------ 2. 避障规划与直线碰撞拒绝
def test_obstacle_transport_straight_line_rejected_and_rrt_succeeds() -> None:
    scene = build_preset("obstacle_transport")
    sim = Simulator(scene, realtime=False)
    kin = Kinematics(sim.model, profile=sim.profile, binding=sim.binding)
    down_quat = euler_xyz_to_quat(math.pi, 0.0, 0.0)

    # 在隔板两侧低高度各取一个无碰撞位姿
    ik_left = kin.ik(np.array([0.42, 0.16, 0.08]), target_quat=down_quat)
    ik_right = kin.ik(np.array([0.42, -0.16, 0.08]), target_quat=down_quat)
    assert ik_left.ok and ik_right.ok
    assert not kin.is_state_colliding(ik_left.q)
    assert not kin.is_state_colliding(ik_right.q)

    # 1) 直线笛卡尔穿墙路径必须触发 collision_detected
    with pytest.raises(PlanningError) as exc_info:
        plan_cartesian(
            kin,
            ik_left.q,
            np.array([0.42, -0.16, 0.08]),
            target_quat=down_quat,
            check_obstacles=True,
        )
    assert exc_info.value.code == "collision_detected"

    # 2) Bi-RRT-Connect 必须找到全程无碰撞路径
    traj = plan_collision_free(kin, ik_left.q, ik_right.q, max_iters=800, seed=7)
    assert traj.kind == "collision_free"
    assert len(traj.waypoints) >= 20
    assert np.allclose(traj.waypoints[0], ik_left.q, atol=1e-6)
    assert np.allclose(traj.waypoints[-1], ik_right.q, atol=1e-6)
    for wp in traj.waypoints:
        assert not kin.is_state_colliding(wp, include_obstacles=True, include_table=True), (
            "Bi-RRT-Connect 输出路径存在碰撞点"
        )

    # 3) 越障搬运规划自动抬高至隔板上方安全高度
    ctraj = plan_clearance_transport(
        kin,
        ik_left.q,
        np.array([0.42, -0.16, 0.16]),
        down_quat,
        scene.fixtures,
        held_height_m=0.04,
        clearance_margin_m=0.055,
    )
    assert ctraj.meta["safe_z_m"] >= 0.24
    assert any(pt[2] >= 0.24 for pt in ctraj.tcp_path)
    for wp in ctraj.waypoints:
        assert not kin.is_state_colliding(wp, include_obstacles=True, include_table=True)


# ------------------------------------------------------------ 3. TaskEvaluator 正负判定
def _fake_snap(
    objects: list[dict],
    *,
    held: list[str] | None = None,
    collision_pairs: list[dict] | None = None,
) -> dict:
    return {
        "objects": objects,
        "grasp": {"contact": bool(held), "object_ids": list(held or []), "force_n": 0.0, "opening_m": 0.056},
        "collision": {"count": len(collision_pairs or []), "pairs": list(collision_pairs or [])},
    }


def test_task_evaluator_positive_and_negative_predicates() -> None:
    # A. obstacle_transport: 落区 + 零障碍碰撞
    obs_scene = build_preset("obstacle_transport")
    obj0 = obs_scene.objects[0]
    zone0 = obs_scene.zones[0]
    tracker = EpisodeTracker()
    init_snap = _fake_snap([{
        "id": obj0.object_id, "name": obj0.name, "kind": obj0.kind, "color": obj0.color,
        "pos": list(obj0.pos), "quat": [1.0, 0.0, 0.0, 0.0],
    }])
    tracker.reset(init_snap)
    goal_snap = _fake_snap([{
        "id": obj0.object_id, "name": obj0.name, "kind": obj0.kind, "color": obj0.color,
        "pos": [zone0.pos[0], zone0.pos[1], 0.02], "quat": [1.0, 0.0, 0.0, 0.0],
    }])
    tracker.update(goal_snap)
    ev_ok = TaskEvaluator.evaluate(goal_snap, obs_scene, tracker)
    assert ev_ok["satisfied"] is True
    assert ev_ok["progress"] == pytest.approx(1.0)

    # 一旦历史出现机械臂-障碍物碰撞，即使物体到达目标区也必须判失败
    col_snap = _fake_snap(
        goal_snap["objects"],
        collision_pairs=[{"a": "fl_geo", "b": "fixture_barrier_geo", "force": 15.0, "kind": "机械臂-障碍物"}],
    )
    tracker.update(col_snap)
    ev_col = TaskEvaluator.evaluate(goal_snap, obs_scene, tracker)
    assert ev_col["satisfied"] is False
    assert ev_col["metrics"]["obstacle_collisions"] == 1

    # B. push_goal: 推动到位成功，但被抓离桌后放下必须判失败
    push_scene = build_preset("push_goal")
    po = push_scene.objects[0]
    pz = push_scene.zones[0]
    t_push = EpisodeTracker()
    t_push.reset(_fake_snap([{
        "id": po.object_id, "name": po.name, "kind": po.kind, "color": po.color,
        "pos": list(po.pos), "quat": [1.0, 0.0, 0.0, 0.0],
    }]))
    at_goal = _fake_snap([{
        "id": po.object_id, "name": po.name, "kind": po.kind, "color": po.color,
        "pos": [pz.pos[0], pz.pos[1], 0.02], "quat": [1.0, 0.0, 0.0, 0.0],
    }])
    t_push.update(at_goal)
    assert TaskEvaluator.evaluate(at_goal, push_scene, t_push)["satisfied"] is True

    # 记录一次抬离桌面 12 cm 后再放回目标区 -> 不满足纯推动约束
    t_push.update(_fake_snap([{
        "id": po.object_id, "name": po.name, "kind": po.kind, "color": po.color,
        "pos": [pz.pos[0], pz.pos[1], 0.12], "quat": [1.0, 0.0, 0.0, 0.0],
    }]))
    t_push.update(at_goal)
    ev_lifted = TaskEvaluator.evaluate(at_goal, push_scene, t_push)
    assert ev_lifted["satisfied"] is False
    assert ev_lifted["metrics"]["push_peak_z_m"] >= 0.11

    # C. peg_insertion: 直立落底通过，倾倒 35° 或未释放必须判失败
    peg_scene = build_preset("peg_insertion")
    peg = peg_scene.objects[0]
    slot = peg_scene.zones[0]
    seated = _fake_snap([{
        "id": peg.object_id, "name": peg.name, "kind": peg.kind, "color": peg.color,
        "pos": [slot.pos[0], slot.pos[1], 0.030], "quat": [1.0, 0.0, 0.0, 0.0],
    }])
    assert TaskEvaluator.evaluate(seated, peg_scene)["satisfied"] is True

    tilted_q = euler_xyz_to_quat(math.radians(35.0), 0.0, 0.0).tolist()
    tilted = _fake_snap([{
        "id": peg.object_id, "name": peg.name, "kind": peg.kind, "color": peg.color,
        "pos": [slot.pos[0], slot.pos[1], 0.030], "quat": tilted_q,
    }])
    ev_tilt = TaskEvaluator.evaluate(tilted, peg_scene)
    assert ev_tilt["satisfied"] is False
    assert ev_tilt["metrics"]["insert_tilt_deg"] > 30.0

    still_held = _fake_snap(seated["objects"], held=[peg.object_id])
    assert TaskEvaluator.evaluate(still_held, peg_scene)["satisfied"] is False

    # D. sorting: 全部放入对应颜色区通过，放错区判失败
    sort_scene = build_preset("sorting")
    zmap = {z.name: z for z in sort_scene.zones}
    good_objs = [
        {
            "id": o.object_id, "name": o.name, "kind": o.kind, "color": o.color,
            "pos": [zmap["zone_red" if o.color == "red" else "zone_blue"].pos[0],
                    zmap["zone_red" if o.color == "red" else "zone_blue"].pos[1],
                    o.half_height()],
            "quat": [1.0, 0.0, 0.0, 0.0],
        }
        for o in sort_scene.objects
    ]
    assert TaskEvaluator.evaluate(_fake_snap(good_objs), sort_scene)["satisfied"] is True
    # 把第一个红色物体错放到蓝区
    bad_objs = [dict(x) for x in good_objs]
    bad_objs[0]["pos"] = [zmap["zone_blue"].pos[0], zmap["zone_blue"].pos[1], 0.02]
    ev_bad_sort = TaskEvaluator.evaluate(_fake_snap(bad_objs), sort_scene)
    assert ev_bad_sort["satisfied"] is False
    assert ev_bad_sort["metrics"]["sorted_count"] == 3


# ------------------------------------------------------------ 4. 可复现初始化与 API 闭环
def test_materialize_scene_reproducible_and_barrier_side_preserved() -> None:
    base = build_preset("obstacle_transport")
    s1 = materialize_scene(base, seed=42, randomize=True)
    s2 = materialize_scene(base, seed=42, randomize=True)
    s3 = materialize_scene(base, seed=99, randomize=True)

    assert np.allclose(s1.objects[0].pos, s2.objects[0].pos, atol=1e-12)
    assert not np.allclose(s1.objects[0].pos, s3.objects[0].pos, atol=1e-5)
    # 随机扰动后物体仍保持在隔板 +Y 一侧，不能跨越障碍
    for sc in (s1, s3):
        assert sc.objects[0].pos[1] > 0.04


def test_occlusion_multiview_and_task_rest_api(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    db = Database(tmp_path / "task_api.sqlite3")
    lab = Laboratory(scene_name="clutter_occluded", realtime=False, start_engine=False, db=db)
    app = create_app(lab)
    try:
        with TestClient(app) as client:
            # 1) 预设列表包含全部 5 个新预设且支持 ?details=true
            presets = client.get("/api/scene/presets").json()
            for name in NEW_PRESETS:
                assert name in presets
            details = client.get("/api/scene/presets?details=true").json()
            assert any(d["name"] == "obstacle_transport" and d["challenge"] for d in details)

            # 2) clutter_occluded: top_cam 必须被物理遮挡（红方块检测为 0），multiview 自动切 side_cam 且精度 < 15 mm
            r_top = client.get("/api/vision/detect?camera=top_cam&color=red")
            assert r_top.status_code == 200, r_top.text
            assert r_top.json()["result"]["detections"] == [], "top_cam 应被遮挡棚物理遮挡，不应直接看到红方块"

            r_mv = client.get("/api/vision/detect_multiview?color=red&shape=cube")
            assert r_mv.status_code == 200, r_mv.text
            mv = r_mv.json()["result"]
            assert mv["camera_used"] == "side_cam"
            assert mv["fallback_reason"]
            assert len(mv["detections"]) >= 1
            det_xy = np.asarray(mv["detections"][0]["pos_world"][:2], dtype=np.float64)
            true_red = next(o for o in lab.scene.objects if o.name == "red_cube")
            err_mm = float(np.linalg.norm(det_xy - np.asarray(true_red.pos[:2]))) * 1000.0
            assert err_mm < 15.0, f"side_cam 补偿后定位误差过高: {err_mm:.2f} mm"

            # 3) /api/task/status 与 /api/task/reset 确定性复现
            st_r = client.get("/api/task/status")
            assert st_r.status_code == 200
            assert st_r.json()["eval"]["has_task"] is True

            r1 = client.post("/api/task/reset", json={"seed": 42, "randomize": True})
            assert r1.status_code == 200, r1.text
            p1 = [o["pos"] for o in r1.json()["result"]["scene"]["objects"]]
            r_other = client.post("/api/task/reset", json={"seed": 77, "randomize": True})
            p_other = [o["pos"] for o in r_other.json()["result"]["scene"]["objects"]]
            r2 = client.post("/api/task/reset", json={"seed": 42, "randomize": True})
            p2 = [o["pos"] for o in r2.json()["result"]["scene"]["objects"]]
            assert np.allclose(p1, p2, atol=1e-9), "相同 seed 两次重置坐标未完全复现"
            assert not np.allclose(p1, p_other, atol=1e-5), "不同 seed 应产生不同初始位置"

            # 4) /api/task/spec 动态更新自定义谓词
            custom_task = {
                "task_id": "custom_lift",
                "title": "自定义抬升任务",
                "target_object": "red_cube",
                "predicates": [{"kind": "object_lifted", "params": {"object": "red_cube", "min_lift_m": 0.05}}],
            }
            r_spec = client.post("/api/task/spec", json={"task": custom_task})
            assert r_spec.status_code == 200, r_spec.text
            assert r_spec.json()["result"]["eval"]["task_id"] == "custom_lift"

            # 5) /api/plan/collision_free 在 obstacle_transport 场景下正常规划
            assert client.post("/api/scene/preset", json={"name": "obstacle_transport"}).status_code == 200
            r_cf = client.post(
                "/api/plan/collision_free",
                json={"position": [0.42, -0.16, 0.16], "speed": 1.0, "seed": 3},
            )
            assert r_cf.status_code == 200, r_cf.text
            cf_res = r_cf.json()["result"]
            assert cf_res["kind"] == "collision_free"
            assert len(cf_res["tcp_path"]) >= 2
    finally:
        db.close()


def test_ws_state_task_eval_and_hot_reset_zone_broadcast(tmp_path: Path) -> None:
    """验证 WS state 实时附带 task_eval，且热重置移动目标区时会递增 scene_revision 并推送 scene_model。"""
    db = Database(tmp_path / "task_ws.sqlite3")
    lab = Laboratory(scene_name="push_goal", realtime=False, start_engine=False, db=db)
    app = create_app(lab)
    try:
        with TestClient(app) as client:
            with client.websocket_connect("/ws") as ws:
                hello = ws.receive_json()
                assert hello["type"] == "hello"
                rev0 = int(hello["scene_revision"])

                # 1) WS state 帧必须包含与 REST 一致的 task_eval
                client.post("/api/sim/step", json={"n": 2})
                st_msg = None
                for _ in range(40):
                    msg = ws.receive_json()
                    if msg.get("type") == "state":
                        st_msg = msg
                        break
                assert st_msg is not None, "未收到 WS state 消息"
                te = st_msg["data"].get("task_eval")
                assert isinstance(te, dict) and te.get("has_task") is True
                assert te.get("task_id") == "push_goal"

                # 2) push_goal 热重置带 zone_jitter_xy 时必须递增 revision 并广播 scene_model
                r_rst = client.post(
                    "/api/task/reset",
                    json={"seed": 11, "randomize": True, "zone_jitter_xy": 0.05},
                )
                assert r_rst.status_code == 200, r_rst.text
                expected_zpos = r_rst.json()["result"]["scene"]["zones"][0]["pos"]

                sm = None
                for _ in range(40):
                    msg = ws.receive_json()
                    if msg.get("type") == "scene_model":
                        sm = msg
                        break
                assert sm is not None, "热重置移动目标区后未收到 WS scene_model 广播"
                assert int(sm["revision"]) > rev0
                pushed_zpos = sm["data"]["scene"]["zones"][0]["pos"]
                np.testing.assert_allclose(pushed_zpos[:2], expected_zpos[:2], atol=1e-6)
    finally:
        db.close()


# ------------------------------------------------------------ 5. 审查问题回归测试（全部 9 项）
def test_manual_step_dispatches_tick_listeners_and_tracks_every_tick(tmp_path: Path) -> None:
    """回归 #1 & #2：step_manual 必须触发 tick listener，且每个物理/控制 tick 都记录峰值与障碍碰撞。"""
    db = Database(tmp_path / "manual_tick.sqlite3")
    lab = Laboratory(scene_name="push_goal", realtime=False, start_engine=False, db=db)
    try:
        # 1) push_goal 暂停态下手动单步（奇数 step_counter=1），抬升物体必须被 task_tracker 记录
        po = lab.scene.objects[0]
        pz = lab.scene.zones[0]
        lab.engine.sim.set_object_pose(po.object_id, (po.pos[0], po.pos[1], 0.11))
        lab.step(1)
        assert lab.task_tracker.step_count == 1
        assert lab.task_tracker.max_z_by_id[po.object_id] >= 0.095
        # 再放回目标区并单步，仍须因曾离桌而判失败
        lab.engine.sim.set_object_pose(po.object_id, (pz.pos[0], pz.pos[1], po.half_height()))
        lab.step(1)
        ev_push = lab.evaluate_task()
        assert ev_push["satisfied"] is False
        assert ev_push["metrics"]["push_peak_z_m"] >= 0.095

        # 2) obstacle_transport 在单个奇数手动步中碰障碍物，随后移开，绝不能漏检碰撞
        lab.load_preset("obstacle_transport")
        sim = lab.engine.sim
        kin = lab.engine.kin
        down_quat = euler_xyz_to_quat(math.pi, 0.0, 0.0)
        # 取一个真实与隔板干涉的关节角
        ik_hit = kin.ik(np.array([0.44, 0.0, 0.08]), target_quat=down_quat)
        assert ik_hit.ok and kin.is_state_colliding(ik_hit.q, include_obstacles=True, include_table=False)

        with sim.lock:
            for qadr, val in zip(sim.binding.arm_qpos_adr, ik_hit.q):
                sim.data.qpos[qadr] = float(val)
            sim.data.qvel[:] = 0.0
        sim.set_joint_targets(ik_hit.q)
        lab.step(1)  # 仅推进 1 个控制周期（step_counter 为奇数）
        assert lab.task_tracker.obstacle_collisions >= 1, "单控制周期障碍碰撞不应被奇偶跳帧漏掉"

        # 立刻恢复安全位姿并将物体放入目标区，任务仍须因历史障碍碰撞判失败
        home_q = sim.profile.default_home_qpos()
        with sim.lock:
            for qadr, val in zip(sim.binding.arm_qpos_adr, home_q):
                sim.data.qpos[qadr] = float(val)
            sim.data.qvel[:] = 0.0
        sim.set_joint_targets(home_q)
        obj0 = lab.scene.objects[0]
        z0 = lab.scene.zones[0]
        sim.set_object_pose(obj0.object_id, (z0.pos[0], z0.pos[1], obj0.half_height()))
        lab.step(1)
        ev_obs = lab.evaluate_task()
        assert ev_obs["satisfied"] is False
        assert ev_obs["metrics"]["obstacle_collisions"] >= 1

        # 3) EpisodeTracker 合并子步 extra_obstacle_pairs 且同步同对不重复计数
        tr = EpisodeTracker()
        clean = _fake_snap([{
            "id": obj0.object_id, "name": obj0.name, "kind": obj0.kind, "color": obj0.color,
            "pos": list(obj0.pos), "quat": [1.0, 0.0, 0.0, 0.0],
        }])
        tr.reset(clean)
        tr.update(
            clean,
            extra_obstacle_pairs=[{"a": "fl_geo", "b": "fixture_barrier_geo", "force": 9.5, "kind": "机械臂-障碍物"}],
        )
        assert tr.obstacle_collisions == 1
        assert tr.max_obstacle_force_n == pytest.approx(9.5)

        # 4) 超过 50 次低力擦碰后出现一次高力碰撞，带 max_force_n 阈值的谓词绝不能漏判
        tr_cap = EpisodeTracker()
        tr_cap.reset(clean)
        for _ in range(55):
            tr_cap.update(
                clean,
                extra_obstacle_pairs=[{"a": "fl_geo", "b": "fixture_barrier_geo", "force": 0.5, "kind": "机械臂-障碍物"}],
            )
        tr_cap.update(
            clean,
            extra_obstacle_pairs=[{"a": "fl_geo", "b": "fixture_barrier_geo", "force": 12.0, "kind": "机械臂-障碍物"}],
        )
        ev_force = TaskEvaluator.evaluate(
            clean,
            lab.scene,
            tr_cap,
            task_spec={
                "task_id": "force_thresh",
                "title": "高力碰撞阈值",
                "predicates": [{"kind": "no_obstacle_collision", "params": {"max_collisions": 0, "max_force_n": 5.0}}],
            },
        )
        assert ev_force["satisfied"] is False
        assert ev_force["metrics"]["obstacle_collisions"] == 1
    finally:
        lab.shutdown()
        db.close()


def test_model_eval_keeps_inferring_lock_across_episode_resets(tmp_path: Path) -> None:
    """回归 #3：model_eval 回合重置期间 _inferring 全程保持 True，并发改场景必须被 conflict 拒绝。"""
    import threading
    from app.lab import LabError

    class _DummyRunner:
        policy_hz = 10.0
        joint_names = ["J1", "J2", "J3", "J4", "J5", "J6"]
        task_binding = {"scene_name": "pick_place", "target_object": "red_cube", "target_zone": "place_zone"}

        def __init__(self, on_step) -> None:
            self._on_step = on_step
            self._called = False

        def build_obs(self, snap, joint_names, goal_pos=None, target_object_name=None):
            return np.zeros(7, dtype=np.float32)

        def act(self, obs):
            if not self._called:
                self._called = True
                self._on_step()
            return np.zeros(7, dtype=np.float32)

        def decode_action(self, action, q_now, max_gripper_m=0.056):
            return np.asarray(q_now, dtype=np.float64), float(max_gripper_m)

    db = Database(tmp_path / "eval_lock.sqlite3")
    lab = Laboratory(scene_name="pick_place", realtime=False, start_engine=False, db=db)
    try:
        observed_flags: list[bool] = []
        conflict_errors: list[str] = []
        cross_thread_errors: list[str] = []

        def _probe_from_other_thread() -> None:
            def _worker() -> None:
                for fn in (
                    lambda: lab.reset_task(seed=888, randomize=True),
                    lambda: lab.load_preset("basic"),
                ):
                    try:
                        fn()
                        cross_thread_errors.append("UNEXPECTED_SUCCESS")
                    except LabError as exc:
                        cross_thread_errors.append(exc.code)

            t = threading.Thread(target=_worker)
            t.start()
            t.join(timeout=5.0)

        lab._loaded_policy = {"runner": _DummyRunner(_probe_from_other_thread), "model": {"id": 1, "name": "dummy"}}
        orig_reset_locked = lab._reset_task_locked

        def _wrapped_reset_locked(**kwargs):
            observed_flags.append(bool(lab._inferring))
            # 验证在重置窗口内公开改场景入口均被 _inferring=True 拒绝（RLock 同线程重入无死锁）
            for fn in (
                lambda: lab.reset_task(seed=999, randomize=True),
                lambda: lab.load_preset("basic"),
            ):
                try:
                    fn()
                    conflict_errors.append("UNEXPECTED_SUCCESS")
                except LabError as exc:
                    conflict_errors.append(exc.code)
            return orig_reset_locked(**kwargs)

        lab._reset_task_locked = _wrapped_reset_locked  # type: ignore[method-assign]
        ev = lab.model_eval(episodes=2, eval_seed=100, randomize=True, max_steps=10)
        assert ev["episodes"] == 2
        assert observed_flags == [True, True], f"重置期间 _inferring 不应放开: {observed_flags}"
        assert conflict_errors == ["conflict", "conflict", "conflict", "conflict"]
        assert cross_thread_errors == ["conflict", "conflict"]
        assert lab._inferring is False
    finally:
        lab.shutdown()
        db.close()


def test_rotated_fixture_3d_aabb_and_clearance_rejection() -> None:
    """回归 #4、#5、#6：旋转工装精确三维包围盒、越障规划计入旋转、超出安全高度上限时明确拒绝。"""
    # 1) 精确三维 AABB 校验（对照旋转后真实顶点包络）
    q_tilt_y = tuple(float(v) for v in euler_xyz_to_quat(0.0, math.radians(45.0), 0.0))
    box_fix = FixtureSpec(
        name="tilted_beam",
        kind="box",
        pos=(0.42, 0.0, 0.12),
        size=(0.10, 0.012, 0.02),
        quat=q_tilt_y,
    )
    lo, hi = fixture_world_aabb(box_fix)
    from app.simulation.math3d import quat_to_mat
    rot = quat_to_mat(q_tilt_y)
    corners = np.array([
        [sx * 0.10, sy * 0.012, sz * 0.02]
        for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)
    ])
    world_corners = np.array(box_fix.pos) + (corners @ rot.T)
    np.testing.assert_allclose(lo, world_corners.min(axis=0), atol=1e-9)
    np.testing.assert_allclose(hi, world_corners.max(axis=0), atol=1e-9)
    # 旋转后 Z 顶面应从 0.14 抬升至 ~0.205
    assert hi[2] > 0.20

    # 旋转圆柱体（绕 X 旋转 90° 使其沿 Y 轴横放）
    q_cyl_x = tuple(float(v) for v in euler_xyz_to_quat(math.radians(90.0), 0.0, 0.0))
    cyl_fix = FixtureSpec(
        name="horizontal_rod",
        kind="cylinder",
        pos=(0.42, 0.0, 0.08),
        size=(0.02, 0.12, 0.0),
        quat=q_cyl_x,
    )
    clo, chi = fixture_world_aabb(cyl_fix)
    np.testing.assert_allclose(chi - clo, [0.04, 0.24, 0.04], atol=1e-9)

    # 2) materialize_scene 对绕 Y 倾斜延伸到桌面高度的工装必须避开其真实三维包络
    base_rot = SceneSpec(
        name="rot_test",
        objects=[ObjectSpec(name="red_cube", kind="cube", color="red", pos=(0.42, 0.10, 0.02), size=0.04)],
        fixtures=[
            # 中心在 z=0.09，未旋转时底部 z=0.09-0.01=0.08 高于 4cm 方块，但绕 Y 旋 90° 后底部降到 z=0.01 与方块同高
            FixtureSpec(
                name="tilted_blade",
                kind="box",
                pos=(0.42, 0.0, 0.09),
                size=(0.08, 0.09, 0.01),
                quat=tuple(float(v) for v in euler_xyz_to_quat(0.0, math.radians(90.0), 0.0)),
            )
        ],
    )
    blo, bhi = fixture_world_aabb(base_rot.fixtures[0])
    assert blo[2] == pytest.approx(0.01, abs=1e-6)
    assert bhi[2] == pytest.approx(0.17, abs=1e-6)
    for seed in range(10):
        ms = materialize_scene(base_rot, seed=seed, randomize=True, object_jitter_xy=0.12)
        ox, oy, _ = ms.objects[0].pos
        pad = 0.04 * 0.5 * math.sqrt(2.0) + 0.012
        overlaps = (blo[0] - pad <= ox <= bhi[0] + pad) and (blo[1] - pad <= oy <= bhi[1] + pad)
        assert not overlaps, f"seed={seed} 物体落入旋转障碍物三维包围盒内: ({ox:.3f}, {oy:.3f})"

    # 3) plan_clearance_transport 计入绕 Z 旋转 90° 后的横向投影与绕 Y 倾斜后的真实顶高
    scene = build_preset("pick_place")
    sim = Simulator(scene, realtime=False)
    kin = Kinematics(sim.model, profile=sim.profile, binding=sim.binding)
    down_quat = euler_xyz_to_quat(math.pi, 0.0, 0.0)
    ik_start = kin.ik(np.array([0.33, 0.14, 0.12]), target_quat=down_quat)
    assert ik_start.ok

    # 未旋转时 X 范围 [0.408, 0.432]（+pad 0.055 -> [0.353, 0.487]），路径 x=0.33 会漏检；
    # 绕 Z 旋 90° 后 X 范围扩展为 [0.28, 0.56]，路径 x=0.33 必命中！
    rot_z_wall = FixtureSpec(
        name="rot_z_wall",
        kind="box",
        pos=(0.42, 0.0, 0.06),
        size=(0.012, 0.14, 0.06),
        quat=tuple(float(v) for v in euler_xyz_to_quat(0.0, 0.0, math.radians(90.0))),
    )
    ctraj = plan_clearance_transport(
        kin,
        ik_start.q,
        np.array([0.33, -0.14, 0.12]),
        down_quat,
        [rot_z_wall],
        held_height_m=0.04,
        clearance_margin_m=0.055,
    )
    assert ctraj.meta["max_obs_top_m"] == pytest.approx(0.12, abs=1e-4)
    assert ctraj.meta["safe_z_m"] >= 0.12 + 0.04 + 0.055 + 0.037 - 1e-4

    # 起点高而终点低时，越障中段仍须保持在 safe_z 以上，不能斜插穿过障碍物
    ik_high = kin.ik(np.array([0.42, 0.16, 0.255]), target_quat=down_quat)
    assert ik_high.ok
    barrier = FixtureSpec(name="mid_barrier", kind="box", pos=(0.42, 0.0, 0.065), size=(0.11, 0.012, 0.065))
    ctraj_hl = plan_clearance_transport(
        kin,
        ik_high.q,
        np.array([0.42, -0.16, 0.10]),
        down_quat,
        [barrier],
        held_height_m=0.04,
        clearance_margin_m=0.055,
    )
    mid_pts = [pt for pt in ctraj_hl.tcp_path if abs(pt[1]) < 0.05]
    assert mid_pts and all(pt[2] >= 0.25 for pt in mid_pts), f"越障中段高度下坠: {mid_pts}"

    # 4) 当障碍顶高导致所需安全高度 > 0.34 m 时必须抛 PlanningError(code="clearance_exceeded")，不可静默压低
    tall_wall = FixtureSpec(
        name="too_tall_wall",
        kind="box",
        pos=(0.38, 0.0, 0.12),
        size=(0.12, 0.012, 0.12),  # top_z = 0.24 -> required safe_z = 0.372 > 0.34
    )
    with pytest.raises(PlanningError) as exc_tall:
        plan_clearance_transport(
            kin,
            ik_start.q,
            np.array([0.38, -0.14, 0.12]),
            down_quat,
            [tall_wall],
            held_height_m=0.04,
            clearance_margin_m=0.055,
        )
    assert exc_tall.value.code == "clearance_exceeded"
    assert exc_tall.value.detail["required_safe_z_m"] > 0.34

    # 绕 Y 倾斜后顶高超限的工装同样必须被拒绝
    tilted_too_tall = FixtureSpec(
        name="tilted_tall",
        kind="box",
        pos=(0.38, 0.0, 0.12),
        size=(0.13, 0.012, 0.02),  # 未旋转 top=0.14，绕 Y 旋 90° 后 top=0.25 -> required=0.382 > 0.34
        quat=tuple(float(v) for v in euler_xyz_to_quat(0.0, math.radians(90.0), 0.0)),
    )
    with pytest.raises(PlanningError) as exc_rot_tall:
        plan_clearance_transport(
            kin,
            ik_start.q,
            np.array([0.38, -0.14, 0.12]),
            down_quat,
            [tilted_too_tall],
            held_height_m=0.04,
            clearance_margin_m=0.055,
        )
    assert exc_rot_tall.value.code == "clearance_exceeded"


def test_task_evaluator_rejects_invalid_explicit_object_and_zone_selectors() -> None:
    """回归 #7 & #8：显式指定了不存在或拼写错误的物体/区域选择器时，谓词必须失败而非回退到第 0 项。"""
    scene = build_preset("pick_place")
    obj0 = scene.objects[0]
    zone0 = scene.zones[0]
    at_goal = _fake_snap([{
        "id": obj0.object_id,
        "name": obj0.name,
        "kind": obj0.kind,
        "color": obj0.color,
        "pos": [zone0.pos[0], zone0.pos[1], 0.02],
        "quat": [1.0, 0.0, 0.0, 0.0],
    }])
    # 基准合法任务通过
    assert TaskEvaluator.evaluate(at_goal, scene)["satisfied"] is True

    # 显式无效物体名 / object_id / color / kind / target_object 均必须判失败
    bad_object_tasks = [
        {"task_id": "bad_obj_name", "title": "t",
         "predicates": [{"kind": "object_in_zone", "params": {"object": "missing_cube", "zone": "place_zone"}}]},
        {"task_id": "bad_obj_id", "title": "t",
         "predicates": [{"kind": "object_in_zone", "params": {"object_id": "nonexistent_id", "zone": "place_zone"}}]},
        {"task_id": "bad_color", "title": "t",
         "predicates": [{"kind": "object_in_zone", "params": {"color": "blue", "zone": "place_zone"}}]},
        {"task_id": "bad_kind", "title": "t",
         "predicates": [{"kind": "object_in_zone", "params": {"kind": "sphere", "zone": "place_zone"}}]},
        {"task_id": "bad_target_obj", "title": "t", "target_object": "typo_cube", "target_zone": "place_zone",
         "predicates": [{"kind": "object_in_zone", "params": {}}]},
        {"task_id": "bad_lifted", "title": "t",
         "predicates": [{"kind": "object_lifted", "params": {"object": "missing_cube", "min_z": 0.01}}]},
        {"task_id": "bad_pushed", "title": "t",
         "predicates": [{"kind": "object_pushed", "params": {"object": "missing_cube", "zone": "place_zone"}}]},
    ]
    for spec in bad_object_tasks:
        ev = TaskEvaluator.evaluate(at_goal, scene, task_spec=spec)
        assert ev["satisfied"] is False, f"{spec['task_id']} 不应静默回退到 objects[0]"

    # 显式无效区域名 / target_zone 均必须判失败
    bad_zone_tasks = [
        {"task_id": "bad_zone_name", "title": "t",
         "predicates": [{"kind": "object_in_zone", "params": {"object": "red_cube", "zone": "missing_zone"}}]},
        {"task_id": "bad_target_zone", "title": "t", "target_object": "red_cube", "target_zone": "typo_zone",
         "predicates": [{"kind": "object_in_zone", "params": {}}]},
        {"task_id": "bad_pushed_zone", "title": "t",
         "predicates": [{"kind": "object_pushed", "params": {"object": "red_cube", "zone": "missing_zone"}}]},
        {"task_id": "bad_stack_zone", "title": "t",
         "predicates": [{"kind": "stack_height", "params": {"zone": "missing_zone", "count": 2}}]},
    ]
    for spec in bad_zone_tasks:
        ev = TaskEvaluator.evaluate(at_goal, scene, task_spec=spec)
        assert ev["satisfied"] is False, f"{spec['task_id']} 不应静默回退到 zones[0]"

    # 未提供任何选择器时仍允许回退到第 0 个物体和第 0 个区域
    default_spec = {
        "task_id": "implicit_first",
        "title": "默认首项",
        "predicates": [{"kind": "object_in_zone", "params": {}}],
    }
    assert TaskEvaluator.evaluate(at_goal, scene, task_spec=default_spec)["satisfied"] is True


def test_ws_hot_reset_object_randomization_broadcasts_scene_model(tmp_path: Path) -> None:
    """回归 #9：即使目标区未动，随机重置移动物体位置后也必须递增 scene_revision 并广播 scene_model。"""
    db = Database(tmp_path / "task_ws_obj.sqlite3")
    lab = Laboratory(scene_name="pick_place", realtime=False, start_engine=False, db=db)
    app = create_app(lab)
    try:
        with TestClient(app) as client:
            with client.websocket_connect("/ws") as ws:
                hello = ws.receive_json()
                assert hello["type"] == "hello"
                rev0 = int(hello["scene_revision"])

                r_rst = client.post(
                    "/api/task/reset",
                    json={"seed": 42, "randomize": True, "object_jitter_xy": 0.045},
                )
                assert r_rst.status_code == 200, r_rst.text
                expected_opos = r_rst.json()["result"]["scene"]["objects"][0]["pos"]

                sm = None
                for _ in range(40):
                    msg = ws.receive_json()
                    if msg.get("type") == "scene_model":
                        sm = msg
                        break
                assert sm is not None, "随机重置改变物体位置后未收到 WS scene_model 广播"
                assert int(sm["revision"]) > rev0
                assert sm["data"]["scene"]["seed"] == 42
                pushed_opos = sm["data"]["scene"]["objects"][0]["pos"]
                np.testing.assert_allclose(pushed_opos[:2], expected_opos[:2], atol=1e-6)

                # 动态更新 TaskSpec 后同样递增 scene_revision 并推送新 task 元数据
                rev1 = int(sm["revision"])
                r_spec = client.post(
                    "/api/task/spec",
                    json={
                        "task": {
                            "task_id": "custom_ws_task",
                            "title": "WS 任务广播验证",
                            "target_object": "red_cube",
                            "predicates": [{"kind": "object_lifted", "params": {"object": "red_cube", "min_lift_m": 0.04}}],
                        }
                    },
                )
                assert r_spec.status_code == 200, r_spec.text
                sm2 = None
                for _ in range(40):
                    msg = ws.receive_json()
                    if msg.get("type") == "scene_model" and int(msg.get("revision", 0)) > rev1:
                        sm2 = msg
                        break
                assert sm2 is not None, "更新 TaskSpec 后未收到 WS scene_model 广播"
                assert sm2["data"]["scene"]["task"]["task_id"] == "custom_ws_task"
    finally:
        db.close()
