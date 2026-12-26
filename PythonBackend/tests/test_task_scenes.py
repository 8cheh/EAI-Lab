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
