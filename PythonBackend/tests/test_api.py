"""后端 API 端到端测试（真实启动 MuJoCo 与 FastAPI 生命周期）。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api.server import create_app  # noqa: E402
from app.lab import Laboratory  # noqa: E402
from app.simulation.scene import build_preset  # noqa: E402


@pytest.fixture(scope="module")
def client():
    lab = Laboratory(scene_name="pick_place", realtime=True, start_engine=False)
    lab.engine.start()
    app = create_app(lab)
    with TestClient(app) as c:
        yield c
    lab.engine.stop()


def _wait_motion(client, timeout=25.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = client.get("/api/state").json()
        if not st["motion"]["active"]:
            return st
        time.sleep(0.05)
    raise AssertionError("运动超时未结束")


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "running"
    assert body["sim"]["control_hz"] == pytest.approx(100.0)
    assert body["protocol_version"] == "1.0"
    settings = client.get("/api/settings").json()
    assert settings["low_end_mode"] == (settings["state_hz"] == 15.0)
    if settings["low_end_mode"]:
        assert (settings["vision_width"], settings["vision_height"]) == (240, 180)


def test_cors_only_allows_local_origins(client):
    allowed = client.get("/api/health", headers={"Origin": "http://localhost:5500"})
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5500"
    foreign = client.get("/api/health", headers={"Origin": "https://example.com"})
    assert "access-control-allow-origin" not in foreign.headers


def test_state_shape(client):
    st = client.get("/api/state").json()
    assert len(st["joints"]) == 6
    assert [j["name"] for j in st["joints"]] == ["J1", "J2", "J3", "J4", "J5", "J6"]
    assert len(st["tcp"]["pos"]) == 3
    assert len(st["tcp"]["quat"]) == 4
    assert "bodies" in st and len(st["bodies"]) > 5
    assert st["motion"]["kind"] == "idle"


def test_fk(client):
    r = client.post("/api/kinematics/fk", json={})
    assert r.status_code == 200
    res = r.json()["result"]
    assert len(res["pos"]) == 3
    assert len(res["euler"]) == 3
    assert res["manipulability"] >= 0.0


def test_ik_success_and_fk_consistency(client):
    target = [0.34, -0.10, 0.16]
    r = client.post("/api/kinematics/ik", json={"position": target, "euler": [np.pi, 0, 0]})
    assert r.status_code == 200, r.text
    res = r.json()["result"]
    assert res["ok"] is True
    assert res["pos_error_m"] < 0.002
    # 用 FK 复核 IK 解
    r2 = client.post("/api/kinematics/fk", json={"q": res["q"]})
    pos = r2.json()["result"]["pos"]
    assert abs(pos[0] - target[0]) < 0.003
    assert abs(pos[1] - target[1]) < 0.003
    assert abs(pos[2] - target[2]) < 0.003


def test_ik_unreachable_reports_error(client):
    r = client.post("/api/kinematics/ik", json={"position": [1.8, 0.0, 0.6]})
    assert r.status_code == 400
    body = r.json()
    assert body["ok"] is False
    assert body["error"]["code"] == "ik_failed"
    assert "工作空间" in body["error"]["message"] or "未收敛" in body["error"]["message"]
    assert body["error"]["detail"]["reachable"] is False


def test_move_j_executes_and_holds(client):
    q = [0.0, 0.9, 2.0, 0.0, 0.24, 0.0]
    r = client.post("/api/robot/joints", json={"q": q, "speed": 1.5})
    assert r.status_code == 200
    st = _wait_motion(client)
    arrived = [j["pos"] for j in st["joints"]]
    assert np.allclose(arrived, q, atol=0.06), f"实际 {arrived}"


def test_gripper_and_stop(client):
    r = client.post("/api/robot/gripper", json={"action": "close"})
    assert r.status_code == 200
    time.sleep(0.8)
    st = client.get("/api/state").json()
    assert st["gripper"]["opening_m"] < 0.01
    client.post("/api/robot/gripper", json={"action": "open"})
    time.sleep(0.8)
    st = client.get("/api/state").json()
    assert st["gripper"]["opening_m"] > 0.04
    # 运动中停止
    client.post("/api/robot/joints", json={"q": [0.8, 1.0, 1.9, 0.2, 0.3, 0.3], "speed": 2.0})
    time.sleep(0.1)
    r = client.post("/api/robot/stop")
    assert r.status_code == 200
    time.sleep(0.3)
    st = client.get("/api/state").json()
    assert st["motion"]["active"] is False


def test_pause_and_step(client):
    client.post("/api/sim/pause", json={"paused": True})
    st0 = client.get("/api/state").json()
    client.post("/api/sim/step", json={"n": 5})
    st1 = client.get("/api/state").json()
    assert st1["step"] > st0["step"]
    client.post("/api/sim/pause", json={"paused": False})


def test_motion_planning(client):
    r = client.post("/api/plan/joint", json={"q": [0.2, 0.8, 1.8, 0.0, 0.4, 0.0], "speed": 1.0})
    assert r.status_code == 200
    res = r.json()["result"]
    assert res["duration"] > 0.3
    assert res["kind"] == "joint"
    r2 = client.post("/api/plan/cartesian", json={"position": [0.33, 0.0, 0.18], "speed": 0.08})
    assert r2.status_code == 200, r2.text
    assert r2.json()["result"]["kind"] == "cartesian"


def test_plan_execute_runs_same_trajectory(client):
    plan = client.post("/api/plan/joint",
                       json={"q": [0.2, 0.8, 1.8, 0.0, 0.4, 0.0], "speed": 1.0})
    assert plan.status_code == 200, plan.text
    r = client.post("/api/plan/execute", json={})
    assert r.status_code == 200, r.text
    res = r.json()["result"]
    assert res["kind"] == "joint"
    assert res["waypoints"] >= 2
    st = client.get("/api/state").json()
    assert st["motion"]["active"] is True
    assert st["motion"]["kind"] == "joint"
    _wait_motion(client)


def test_cartesian_motion(client):
    client.post("/api/robot/home", json={})
    _wait_motion(client)
    target = [0.32, -0.05, 0.20]
    r = client.post("/api/robot/cartesian", json={"position": target, "speed": 0.12})
    assert r.status_code == 200, r.text
    st = _wait_motion(client)
    tcp = st["tcp"]["pos"]
    err = float(np.linalg.norm(np.array(tcp) - np.array(target)))
    assert err < 0.02, f"末端误差 {err * 1000:.1f} mm"


def test_scene_presets(client):
    r = client.get("/api/scene/presets")
    assert "pick_place" in r.json()
    r = client.post("/api/scene/preset", json={"name": "stacking"})
    assert r.status_code == 200
    scene = r.json()["result"]
    assert len(scene["objects"]) == 3
    client.post("/api/scene/preset", json={"name": "pick_place"})


def test_vision_capture_if_available(client):
    pytest.importorskip("cv2")
    if not Path(__file__).resolve().parents[1].joinpath("app/vision/detector.py").exists():
        pytest.skip("视觉模块尚未就绪")
    r = client.get("/api/vision/capture?camera=top_cam&width=320&height=240&detect=true")
    assert r.status_code == 200, r.text
    res = r.json()["result"]
    assert "rgb_png_b64" in res and len(res["rgb_png_b64"]) > 100
    assert "depth_png_b64" in res
    assert isinstance(res["detections"], list)
    if res["detections"]:
        d = res["detections"][0]
        assert len(d["pos_world"]) == 3
        assert d["depth_m"] > 0


def test_flows_crud_and_run(client):
    graph = {
        "name": "测试流程",
        "nodes": [
            {"id": "s", "type": "start", "x": 0, "y": 0, "params": {}},
            {"id": "w", "type": "wait", "x": 100, "y": 0, "params": {"seconds": 0.1}},
            {"id": "e", "type": "end", "x": 200, "y": 0, "params": {}},
        ],
        "edges": [
            {"id": "e1", "from": "s", "from_port": "out", "to": "w"},
            {"id": "e2", "from": "w", "from_port": "out", "to": "e"},
        ],
    }
    r = client.post("/api/flows", json={"name": "pytest_flow", "graph": graph})
    assert r.status_code == 200
    r = client.get("/api/flows/pytest_flow")
    assert r.status_code == 200
    assert r.json()["json"]["name"] == "测试流程"
    r = client.post("/api/flows/run", json={"name": "pytest_flow"})
    assert r.status_code == 200
    time.sleep(1.2)
    st = client.get("/api/flows/status").json()
    assert st["running"] is False
    assert st["error"] is None, st
    code = client.post("/api/flows/to_python", json={"graph": graph}).json()["result"]["code"]
    assert "robot" in code
    client.delete("/api/flows/pytest_flow")


def test_medals_and_courses(client):
    r = client.get("/api/medals")
    body = r.json()
    assert body["summary"]["total"] == 18
    assert isinstance(body["items"], list)
    r = client.get("/api/courses")
    lessons = r.json()["lessons"]
    assert len(lessons) >= 12
    assert all("passed" in l for l in lessons)
