"""鲁棒性回归测试：异常输入不得 500、错误必须是中文、WebSocket 畸形消息不得断连。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api.server import create_app  # noqa: E402
from app.lab import Laboratory  # noqa: E402

CJK = range(0x4E00, 0x9FFF + 1)


def _has_chinese(text: str) -> bool:
    return any(ord(ch) in CJK for ch in str(text))


@pytest.fixture(scope="module")
def client():
    lab = Laboratory(scene_name="pick_place", realtime=True, start_engine=False)
    lab.engine.start()
    app = create_app(lab)
    with TestClient(app) as c:
        yield c
    lab.engine.stop()


def _err_message(r) -> str:
    body = r.json()
    return str(body.get("error", {}).get("message", ""))


@pytest.mark.parametrize("payload", [
    {"q": None},
    {"q": []},
    {"q": [0, 0, 0]},
    {"q": ["a", "b", "c", "d", "e", "f"]},
    {"q": [{"x": 1}] * 6},
])
def test_bad_joint_arrays_are_400_chinese(client, payload):
    r = client.post("/api/robot/joints", json=payload)
    assert r.status_code == 400, r.text
    assert _has_chinese(_err_message(r)), r.text


def test_bad_speed_and_limits(client):
    r = client.post("/api/robot/joints", json={"q": [0, 0.9, 2, 0, 0.24, 0], "speed": "fast"})
    assert r.status_code == 400 and _has_chinese(_err_message(r))
    r = client.post("/api/robot/joints", json={"q": [0, 0.9, 2, 0, 0.24, 0], "speed": -3})
    assert r.status_code == 400 and _has_chinese(_err_message(r))
    r = client.post("/api/robot/joints", json={"q": [0, 0.9, 2, 0, 0.24, 0], "speed": 100})
    assert r.status_code == 400 and _has_chinese(_err_message(r))


def test_bad_joint_index_is_400_not_500(client):
    for idx in (-1, 6, 99):
        r = client.post("/api/robot/joint", json={"index": idx, "value": 0.1})
        assert r.status_code == 400, r.text
        assert _has_chinese(_err_message(r))


def test_bad_pose_params_are_400_chinese(client):
    cases = [
        {"position": [9, 9, 9]},                     # 不可达
        {"position": [0.3, 0, 0.2], "euler": "bad"},
        {"position": [0.3, 0, 0.2], "quat": [0, 0, 0, 0]},
        {"position": [0.3, 0, 0.2], "quat": [1, 2]},
        {"position": [0.3, "x"]},
    ]
    for payload in cases:
        r = client.post("/api/robot/cartesian", json=payload)
        assert r.status_code in (400, 422), r.text
        assert r.status_code != 500
        assert _has_chinese(_err_message(r)), r.text


def test_ik_bad_seed_400(client):
    r = client.post("/api/kinematics/ik", json={"position": [0.35, -0.05, 0.2],
                                                "seed": "abc"})
    assert r.status_code == 400 and _has_chinese(_err_message(r))


def test_unknown_route_and_method_are_chinese_json(client):
    r = client.get("/api/definitely/not/a/route")
    assert r.status_code == 404
    body = r.json()
    assert body["ok"] is False and _has_chinese(body["error"]["message"])
    assert body["error"]["code"] == "not_found"

    r = client.get("/api/robot/joints")  # 只支持 POST
    assert r.status_code == 405
    body = r.json()
    assert body["ok"] is False and _has_chinese(body["error"]["message"])
    assert body["error"]["code"] == "method_not_allowed"


def test_missing_body_is_chinese_400(client):
    r = client.post("/api/robot/joints")
    assert r.status_code in (400, 422)
    assert r.status_code != 500
    assert _has_chinese(_err_message(r)), r.text


def test_scene_bad_objects_400(client):
    for payload in (
        {"op": "add"},
        {"op": "add", "kind": "cube", "color": "rainbow"},
        {"op": "remove", "object_id": "nope"},
        {"op": "move", "object_id": "nope", "pos": [0.3, 0.1, 0.02]},
        {"op": "explode"},
    ):
        r = client.post("/api/scene/object", json=payload)
        expect = {404} if payload.get("op") in ("remove", "move") and payload.get("object_id") == "nope" else {400}
        assert r.status_code in expect, (payload, r.status_code, r.text)
        assert _has_chinese(_err_message(r))


def test_flows_bad_graph_no_500(client):
    for graph in ({"nodes": "x", "edges": []}, {"nodes": [1, 2]}, {"nodes": [], "edges": "x"},
                  [1, 2, 3], "abc"):
        r = client.post("/api/flows", json={"name": "robust_test", "graph": graph})
        assert r.status_code != 500, (graph, r.text)
        if r.status_code == 400:
            assert _has_chinese(_err_message(r))
        r = client.post("/api/flows/to_python", json={"graph": graph})
        assert r.status_code != 500, (graph, r.text)


def test_bad_flow_name_400(client):
    r = client.post("/api/flows", json={"name": "../evil", "graph": {"nodes": [], "edges": []}})
    assert r.status_code == 400 and _has_chinese(_err_message(r))


def test_rl_and_training_bad_inputs_no_500(client):
    cases = [
        ("/api/rl/start", {"task": "fly"}),
        ("/api/rl/start", {"task": "reach", "config": {"total_updates": -1}}),
        ("/api/rl/infer", {"model_id": 999999}),
        ("/api/rl/play", {"model_id": 999999}),
        ("/api/training/start", {"demo_ids": []}),
        ("/api/training/start", {"demo_ids": [999999]}),
        ("/api/benchmarks/run", {"task": "not_a_task"}),
        ("/api/courses/nope/check", {}),
    ]
    for path, payload in cases:
        r = client.post(path, json=payload)
        assert r.status_code != 500, (path, payload, r.text)
        if r.status_code >= 400:
            assert _has_chinese(_err_message(r)), (path, r.text)


def _ws_next(ws, wanted: str, tries: int = 40):
    """跳过周期性的 state 帧，等目标类型的消息。"""
    for _ in range(tries):
        msg = ws.receive_json()
        if msg.get("type") == wanted:
            return msg
    raise AssertionError(f"没有收到类型为 {wanted} 的消息")


def test_ws_malformed_messages_do_not_drop_connection(client):
    with client.websocket_connect("/ws") as ws:
        hello = _ws_next(ws, "hello")
        assert hello["type"] == "hello"
        # 合法 JSON 但不是对象
        ws.send_text(json.dumps([1, 2, 3]))
        assert _ws_next(ws, "error")["type"] == "error"
        ws.send_text(json.dumps("hello"))
        assert _ws_next(ws, "error")["type"] == "error"
        # 非法 JSON
        ws.send_text("not json")
        assert _ws_next(ws, "error")["type"] == "error"
        # 二进制帧（客户端曾用 put_packet）
        ws.send_bytes(json.dumps({"type": "ping", "id": "bin"}).encode())
        pong = _ws_next(ws, "pong")
        assert pong["type"] == "pong" and pong["id"] == "bin"
        # 未知命令：返回中文错误但连接不断
        ws.send_text(json.dumps({"type": "cmd", "id": "u1", "cmd": "nope", "args": {}}))
        resp = _ws_next(ws, "response")
        assert resp["type"] == "response" and resp["ok"] is False
        assert resp["id"] == "u1"
        assert _has_chinese(resp["error"]["message"])
        # 连接仍然可用
        ws.send_text(json.dumps({"type": "ping", "id": "p2"}))
        assert _ws_next(ws, "pong")["id"] == "p2"
