"""Phase 4 单元测试：DisplayModel v2、Mesh/Texture 内容哈希二进制下载、外部 7-DOF 网格臂热切换、WS scene_model 推送与 subscribe 过滤。"""
from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api.server import create_app  # noqa: E402
from app.data.db import Database  # noqa: E402
from app.lab import Laboratory  # noqa: E402
from app.simulation.display_exporter import (  # noqa: E402
    MESH_BINARY_VERSION,
    MESH_FLAG_NORMALS,
    MESH_FLAG_UV,
    MESH_MAGIC,
)


def _recv_until(ws, target_type: str, *, max_msgs: int = 80) -> dict:
    for _ in range(max_msgs):
        msg = ws.receive_json()
        if msg.get("type") == target_type:
            return msg
    raise AssertionError(f"在 {max_msgs} 条消息内未收到 type={target_type}")


def test_display_model_v2_schema_and_robots_list(tmp_path: Path) -> None:
    db = Database(tmp_path / "p4_schema.sqlite3")
    lab = Laboratory(scene_name="basic", realtime=False, start_engine=False, db=db)
    app = create_app(lab)
    with TestClient(app) as client:
        # 1. 内置 EAI-A6 的 display_model v2 字段完整
        rm = client.get("/api/robot/model").json()
        assert rm["scene_revision"] >= 1
        disp = rm["display"]
        assert disp["schema_version"] == 2
        assert disp["robot_profile"] == "eai_a6"
        assert isinstance(disp["bodies"], list) and len(disp["bodies"]) >= 10
        assert isinstance(disp["cameras"], list) and len(disp["cameras"]) >= 3
        assert isinstance(disp["lights"], list) and len(disp["lights"]) >= 1

        cam_names = {c["name"] for c in disp["cameras"]}
        assert {"wrist_cam", "top_cam", "side_cam"} <= cam_names
        wrist = next(c for c in disp["cameras"] if c["name"] == "wrist_cam")
        assert wrist["body"] == "link6"
        assert len(wrist["pos"]) == 3 and len(wrist["quat"]) == 4
        assert wrist["fovy"] == pytest.approx(52.0)

        # 检查几何 PBR 与视觉/碰撞标志
        link2 = next(b for b in disp["bodies"] if b["name"] == "link2")
        assert link2["role"] == "robot_arm" and link2["static"] is False
        g0 = link2["geoms"][0]
        assert g0["is_visual"] is True and g0["is_collision"] is True
        assert "pbr" in g0 and g0["pbr"]["metallic"] > 0.5

        # 2. /api/robots 发现内置 EAI-A6 与外置 7-DOF 网格臂 eai_a7_mesh
        robots_resp = client.get("/api/robots").json()
        assert robots_resp["current"] == "eai_a6"
        pids = {r["profile_id"] for r in robots_resp["robots"]}
        assert "eai_a6" in pids
        assert "eai_a7_mesh" in pids
    db.close()


def test_external_7dof_mesh_robot_load_and_binary_assets(tmp_path: Path) -> None:
    db = Database(tmp_path / "p4_mesh.sqlite3")
    lab = Laboratory(scene_name="pick_place", realtime=False, start_engine=False, db=db)
    app = create_app(lab)
    with TestClient(app) as client:
        rev0 = client.get("/api/robot/model").json()["scene_revision"]

        # 热切换到 7-DOF 带 OBJ 网格 + 纹理 + 视觉/碰撞分离的机器人
        r_load = client.post("/api/robot/load", json={"profile_id": "eai_a7_mesh"})
        assert r_load.status_code == 200, r_load.text
        rm = r_load.json()["result"]
        assert rm["robot"]["dof"] == 7
        assert rm["scene_revision"] == rev0 + 1

        disp = rm["display"]
        assert disp["schema_version"] == 2
        assert disp["robot_profile"] == "eai_a7_mesh"
        assert len(disp["meshes"]) >= 5, f"应导出 5 个 OBJ 网格，实际={len(disp['meshes'])}"
        assert len(disp["textures"]) >= 1, "应导出至少 1 张纹理"

        # 核对视觉/碰撞分层判定
        l2 = next(b for b in disp["bodies"] if b["name"] == "a7_link2")
        vis_g = next(g for g in l2["geoms"] if g["name"] == "a7_l2_vis")
        col_g = next(g for g in l2["geoms"] if g["name"] == "a7_l2_col")
        assert vis_g["type"] == "mesh" and vis_g["mesh_hash"] in disp["meshes"]
        assert vis_g["is_visual"] is True and vis_g["is_collision"] is False
        assert col_g["is_visual"] is False and col_g["is_collision"] is True

        # 核对 ellipsoid 几何导出
        l1 = next(b for b in disp["bodies"] if b["name"] == "a7_link1")
        cap_g = next(g for g in l1["geoms"] if g["name"] == "a7_l1_cap")
        assert cap_g["type"] == "ellipsoid"

        # 下载并解包二进制 Mesh（验证 EAIM 头、顶点/法线/UV/索引字节长度严格一致）
        mhash, mmeta = next(iter(disp["meshes"].items()))
        r_mesh = client.get(mmeta["url"])
        assert r_mesh.status_code == 200
        assert "immutable" in r_mesh.headers.get("cache-control", "")
        blob = r_mesh.content
        assert blob[:4] == MESH_MAGIC
        ver, flags, v_cnt, i_cnt, _res = struct.unpack("<IIIII", blob[4:24])
        assert ver == MESH_BINARY_VERSION
        assert v_cnt == mmeta["vertex_count"] and v_cnt > 10
        assert i_cnt == mmeta["face_count"] * 3 and i_cnt > 10
        expected_len = 24 + v_cnt * 12
        if flags & MESH_FLAG_NORMALS:
            expected_len += v_cnt * 12
        if flags & MESH_FLAG_UV:
            expected_len += v_cnt * 8
        expected_len += i_cnt * 4
        assert len(blob) == expected_len

        # 验证索引未越界且顶点全有限
        verts = np.frombuffer(blob[24:24 + v_cnt * 12], dtype="<f4").reshape(v_cnt, 3)
        assert np.isfinite(verts).all()
        idxs = np.frombuffer(blob[-i_cnt * 4:], dtype="<i4")
        assert int(idxs.min()) >= 0 and int(idxs.max()) < v_cnt

        # 下载并验证 PNG 纹理
        thash, tmeta = next(iter(disp["textures"].items()))
        r_tex = client.get(tmeta["url"])
        assert r_tex.status_code == 200
        assert r_tex.headers["content-type"].startswith("image/png")
        assert r_tex.content[:8] == b"\x89PNG\r\n\x1a\n"

        # 404 检查
        assert client.get("/api/assets/mesh/nonexistent00").status_code == 404
        assert client.get("/api/assets/texture/nonexistent00").status_code == 404

        # 在 7-DOF 网格机器人上真实跑 FK/IK + 切回内置 6-DOF
        r_fk = client.post("/api/kinematics/fk", json={})
        assert r_fk.status_code == 200 and len(r_fk.json()["result"]["q"]) == 7

        r_back = client.post("/api/robot/load", json={"profile_id": "eai_a6"})
        assert r_back.status_code == 200
        assert r_back.json()["result"]["robot"]["dof"] == 6
    db.close()


def test_ws_scene_model_active_push_and_subscribe_filter(tmp_path: Path) -> None:
    db = Database(tmp_path / "p4_ws.sqlite3")
    lab = Laboratory(scene_name="basic", realtime=False, start_engine=False, db=db)
    app = create_app(lab)
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "hello"
            assert hello.get("protocol_v2") is True
            rev0 = int(hello["scene_revision"])

            # 订阅 dynamic_bodies_only + debug.contacts
            ws.send_text(json.dumps({
                "type": "subscribe",
                "dynamic_bodies_only": True,
                "debug": {"contacts": True, "frames": True, "trajectory": True},
            }))
            ack = _recv_until(ws, "subscribe_ack")
            assert ack["ok"] is True
            assert ack["subscription"]["dynamic_bodies_only"] is True
            assert ack["subscription"]["debug"]["contacts"] is True

            # 触发一步手动推进以收到按订阅过滤后的状态帧
            client.post("/api/sim/step", json={"n": 2})
            st_msg = _recv_until(ws, "state")
            st_data = st_msg["data"]
            assert st_data["scene_revision"] == rev0
            body_names = {b["name"] for b in st_data["bodies"]}
            assert "table" not in body_names and "base" not in body_names
            assert "link1" in body_names
            assert "debug" in st_data and isinstance(st_data["debug"]["contacts"], list)

            # 切换场景预设 -> WS 主动推送 scene_model（无需前端拼接 object_id 猜测）
            r_preset = client.post("/api/scene/preset", json={"name": "stacking"})
            assert r_preset.status_code == 200
            sm = _recv_until(ws, "scene_model")
            assert sm["v"] == "2.0"
            assert sm["revision"] == rev0 + 1
            assert sm["data"]["scene"]["name"] == "stacking"
            assert sm["data"]["display"]["schema_version"] == 2
    db.close()
