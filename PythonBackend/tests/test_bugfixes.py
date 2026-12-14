"""Regression tests for confirmed PythonBackend bug fixes."""
from __future__ import annotations

import asyncio
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api.script_runner import ScriptRunner  # noqa: E402
from app.api.server import WSHub, _err, create_app  # noqa: E402
from app.data.db import Database  # noqa: E402
from app.flows.engine import FlowEngine  # noqa: E402
from app.kinematics.kinematics import Kinematics  # noqa: E402
from app.lab import LabError, Laboratory  # noqa: E402
from app.planning.planning import PlanningError, plan_joint  # noqa: E402
from app.replay.store import ReplayStore  # noqa: E402
from app.simulation.engine import SimulationEngine  # noqa: E402
from app.simulation.scene import SceneSpec, build_preset  # noqa: E402
from app.simulation.simulator import HOME_QPOS, Simulator  # noqa: E402
from app.tasks.curriculum import LESSONS, check_lesson  # noqa: E402


def test_gripper_command_differs_from_measured_opening() -> None:
    sim = Simulator(build_preset("basic"), realtime=False)
    sim.set_gripper_opening(0.01)
    # Before stepping, physical qpos is still open while ctrl target has changed immediately.
    snap = sim.snapshot()
    assert snap["gripper"]["command_m"] == pytest.approx(0.01, abs=1e-4)
    assert snap["gripper"]["opening_m"] > 0.04


def test_scene_from_dict_validates_fields() -> None:
    with pytest.raises(ValueError):
        SceneSpec.from_dict({
            "name": "bad",
            "objects": [{"name": "x", "kind": "pyramid", "color": "red", "pos": [0.4, 0.0, 0.02]}],
        })
    with pytest.raises(ValueError):
        SceneSpec.from_dict({
            "name": "bad",
            "objects": [{"name": "x", "kind": "cube", "color": "cyan", "pos": [0.4, 0.0, 0.02]}],
        })
    with pytest.raises(ValueError):
        SceneSpec.from_dict({
            "name": "bad",
            "objects": [{"name": "x", "kind": "cube", "color": "red", "pos": [float("nan"), 0.0, 0.02]}],
        })
    with pytest.raises(ValueError):
        SceneSpec.from_dict({
            "name": "bad",
            "objects": [{"name": "x", "kind": "cube", "color": "red", "pos": [0.4, 0.0, 0.02], "size": -0.1}],
        })


def test_kinematics_position_only_ik_and_finite_condition() -> None:
    sim = Simulator(build_preset("basic"), realtime=False)
    kin = Kinematics(sim.model)
    target = np.array([0.36, 0.08, 0.22], dtype=np.float64)
    res = kin.ik(target, q_seed=HOME_QPOS, orientation_weight=0.0, use_seeds=False)
    assert res.ok is True, res.message
    assert res.pos_error_m < 1e-3

    fk = kin.fk_full(HOME_QPOS)
    assert np.isfinite(fk["condition"])
    json.dumps(fk, allow_nan=False)


def test_plan_joint_validates_speed_and_checks_per_joint_limits() -> None:
    with pytest.raises(PlanningError):
        plan_joint(HOME_QPOS, HOME_QPOS + 0.1, speed_scale=0.0)
    # Moving only J5/J6 shouldn't falsely trigger J1 limit if within each joint's own cap.
    q1 = HOME_QPOS.copy()
    q1[4] += 0.2
    traj = plan_joint(HOME_QPOS, q1, speed_scale=1.0)
    assert traj.warnings == []


def test_script_runner_single_done_unique_path_and_frozen_elapsed() -> None:
    events: list[dict] = []
    runner = ScriptRunner(on_output=events.append)
    runner.run("import time\ntime.sleep(5.0)", server_url="http://127.0.0.1:8799", timeout_s=10.0)
    st_stop = runner.stop()
    done_events = [e for e in events if e.get("done") is True]
    assert len(done_events) == 1
    assert st_stop["state"] == "stopped"
    t_first = runner.status()["elapsed_s"]
    time.sleep(0.15)
    assert runner.status()["elapsed_s"] == pytest.approx(t_first, abs=1e-6)

    # Rapid second run uses distinct script path and custom timeout message.
    events.clear()
    runner.run("import time\ntime.sleep(2.0)", server_url="http://127.0.0.1:8799", timeout_s=0.25)
    p2 = runner.status()["script_path"]
    assert p2 != st_stop["script_path"]
    deadline = time.time() + 5.0
    while runner.running and time.time() < deadline:
        time.sleep(0.05)
    time.sleep(0.1)
    st_to = runner.status()
    assert st_to["state"] == "timeout"
    assert "0.2" in (st_to["last_error"] or "") or "0.3" in (st_to["last_error"] or "")


def test_engine_paused_skips_sim_step_and_tick_listeners() -> None:
    engine = SimulationEngine(build_preset("basic"), realtime=False, control_hz=100.0, state_hz=50.0)
    ticks: list[int] = []
    engine.add_tick_listener(ticks.append)
    engine.sim.set_paused(True)
    step0 = engine.sim.step_count
    engine.start()
    time.sleep(0.08)
    engine.stop()
    assert engine.sim.step_count == step0
    assert ticks == []


def test_replay_store_frame_count_and_bounds(tmp_path: Path) -> None:
    db = Database(tmp_path / "r.sqlite3")
    store = ReplayStore(db=db, base_dir=tmp_path)
    r1 = store.save("r1", [{"q": [0] * 6, "t": 0.0}, {"type": "step", "q": [0] * 6, "t": 0.1}])
    assert store.frame_count(r1["path"]) == 2
    out = store.read_frames(r1["path"], start=-5, count=0)
    assert out["start"] == 0
    assert out["count"] == 1
    assert db.get_replay(r1["id"]) is not None
    # Verify non-standard JSON lines count too
    with gzip.open(r1["path"], "rt", encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]
    assert len(lines) == 4
    db.close()


def test_flow_validate_duplicate_and_to_python_includes_params() -> None:
    errs = FlowEngine.validate({
        "nodes": [
            {"id": "s", "type": "start"},
            {"id": "s", "type": "detect"},
            {"id": "e", "type": "end"},
        ],
        "edges": [],
    })
    assert any("重复" in e for e in errs)

    code = FlowEngine.to_python({
        "nodes": [
            {"id": "s", "type": "start"},
            {"id": "d", "type": "detect", "params": {"color": "red", "camera": "wrist_cam"}},
            {"id": "c", "type": "condition", "params": {"variable": "detected", "op": "==", "value": True}},
            {"id": "p", "type": "vision_pick", "params": {"color": "red", "camera": "wrist_cam", "approach_h": 0.15}},
            {"id": "e", "type": "end"},
        ],
        "edges": [
            {"from": "s", "from_port": "out", "to": "d"},
            {"from": "d", "from_port": "out", "to": "c"},
            {"from": "c", "from_port": "true", "to": "p"},
            {"from": "p", "from_port": "out", "to": "e"},
        ],
    })
    assert "camera='wrist_cam'" in code
    assert "approach_h=0.15" in code
    assert "_flow_vars" in code


def test_lab_db_training_rl_reject_and_curriculum_fallback(tmp_path: Path) -> None:
    db = Database(tmp_path / "lab.sqlite3")
    lab = Laboratory(scene_name="basic", realtime=False, start_engine=False, db=db)
    try:
        # DB lesson fallback even if live stats are zero
        lesson_id = LESSONS[0]["id"]
        db.set_lesson(lesson_id, True, "历史完成")
        res = check_lesson(lab, lesson_id)
        assert res["passed"] is True
        assert "历史记录" in res["evidence"]

        # Model load rejects RL model kind with explicit LabError code
        rl_id = db.add_model("rl_reach", str(tmp_path / "fake.pt"), kind="rl")
        # Mock _learning_available so CPU/torch check doesn't mask kind check
        lab._learning_available = lambda: True  # type: ignore[method-assign]
        with pytest.raises(LabError) as excinfo:
            lab.model_load(rl_id)
        assert excinfo.value.code == "wrong_model_kind"

        # Training failure finalized via training_status
        run_id = db.start_training({"epochs": 5})
        class _DummyTrainer:
            _run_id = run_id
            def status(self):
                return {"state": "failed", "epoch": 1, "epochs": 5, "curve": [], "message": "boom"}
            def stop(self):
                pass
        lab._trainer = _DummyTrainer()
        st = lab.training_status()
        assert st["state"] == "failed"
        rec = db.get_training_run(run_id)
        assert rec is not None and rec["status"] == "failed"
    finally:
        lab.shutdown()
        db.close()


def test_server_err_bounds_and_ws_args(tmp_path: Path) -> None:
    resp = _err(TypeError("bad arg"))
    assert resp.status_code == 400
    assert json.loads(resp.body)["error"]["code"] == "bad_request"

    # WSHub.broadcast from background thread on none/closed loop does not raise
    hub = WSHub()
    hub.broadcast({"type": "state"})
    loop = asyncio.new_event_loop()
    hub.attach(loop)
    loop.run_until_complete(hub.close_all())
    loop.close()
    hub.loop = loop
    hub._queue = asyncio.Queue()
    hub.broadcast({"type": "state"})

    db = Database(tmp_path / "srv.sqlite3")
    lab = Laboratory(scene_name="basic", realtime=False, start_engine=False, db=db)
    app = create_app(lab)
    with TestClient(app) as client:
        r = client.get("/api/logs?limit=999999")
        assert r.status_code == 200
        with client.websocket_connect("/ws") as ws:
            ws.send_text(json.dumps({"type": "cmd", "id": 7, "cmd": "ping", "args": ["bad"]}))
            reply = ws.receive_json()
            while reply.get("type") != "response":
                reply = ws.receive_json()
            assert reply["ok"] is False
            assert reply["error"]["code"] == "bad_request"
    db.close()


def test_ws_hub_keeps_events_and_coalesces_state() -> None:
    class FakeWS:
        def __init__(self, delay: float = 0.0) -> None:
            self.delay = delay
            self.sent: list[dict] = []

        async def send_text(self, text: str) -> None:
            if self.delay:
                await asyncio.sleep(self.delay)
            self.sent.append(json.loads(text))

        async def close(self) -> None:
            pass

    async def scenario() -> tuple[FakeWS, FakeWS, WSHub]:
        hub = WSHub()
        hub.SEND_TIMEOUT = 0.2
        hub.attach(asyncio.get_running_loop())
        fast, slow = FakeWS(), FakeWS(delay=5)
        hub.clients.update({fast, slow})
        for i in range(200):
            hub._enqueue({"type": "state", "n": i}, True)
        for i in range(100):
            hub._enqueue({"type": "medal", "n": i}, False)
        await asyncio.sleep(0.5)
        await hub.close_all()
        return fast, slow, hub

    fast, slow, hub = asyncio.run(scenario())
    medals = [m["n"] for m in fast.sent if m["type"] == "medal"]
    states = [m for m in fast.sent if m["type"] == "state"]
    assert medals == list(range(100))
    assert [s["n"] for s in states] == [199]
    assert slow not in hub.clients and slow.sent == []



def test_vision_jpeg_and_schema_version(tmp_path: Path) -> None:
    from app.data.db import Database, SCHEMA_VERSION
    db = Database(tmp_path / "ver.sqlite3")
    ver = db._conn.execute("PRAGMA user_version").fetchone()[0]
    assert int(ver) == SCHEMA_VERSION
    db.close()

    db2 = Database(tmp_path / "cap.sqlite3")
    lab = Laboratory(scene_name="basic", realtime=False, start_engine=False, db=db2)
    lab.engine.start()
    try:
        app = create_app(lab)
        with TestClient(app) as client:
            r = client.get("/api/vision/capture", params={
                "detect": "false", "include_depth_image": "false", "image_format": "jpeg"})
            assert r.status_code == 200, r.text
            body = r.json()["result"]
            assert body.get("image_format") == "jpeg"
            assert "rgb_png_b64" in body and len(body["rgb_png_b64"]) > 50
            assert "depth_png_b64" not in body
            r404 = client.post("/api/scene/object", json={"op": "remove", "object_id": "missing"})
            assert r404.status_code == 404
            assert r404.json()["error"]["code"] == "not_found"
    finally:
        lab.engine.stop()
        lab.shutdown()
        db2.close()
