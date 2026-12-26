"""补充验收测试：覆盖此前未专项验证的 API 链路（真实 MuJoCo / 真实子进程 / 真实训练）。

设计约束（与验收任务一致）：
- 不连接 127.0.0.1:8765 上正在运行的后端；使用 FastAPI TestClient 在进程内启动
  独立的应用实例（端口无关），所以不会干扰真实服务。
- 不污染真实科研数据：Laboratory 注入 tmp_path 下的 Database；示教目录、脚本目录、
  模型目录、回放目录都重定向到 tmp_path。只把实测结果 JSON 写到
  ``Data/logs/extra_api_*.json``。
- 不修改 app/ 任何代码：所有隔离都在测试侧完成（模块级路径变量 + db/base_dir 注入）。
- 物理、视觉、训练、脚本执行全部是真实执行，不使用 mock。

运行：
    cd PythonBackend
    .venv\\Scripts\\python.exe -m pytest tests/test_extra_api.py -q
"""
from __future__ import annotations

import importlib.metadata
import json
import platform
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from fastapi.testclient import TestClient  # noqa: E402

import app.api.script_runner as script_runner_module  # noqa: E402
import app.demonstration.recorder as recorder_module  # noqa: E402
from app.api.server import create_app  # noqa: E402
from app.config import ROOT  # noqa: E402
from app.data.db import Database  # noqa: E402
from app.lab import Laboratory  # noqa: E402

CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")


# ---------------------------------------------------------------- 工具
def _get(client: TestClient, url: str, **kwargs: Any):
    return client.get(url, **kwargs)


def _post(client: TestClient, url: str, payload: Any = None):
    return client.post(url, json={} if payload is None else payload)


def _delete(client: TestClient, url: str):
    return client.delete(url)


def _err(r) -> dict[str, Any]:
    body = r.json()
    assert body.get("ok") is False, body
    return body["error"]


def _wait_until(fn, *, timeout: float, interval: float = 0.05, desc: str = "条件"):
    """轮询直到 fn() 返回真值；超时抛 AssertionError（带最后返回值）。"""
    deadline = time.monotonic() + timeout
    last: Any = None
    while time.monotonic() < deadline:
        last = fn()
        if last:
            return last
        time.sleep(interval)
    raise AssertionError(f"等待{desc}超时（{timeout:.0f}s），最后返回值：{last!r}")


def _version(pkg: str) -> str:
    try:
        return importlib.metadata.version(pkg)
    except Exception:
        return "unknown"


def _record(env: SimpleNamespace, key: str, **data: Any) -> None:
    payload = {"ts": time.time(), **data}
    env.results["tests"][key] = payload
    print(f"[extra-api] {key}: {json.dumps(payload, ensure_ascii=False, default=str)}")


def _demos(client: TestClient) -> list[dict[str, Any]]:
    r = _get(client, "/api/demos")
    assert r.status_code == 200, r.text
    return r.json()


def _demo_status(client: TestClient) -> dict[str, Any]:
    r = _get(client, "/api/demos/status")
    assert r.status_code == 200, r.text
    return r.json()


def _ensure_demo(env: SimpleNamespace, task: str = "pytest_training",
                 seconds: float = 2.0) -> dict[str, Any]:
    """没有示教时现场录一条（用于单独运行某个用例 / 上一条被删除）。"""
    demos = _demos(env.client)
    if demos:
        return demos[0]
    r = _post(env.client, "/api/demos/start", {"task": task})
    assert r.status_code == 200, r.text
    time.sleep(seconds)
    r = _post(env.client, "/api/demos/stop", {"success": True})
    assert r.status_code == 200, r.text
    demo = r.json()["result"]
    env.state["training_demo"] = demo
    return demo


# ---------------------------------------------------------------- 会话环境
@pytest.fixture(scope="session")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("extra_api")
    db = Database(tmp / "extra_api.sqlite3")
    demo_dir = tmp / "demonstrations"
    script_dir = tmp / "scripts"
    model_dir = tmp / "models"
    replay_dir = tmp / "runs"
    for d in (demo_dir, script_dir, model_dir, replay_dir):
        d.mkdir(parents=True, exist_ok=True)

    saved_demo_dir = recorder_module.DEMO_DIR
    saved_script_dir = script_runner_module.SCRIPT_DIR
    recorder_module.DEMO_DIR = demo_dir
    script_runner_module.SCRIPT_DIR = script_dir

    lab = Laboratory(scene_name="basic", realtime=True, db=db)
    lab.replays.base_dir = replay_dir
    application = create_app(lab)

    env = SimpleNamespace(
        client=None, lab=lab, db=db, tmp=tmp, demo_dir=demo_dir,
        script_dir=script_dir, model_dir=model_dir, replay_dir=replay_dir,
        results={
            "environment": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "processor": platform.processor(),
                "mujoco": _version("mujoco"),
                "fastapi": _version("fastapi"),
                "starlette": _version("starlette"),
                "pytest": _version("pytest"),
                "torch": _version("torch"),
                "opencv": _version("opencv-python"),
                "numpy": _version("numpy"),
                "httpx": _version("httpx"),
                "backend_root": str(BACKEND_ROOT),
                "data_isolated_db": str(db.path),
                "demo_dir": str(demo_dir),
                "server_port_used": None,
                "approach": "FastAPI TestClient（进程内 ASGI，端口无关；未连接 8765）",
            },
            "tests": {},
        },
        state={},
    )

    try:
        with TestClient(application) as client:
            env.client = client
            health = _get(client, "/api/health")
            assert health.status_code == 200, health.text
            env.results["environment"]["health"] = health.json()
            yield env
    finally:
        recorder_module.DEMO_DIR = saved_demo_dir
        script_runner_module.SCRIPT_DIR = saved_script_dir
        try:
            env.results["test_database"] = {
                "demos": len(env.db.list_demonstrations(limit=1000)),
                "training_runs": len(env.db.list_training_runs(limit=1000)),
                "models": len(env.db.list_models(limit=1000)),
                "replays": len(env.db.list_replays(limit=1000)),
                "benchmarks": len(env.db.list_benchmarks(limit=1000)),
                "flows": len(env.db.list_flows()),
            }
        except Exception as exc:  # pragma: no cover
            env.results["test_database"] = {"error": str(exc)}
        try:
            db.close()
        except Exception:
            pass
        # 结果落盘：只写允许的 Data/logs/extra_api_*.json
        log_dir = Path(ROOT) / "Data" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        out = log_dir / f"extra_api_{time.strftime('%Y%m%d_%H%M%S')}.json"
        out.write_text(json.dumps(env.results, ensure_ascii=False, indent=2, default=str),
                       encoding="utf-8")
        env.results["_written_to"] = str(out)
        print(f"[extra-api] 结果已写入 {out}")


# ================================================================ 1. 视觉伺服
def test_vision_servo(env: SimpleNamespace):
    """POST /api/vision/servo：真实 RGB-D 识别 + 真实笛卡尔微调。"""
    client = env.client
    r = _post(client, "/api/scene/preset", {"name": "vision"})
    assert r.status_code == 200, r.text
    assert len(r.json()["result"]["objects"]) == 6

    # 宽松容差：第一轮就应判定收敛，history 只有 1 条（验证收敛分支）。
    t0 = time.monotonic()
    loose = _post(client, "/api/vision/servo",
                  {"color": "red", "shape": "cube", "iterations": 3, "tolerance": 2.0})
    loose_elapsed = time.monotonic() - t0
    assert loose.status_code == 200, loose.text
    loose_res = loose.json()["result"]
    assert loose_res["converged"] is True, loose_res
    assert len(loose_res["history"]) == 1, loose_res
    assert loose_res["history"][0]["iteration"] == 0
    assert loose_res["final_error_m"] <= 2.0
    assert len(loose_res["history"][0]["target"]) == 3
    assert len(loose_res["history"][0]["tcp"]) == 3

    # 任务指定的参数：3 轮、容差 1 cm。
    t1 = time.monotonic()
    r = _post(client, "/api/vision/servo",
              {"color": "red", "shape": "cube", "iterations": 3, "tolerance": 0.01})
    elapsed = time.monotonic() - t1
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is True
    res = body["result"]
    assert isinstance(res["converged"], bool)
    history = res["history"]
    assert len(history) >= 1, res
    assert isinstance(res["final_error_m"], (int, float)) and not isinstance(res["final_error_m"], bool)
    assert res["final_error_m"] == history[-1]["error_m"]

    for i, item in enumerate(history):
        assert item["iteration"] == i, history
        assert isinstance(item["error_m"], float) and item["error_m"] >= 0.0
        assert len(item["target"]) == 3 and all(isinstance(v, (int, float)) for v in item["target"])
        assert len(item["tcp"]) == 3 and all(isinstance(v, (int, float)) for v in item["tcp"])

    for prev, nxt in zip(history, history[1:]):
        # 只有未收敛的轮次才会继续迭代；因此每轮误差必须严格下降。
        assert prev["error_m"] > 0.01, history
        assert nxt["error_m"] < prev["error_m"], history

    if history[-1]["error_m"] <= 0.01:
        assert res["converged"] is True
    else:
        assert res["converged"] is False

    _record(env, "vision_servo",
            loose_converged=loose_res["converged"], loose_history=len(loose_res["history"]),
            loose_final_error_m=loose_res["final_error_m"], loose_elapsed_s=round(loose_elapsed, 3),
            iterations_requested=3, history=len(history),
            converged=res["converged"], final_error_m=res["final_error_m"],
            errors_m=[round(item["error_m"], 6) for item in history],
            elapsed_s=round(elapsed, 3))


# ================================================================ 2. 场景物体 CRUD
def test_scene_object_crud_and_presets(env: SimpleNamespace):
    client = env.client
    r = _post(client, "/api/scene/preset", {"name": "basic"})
    assert r.status_code == 200, r.text
    base = r.json()["result"]
    assert len(base["objects"]) == 4
    n0 = len(base["objects"])

    # add
    r = _post(client, "/api/scene/object",
              {"op": "add", "kind": "sphere", "color": "purple", "x": 0.33, "y": 0.21})
    assert r.status_code == 200, r.text
    scene = r.json()["result"]
    assert len(scene["objects"]) == n0 + 1
    added = [o for o in scene["objects"] if o["kind"] == "sphere" and o["color"] == "purple"]
    assert len(added) == 1, scene["objects"]
    added = added[0]
    oid = added["object_id"]
    assert added["pos"] == pytest.approx([0.33, 0.21, 0.02], abs=1e-9)
    assert added["color_zh"] == "紫色" and added["kind_zh"] == "球体"

    got = _get(client, "/api/scene").json()
    assert len(got["objects"]) == n0 + 1
    assert any(o["object_id"] == oid for o in got["objects"])

    # move
    r = _post(client, "/api/scene/object",
              {"op": "move", "object_id": oid, "pos": [0.36, 0.24, 0.02]})
    assert r.status_code == 200, r.text
    moved_scene = r.json()["result"]
    moved = next(o for o in moved_scene["objects"] if o["object_id"] == oid)
    assert moved["pos"] == pytest.approx([0.36, 0.24, 0.02], abs=1e-9)
    got = _get(client, "/api/scene").json()
    got_moved = next(o for o in got["objects"] if o["object_id"] == oid)
    assert got_moved["pos"] == pytest.approx([0.36, 0.24, 0.02], abs=1e-9)

    # remove
    r = _post(client, "/api/scene/object", {"op": "remove", "object_id": oid})
    assert r.status_code == 200, r.text
    assert len(r.json()["result"]["objects"]) == n0
    assert all(o["object_id"] != oid for o in _get(client, "/api/scene").json()["objects"])

    # 非法 kind / color / op → 400 中文错误
    r = _post(client, "/api/scene/object", {"op": "add", "kind": "banana", "color": "red"})
    assert r.status_code == 400, r.text
    err = _err(r)
    assert err["code"] == "bad_object"
    assert "未知物体类型" in err["message"] and CHINESE_RE.search(err["message"]), err

    r = _post(client, "/api/scene/object", {"op": "add", "kind": "cube", "color": "pink"})
    assert r.status_code == 400, r.text
    err = _err(r)
    assert err["code"] == "bad_object"
    assert "未知颜色" in err["message"] and CHINESE_RE.search(err["message"]), err

    r = _post(client, "/api/scene/object", {"op": "explode"})
    assert r.status_code == 400, r.text
    err = _err(r)
    assert err["code"] == "bad_argument" and "未知操作" in err["message"], err

    # 不存在的 object_id 删除 → 404 not_found
    r = _post(client, "/api/scene/object", {"op": "remove", "object_id": "no-such-id"})
    assert r.status_code == 404, r.text
    err = _err(r)
    assert err["code"] == "not_found" and CHINESE_RE.search(err["message"]), err

    # preset 切换后的物体数量（random_7 是"随机种子 7"，固定 5 个物体）
    expected = {"vision": 6, "pick_place": 1, "stacking": 3, "random_7": 5, "basic": 4}
    counts: dict[str, int] = {}
    for name, count in expected.items():
        r = _post(client, "/api/scene/preset", {"name": name})
        assert r.status_code == 200, (name, r.text)
        n = len(r.json()["result"]["objects"])
        counts[name] = n
        assert n == count, (name, n, count)
        assert len(_get(client, "/api/scene").json()["objects"]) == count

    r = _post(client, "/api/scene/preset", {"name": "ghost"})
    assert r.status_code == 400, r.text
    err = _err(r)
    assert err["code"] == "unknown_preset" and CHINESE_RE.search(err["message"]), err

    _record(env, "scene_object_crud", base_count=n0, after_add=n0 + 1,
            moved_pos=[0.36, 0.24, 0.02], after_remove=n0,
            invalid_kind_http=400, invalid_kind_code="bad_object",
            invalid_color_http=400, invalid_color_code="bad_object",
            preset_counts=counts)


# ================================================================ 3. 示教控制
def test_teaching_record_pause_resume_cancel_delete(env: SimpleNamespace):
    client = env.client
    n0 = len(_demos(client))
    files0 = {p.name for p in env.demo_dir.glob("*.jsonl.gz")}

    # start
    r = _post(client, "/api/demos/start", {"task": "pytest_teaching"})
    assert r.status_code == 200, r.text
    st = r.json()["result"]
    assert st["recording"] is True and st["paused"] is False
    assert st["frames"] == 0

    _wait_until(lambda: _demo_status(client)["frames"] >= 20, timeout=5.0,
                desc="示教采集到 20 帧")
    # pause 后等待 1 秒，帧数必须完全不变
    r = _post(client, "/api/demos/pause")
    assert r.status_code == 200, r.text
    assert r.json()["result"]["paused"] is True
    f_pause = _demo_status(client)["frames"]
    time.sleep(1.0)
    f_pause2 = _demo_status(client)["frames"]
    assert f_pause2 == f_pause, (f_pause, f_pause2)

    # resume 后帧数继续增长
    r = _post(client, "/api/demos/resume")
    assert r.status_code == 200, r.text
    assert r.json()["result"]["paused"] is False
    _wait_until(lambda: _demo_status(client)["frames"] > f_pause2, timeout=5.0,
                desc="继续录制后帧数增长")
    time.sleep(0.8)
    f_resume = _demo_status(client)["frames"]
    assert f_resume > f_pause2, (f_pause2, f_resume)

    # stop → 落盘 + DB +1
    r = _post(client, "/api/demos/stop", {"success": True})
    assert r.status_code == 200, r.text
    demo = r.json()["result"]
    assert demo["n_frames"] > 0
    assert demo["duration_s"] > 0
    assert demo["success"] is True
    path = Path(demo["path"])
    assert path.exists() and path.stat().st_size > 0
    assert path.parent == env.demo_dir
    assert demo["n_frames"] >= f_resume
    demo_id = demo["id"]
    assert isinstance(demo_id, int)

    demos = _demos(client)
    assert len(demos) == n0 + 1
    listing = next(d for d in demos if d["id"] == demo_id)
    assert listing["n_frames"] == demo["n_frames"]
    assert listing["file_path"] == demo["path"]

    st = _demo_status(client)
    assert st["recording"] is False
    assert st["last_path"] == demo["path"]

    # DELETE → 列表 -1、文件删除
    r = _delete(client, f"/api/demos/{demo_id}")
    assert r.status_code == 200, r.text
    assert r.json()["result"]["deleted"] == demo_id
    assert len(_demos(client)) == n0
    assert not path.exists()

    # cancel：不落盘、不新增 DB 记录
    r = _post(client, "/api/demos/start", {"task": "pytest_cancel"})
    assert r.status_code == 200, r.text
    _wait_until(lambda: _demo_status(client)["frames"] >= 10, timeout=5.0,
                desc="取消前采集到 10 帧")
    r = _post(client, "/api/demos/cancel")
    assert r.status_code == 200, r.text
    st = _demo_status(client)
    assert st["recording"] is False and st["paused"] is False
    time.sleep(0.5)
    assert len(_demos(client)) == n0
    files_after_cancel = {p.name for p in env.demo_dir.glob("*.jsonl.gz")}
    assert files_after_cancel == files0, (files0, files_after_cancel)

    # 为后续训练/回放保留一条真实示教
    r = _post(client, "/api/demos/start", {"task": "pytest_training"})
    assert r.status_code == 200, r.text
    time.sleep(2.2)
    r = _post(client, "/api/demos/stop", {"success": True})
    assert r.status_code == 200, r.text
    train_demo = r.json()["result"]
    assert train_demo["n_frames"] >= 100, train_demo
    assert Path(train_demo["path"]).exists()
    env.state["training_demo"] = train_demo
    assert len(_demos(client)) == n0 + 1

    _record(env, "teaching",
            paused_frames=f_pause, paused_after_1s=f_pause2,
            resumed_frames=f_resume,
            stopped_frames=demo["n_frames"], stopped_duration_s=round(demo["duration_s"], 3),
            training_demo_file_size=Path(train_demo["path"]).stat().st_size,
            deleted_demo_id=demo_id, deleted_file_removed=not path.exists(),
            cancel_recording=False, cancel_db_delta=0,
            training_demo_id=train_demo["id"], training_demo_frames=train_demo["n_frames"],
            training_demo_duration_s=round(train_demo["duration_s"], 3))


# ================================================================ 4. Python 脚本执行
def test_ide_run_stop_and_failure(env: SimpleNamespace):
    client = env.client

    def status() -> dict[str, Any]:
        r = _get(client, "/api/ide/status")
        assert r.status_code == 200, r.text
        return r.json()

    def wait_done(timeout: float = 60.0) -> dict[str, Any]:
        return _wait_until(
            lambda: (lambda s: s if s["state"] in ("done", "failed", "stopped", "timeout") else None)(status()),
            timeout=timeout, desc="脚本结束")

    # 正常脚本
    t0 = time.monotonic()
    r = _post(client, "/api/ide/run", {"code": "print('hello')"})
    assert r.status_code == 200, r.text
    res = r.json()["result"]
    assert res["state"] in ("running", "done")
    st = wait_done()
    hello_elapsed = time.monotonic() - t0
    assert st["state"] == "done", st
    assert st["exit_code"] == 0, st
    assert st["running"] is False
    script_path = Path(st["script_path"])
    assert script_path.exists() and script_path.parent == env.script_dir
    assert script_path.read_text(encoding="utf-8") == "print('hello')"

    # 无限循环 → stop
    r = _post(client, "/api/ide/run", {"code": "while True:\n    pass\n"})
    assert r.status_code == 200, r.text
    assert r.json()["result"]["state"] in ("running", "done")
    time.sleep(0.5)
    running = status()
    assert running["running"] is True, running
    t1 = time.monotonic()
    r = _post(client, "/api/ide/stop")
    assert r.status_code == 200, r.text
    stopped_elapsed = time.monotonic() - t1
    stop_call = r.json()["result"]
    # stop() 会立刻返回 {state:"stopped", exit_code:None}；进程回收由 _pump 线程完成，
    # 必须等到 exit_code 被填上，才能判断真实终态（这里也暴露了一个竞态，见报告）。
    st_stopped = _wait_until(
        lambda: (lambda s: s if s["exit_code"] is not None else None)(status()),
        timeout=20.0, interval=0.05, desc="停止后进程被回收")
    stop_settle = time.monotonic() - t1
    final_stop = status()
    assert final_stop["running"] is False
    assert st_stopped["exit_code"] != 0, st_stopped
    # 现状：stop() 先把 state 置为 stopped，但 _pump 线程随后会按退出码覆盖为 failed；
    # 两种都表示"进程已被终止"，具体差异记录在报告中（见 Docs/Extra_Verification.md）。
    assert st_stopped["state"] in ("stopped", "failed"), st_stopped

    # 运行期异常脚本
    r = _post(client, "/api/ide/run", {"code": "raise RuntimeError('boom')"})
    assert r.status_code == 200, r.text
    st_failed = wait_done(timeout=60.0)
    assert st_failed["state"] == "failed", st_failed
    assert st_failed["exit_code"] not in (None, 0), st_failed
    assert st_failed["last_error"] and "脚本退出码" in st_failed["last_error"], st_failed

    # 空脚本 → 400 中文错误
    r = _post(client, "/api/ide/run", {"code": "   "})
    assert r.status_code == 400, r.text
    err = _err(r)
    assert err["code"] == "bad_argument" and "脚本内容为空" in err["message"], err

    _record(env, "ide",
            hello_state=st["state"], hello_exit_code=st["exit_code"],
            hello_elapsed_s=round(hello_elapsed, 3),
            infinite_running_before_stop=True,
            stop_call_state=stop_call["state"], stop_call_exit_code=stop_call["exit_code"],
            stop_state=final_stop["state"], stop_exit_code=final_stop["exit_code"],
            stop_last_error=final_stop["last_error"],
            stop_return_elapsed_s=round(stopped_elapsed, 3),
            stop_settle_elapsed_s=round(stop_settle, 3),
            failure_state=st_failed["state"], failure_exit_code=st_failed["exit_code"],
            failure_last_error=st_failed["last_error"],
            empty_code_http=400, empty_code=err["code"])


# ================================================================ 5. 训练停止 / commit
def _training_status(client: TestClient) -> dict[str, Any]:
    r = _get(client, "/api/training/status")
    assert r.status_code == 200, r.text
    return r.json()


def _training_stop_payload(env: SimpleNamespace, demo_id: int, epochs: int = 200) -> dict[str, Any]:
    return {
        "demo_ids": [demo_id],
        "config": {
            "epochs": epochs,
            "batch_size": 16,
            "lr": 0.001,
            "val_ratio": 0.2,
            "hidden": [256, 256],
            "seed": 0,
            "obs_mode": "proprio",
            "action_mode": "raw",
            "model_dir": str(env.model_dir / "stopped"),
        },
    }


def _wait_training_settled(client: TestClient, timeout: float = 90.0) -> dict[str, Any]:
    return _wait_until(
        lambda: (lambda s: s if s["state"] != "running" else None)(_training_status(client)),
        timeout=timeout, interval=0.05, desc="训练离开 running 状态")


def test_training_stop_and_commit_no_model(env: SimpleNamespace):
    client = env.client
    demo = _ensure_demo(env)
    demo_id = demo["id"]

    # --- 正常的中断：start → 1 s → stop → stopped
    r = _post(client, "/api/training/start", _training_stop_payload(env, demo_id))
    assert r.status_code == 200, r.text
    started = r.json()["result"]
    assert started["run_id"] > 0
    assert started["config"]["epochs"] == 200
    time.sleep(1.0)
    mid = _training_status(client)
    assert mid["state"] == "running", mid
    assert 0 <= mid["epoch"] < 200

    t0 = time.monotonic()
    r = _post(client, "/api/training/stop")
    assert r.status_code == 200, r.text
    stop_elapsed = time.monotonic() - t0
    stopped = _wait_training_settled(client)
    settle_elapsed = time.monotonic() - t0
    assert stopped["state"] == "stopped", stopped
    assert stopped["epoch"] < 200, stopped
    assert stopped["elapsed_s"] > 0
    partial_model = stopped.get("model_path")

    # 训练停止后 DB 里的 training_runs 是否同步？observation（见报告缺陷）
    runs = _get(client, "/api/training/runs").json()
    run_row = next((row for row in runs if row["id"] == started["run_id"]), None)
    assert run_row is not None, runs
    db_status_after_stop = run_row["status"]

    # --- stopped 且没有模型 → commit 必须 400 no_model（而不是 500）
    # 立即 stop（在第一个 epoch 完成之前），确保 BCTrainer 没有产出权重。
    r = _post(client, "/api/training/start", _training_stop_payload(env, demo_id))
    assert r.status_code == 200, r.text
    no_model_run = r.json()["result"]["run_id"]
    r = _post(client, "/api/training/stop")
    assert r.status_code == 200, r.text
    settled = _wait_training_settled(client)
    assert settled["state"] == "stopped", settled
    assert settled["model_path"] is None, settled

    r = _post(client, "/api/training/commit")
    assert r.status_code == 400, r.text
    err = _err(r)
    assert err["code"] == "no_model", err
    assert CHINESE_RE.search(err["message"]) and "未产出模型" in err["message"], err

    # 无模型的停止同样不会更新 DB 行（observation）
    runs = _get(client, "/api/training/runs").json()
    no_model_row = next((row for row in runs if row["id"] == no_model_run), None)
    assert no_model_row is not None
    db_status_no_model = no_model_row["status"]

    _record(env, "training_stop",
            demo_id=demo_id, mid_state=mid["state"], mid_epoch=mid["epoch"],
            stop_state=stopped["state"], stop_epoch=stopped["epoch"],
            stop_elapsed_s=round(stop_elapsed, 3), settle_elapsed_s=round(settle_elapsed, 3),
            partial_model_path=partial_model,
            partial_model_saved=partial_model is not None,
            db_run_status_after_stop=db_status_after_stop,
            no_model_run_state=settled["state"], no_model_path=settled["model_path"],
            commit_http=400, commit_code=err["code"], commit_message=err["message"],
            db_run_status_no_model=db_status_no_model)


# ================================================================ 6. 回放分页
def _wait_training_done(client: TestClient, timeout: float = 180.0) -> dict[str, Any]:
    return _wait_until(
        lambda: (lambda s: s if s["state"] in ("done", "failed", "stopped") else None)(_training_status(client)),
        timeout=timeout, interval=0.1, desc="训练完成")


def _check_replay_frame(frame: dict[str, Any]) -> None:
    for key in ("t", "q", "qd", "tcp", "gripper", "action_q", "action_gripper",
                "objects", "bodies", "obs", "model_action"):
        assert key in frame, (key, sorted(frame))
    assert len(frame["q"]) == 6
    assert len(frame["qd"]) == 6
    assert len(frame["tcp"]) == 3 and len(frame["tcp"]["quat"]) == 4 and len(frame["tcp"]["euler"]) == 3
    assert isinstance(frame["gripper"], (int, float))
    assert len(frame["action_q"]) == 6
    assert isinstance(frame["action_gripper"], (int, float))
    assert isinstance(frame["objects"], list)
    assert isinstance(frame["bodies"], list) and len(frame["bodies"]) > 0
    assert len(frame["obs"]) == 13
    assert len(frame["model_action"]) == 7


def test_replay_pagination(env: SimpleNamespace):
    client = env.client
    replays = _get(client, "/api/replays").json()
    target = next((r for r in replays if int(r.get("n_frames") or 0) >= 20), None)
    generated = False
    train_info: dict[str, Any] = {}

    if target is None:
        demo = _ensure_demo(env)
        r = _post(client, "/api/training/start", {
            "demo_ids": [demo["id"]],
            "config": {
                "epochs": 2, "batch_size": 32, "lr": 0.001, "val_ratio": 0.25,
                "hidden": [64, 64], "seed": 0, "model_dir": str(env.model_dir / "replay"),
                "obs_mode": "proprio", "action_mode": "raw",
            },
        })
        assert r.status_code == 200, r.text
        run_id = r.json()["result"]["run_id"]
        st = _wait_training_done(client)
        assert st["state"] == "done", st
        assert st["model_path"], st
        r = _post(client, "/api/training/commit")
        assert r.status_code == 200, r.text
        commit = r.json()["result"]
        assert commit["saved"] is True and commit["model_id"] > 0, commit

        t0 = time.monotonic()
        r = _post(client, f"/api/models/{commit['model_id']}/infer",
                  {"steps": 30, "hz": 20.0, "record": True})
        infer_elapsed = time.monotonic() - t0
        assert r.status_code == 200, r.text
        infer = r.json()["result"]
        assert infer["steps"] == 30, infer
        assert infer["replay"] is not None, infer
        assert infer["replay"]["n_frames"] == 30
        assert infer["sim_duration_s"] > 0
        target = infer["replay"]
        target = next(r for r in _get(client, "/api/replays").json() if r["id"] == target["id"])
        generated = True
        train_info = {"run_id": run_id, "model_id": commit["model_id"],
                      "infer_elapsed_s": round(infer_elapsed, 3),
                      "infer_success": infer["success"],
                      "sim_duration_s": infer["sim_duration_s"]}

    rid = target["id"]
    n_frames = int(target["n_frames"])
    assert n_frames >= 20, target

    p1 = _get(client, f"/api/replays/{rid}/frames", params={"start": 0, "count": 10})
    assert p1.status_code == 200, p1.text
    res1 = p1.json()["result"]
    assert res1["total"] == n_frames, res1
    assert res1["start"] == 0
    assert len(res1["frames"]) == 10
    assert res1["header"]["n_hint"] == n_frames, res1["header"]
    for frame in res1["frames"]:
        _check_replay_frame(frame)

    p2 = _get(client, f"/api/replays/{rid}/frames", params={"start": 10, "count": 10})
    assert p2.status_code == 200, p2.text
    res2 = p2.json()["result"]
    assert res2["total"] == n_frames
    assert res2["start"] == 10
    assert len(res2["frames"]) == 10
    for frame in res2["frames"]:
        _check_replay_frame(frame)

    t1 = [round(float(f["t"]), 5) for f in res1["frames"]]
    t2 = [round(float(f["t"]), 5) for f in res2["frames"]]
    assert not (set(t1) & set(t2)), (t1, t2)
    assert t2[0] > t1[-1], (t1, t2)
    assert t1 == sorted(t1) and t2 == sorted(t2)

    # 越界页：空帧但 total 不变
    p3 = _get(client, f"/api/replays/{rid}/frames",
              params={"start": n_frames, "count": 10})
    assert p3.status_code == 200, p3.text
    res3 = p3.json()["result"]
    assert res3["frames"] == [] and res3["total"] == n_frames

    _record(env, "replay_pagination", generated=generated, replay_id=rid,
            n_frames=n_frames, total_p1=res1["total"], page1=len(res1["frames"]),
            page2=len(res2["frames"]), page1_t=t1, page2_t=t2,
            overlap=len(set(t1) & set(t2)), beyond_end=len(res3["frames"]),
            fields_checked=True, **train_info)


# ================================================================ 7. 节点流程
def _loop_flow(name: str = "pytest_loop") -> dict[str, Any]:
    return {
        "name": name,
        "nodes": [
            {"id": "s", "type": "start", "x": 0, "y": 0, "params": {}},
            {"id": "lp", "type": "loop", "x": 120, "y": 0, "params": {"count": 2}},
            {"id": "wb", "type": "wait", "x": 240, "y": 0, "params": {"seconds": 0.15}},
            {"id": "wd", "type": "wait", "x": 360, "y": 0, "params": {"seconds": 0.05}},
            {"id": "e", "type": "end", "x": 480, "y": 0, "params": {}},
        ],
        "edges": [
            {"id": "e1", "from": "s", "from_port": "out", "to": "lp"},
            {"id": "e2", "from": "lp", "from_port": "body", "to": "wb"},
            {"id": "e3", "from": "wb", "from_port": "out", "to": "lp"},
            {"id": "e4", "from": "lp", "from_port": "done", "to": "wd"},
            {"id": "e5", "from": "wd", "from_port": "out", "to": "e"},
        ],
    }


def _unreachable_flow() -> dict[str, Any]:
    return {
        "name": "pytest_unreachable",
        "nodes": [
            {"id": "s", "type": "start", "x": 0, "y": 0, "params": {}},
            {"id": "cm", "type": "cartesian_move", "x": 120, "y": 0,
             "params": {"position": [2.0, 0.0, 0.5], "speed": 0.1}},
            {"id": "e", "type": "end", "x": 240, "y": 0, "params": {}},
        ],
        "edges": [
            {"id": "e1", "from": "s", "from_port": "out", "to": "cm"},
            {"id": "e2", "from": "cm", "from_port": "out", "to": "e"},
        ],
    }


def _wait_flow_settled(client: TestClient, timeout: float = 60.0) -> dict[str, Any]:
    return _wait_until(
        lambda: (lambda s: s if not s["running"] else None)(_get(client, "/api/flows/status").json()),
        timeout=timeout, interval=0.1, desc="流程结束")


def test_flow_save_run_delete_and_unreachable(env: SimpleNamespace):
    client = env.client
    name = "pytest_loop"
    graph = _loop_flow(name)

    r = _post(client, "/api/flows", {"name": name, "graph": graph})
    assert r.status_code == 200, r.text
    saved = r.json()["result"]
    assert saved["name"] == name and saved["errors"] == [], saved
    flow_id = saved["id"]

    r = _get(client, f"/api/flows/{name}")
    assert r.status_code == 200, r.text
    record = r.json()
    assert record["name"] == name and record["json"] == graph, record
    listing = _get(client, "/api/flows").json()
    assert any(f["name"] == name and f["id"] == flow_id for f in listing), listing

    # 按名字运行：loop(count=2) 的 wait 节点执行 2 次
    t0 = time.monotonic()
    r = _post(client, "/api/flows/run", {"name": name})
    assert r.status_code == 200, r.text
    assert r.json()["result"]["running"] is True
    st = _wait_flow_settled(client)
    run_elapsed = time.monotonic() - t0
    assert st["running"] is False
    assert st["error"] is None, st
    assert st["executed"].count("wb") == 2, st["executed"]
    assert st["executed"].count("lp") == 3, st["executed"]
    assert st["executed"].count("wd") == 1, st["executed"]

    # 不可达 cartesian_move：必须失败且 error 含中文
    r = _post(client, "/api/flows/run", {"graph": _unreachable_flow()})
    assert r.status_code == 200, r.text
    bad = _wait_flow_settled(client)
    assert bad["running"] is False
    assert bad["error"] is not None
    assert CHINESE_RE.search(bad["error"]), bad["error"]
    assert "IK" in bad["error"] or "笛卡尔" in bad["error"], bad["error"]

    # DELETE 后 GET 报错（404 + not_found）
    r = _delete(client, f"/api/flows/{name}")
    assert r.status_code == 200, r.text
    assert r.json()["result"]["deleted"] is True
    r = _get(client, f"/api/flows/{name}")
    assert r.status_code in (400, 404), r.text
    err = _err(r)
    assert err["code"] == "not_found" and CHINESE_RE.search(err["message"]), err
    assert all(f["name"] != name for f in _get(client, "/api/flows").json())

    _record(env, "flow",
            saved_errors=saved["errors"], get_matches=True,
            executed=st["executed"], wait_body_count=st["executed"].count("wb"),
            loop_count=st["executed"].count("lp"), run_elapsed_s=round(run_elapsed, 3),
            unreachable_error=bad["error"],
            delete_get_http=r.status_code, delete_get_code=err["code"])


# ================================================================ 8. WebSocket
def test_websocket_hello_state_ping_and_command(env: SimpleNamespace):
    client = env.client
    hello: dict[str, Any] | None = None
    initial_state: dict[str, Any] | None = None
    with client.websocket_connect("/ws") as ws:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and (hello is None or initial_state is None):
            msg = ws.receive_json()
            if msg.get("type") == "hello":
                hello = msg
            elif msg.get("type") == "state" and initial_state is None:
                initial_state = msg
        assert hello is not None, "未收到 hello"
        assert initial_state is not None, "未收到 state"
        assert hello["v"] == "1.0"
        assert "robot" in hello["robot"] and "display" in hello["robot"]
        assert hello["settings"]["control_hz"] > 0
        assert len(initial_state["data"]["joints"]) == 6
        assert "tcp" in initial_state["data"] and "bodies" in initial_state["data"]

        ws.send_json({"type": "ping", "id": "ping-1"})
        pong = None
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and pong is None:
            msg = ws.receive_json()
            if msg.get("type") == "pong":
                pong = msg
        assert pong is not None and pong["id"] == "ping-1", pong

        ws.send_json({"type": "cmd", "id": "cmd-1", "cmd": "robot.home", "args": {}})
        response = None
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and response is None:
            msg = ws.receive_json()
            if msg.get("type") == "response" and msg.get("id") == "cmd-1":
                response = msg
        assert response is not None and response["ok"] is True, response
        assert "kind" in response["result"], response

    _record(env, "websocket", hello_version=hello["v"], hello_server=hello.get("server"),
            initial_joints=len(initial_state["data"]["joints"]),
            initial_bodies=len(initial_state["data"]["bodies"]),
            pong_id=pong["id"], command_ok=response["ok"],
            command_motion_kind=response["result"]["kind"])


# ================================================================ 9. Benchmark
def test_benchmark_precision_place(env: SimpleNamespace):
    """真实 Benchmark（真实物理 + 真实视觉）。放在最后，耗时最长。"""
    client = env.client
    before = _get(client, "/api/benchmarks").json()
    n_before = len(before["records"])
    attempts_before = next((s["attempts"] for s in before["stats"].values()
                            if s["task"] == "precision_place"), 0)

    t0 = time.monotonic()
    r = _post(client, "/api/benchmarks/run", {"task": "precision_place"})
    elapsed = time.monotonic() - t0
    assert r.status_code == 200, r.text
    result = r.json()["result"]
    assert result["task"] == "precision_place"
    assert isinstance(result["success"], bool)
    assert isinstance(result["duration_s"], (int, float)) and result["duration_s"] > 0
    assert result["metrics"]["preset"] == "pick_place"
    assert result["duration_s"] <= elapsed + 1.0

    after = _get(client, "/api/benchmarks").json()
    assert len(after["records"]) == n_before + 1, (n_before, len(after["records"]))
    latest = after["records"][0]
    assert latest["task"] == "precision_place"
    assert bool(latest["success"]) == result["success"]
    assert latest["duration_s"] == pytest.approx(result["duration_s"], abs=0.01)
    stats_after = next(s for s in after["stats"].values() if s["task"] == "precision_place")
    assert stats_after["attempts"] == attempts_before + 1

    _record(env, "benchmark",
            task=result["task"], success=result["success"],
            duration_s=result["duration_s"], wall_elapsed_s=round(elapsed, 3),
            error_m=result["error_m"], metrics=result["metrics"],
            db_records_before=n_before, db_records_after=len(after["records"]),
            stats_attempts_after=stats_after["attempts"])
