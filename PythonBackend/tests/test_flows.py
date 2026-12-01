"""节点流程（FlowEngine）测试：校验、顺序/条件/循环/错误分支、代码生成。

FlowEngine 在后台线程执行，测试通过「主线程手动步进仿真」驱动真实运动，
并轮询 status 直到 running=False（60 s 超时）。

已知 app 缺陷（本文件不修改 app 代码，只做兼容与记录）：
app/flows/engine.py 的 FlowEngine._fail() 与 FlowEngine.stop() 调用
self.lab.controller.stop()，而 app/lab.py 的 Laboratory 只有 engine.controller，
没有 controller 属性。测试侧给 lab 补一个到 engine.controller 的别名，才能
验证错误分支的既定行为；缺陷本身由 test_flow_stop_* 记录。
"""
from __future__ import annotations

import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.data.db import Database  # noqa: E402
from app.flows.engine import FlowEngine  # noqa: E402
from app.lab import Laboratory  # noqa: E402

SEQUENTIAL_TARGET = [0.2, 0.8, 1.9, 0.1, 0.3, 0.1]
CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")


def _sequential_graph() -> dict[str, Any]:
    return {
        "name": "顺序流程",
        "nodes": [
            {"id": "s", "type": "start", "x": 0, "y": 0, "params": {}},
            {"id": "j", "type": "joint_move", "x": 120, "y": 0,
             "params": {"q": SEQUENTIAL_TARGET, "speed": 1.5}},
            {"id": "w", "type": "wait", "x": 240, "y": 0, "params": {"seconds": 0.2}},
            {"id": "g", "type": "gripper", "x": 360, "y": 0, "params": {"action": "close"}},
            {"id": "e", "type": "end", "x": 480, "y": 0, "params": {}},
        ],
        "edges": [
            {"id": "e1", "from": "s", "from_port": "out", "to": "j"},
            {"id": "e2", "from": "j", "from_port": "out", "to": "w"},
            {"id": "e3", "from": "w", "from_port": "out", "to": "g"},
            {"id": "e4", "from": "g", "from_port": "out", "to": "e"},
        ],
    }


def _condition_graph() -> dict[str, Any]:
    return {
        "name": "条件流程",
        "nodes": [
            {"id": "s", "type": "start", "x": 0, "y": 0, "params": {}},
            {"id": "c", "type": "condition", "x": 120, "y": 0,
             "params": {"variable": "detected", "op": "==", "value": True}},
            {"id": "wt", "type": "wait", "x": 240, "y": -60, "params": {"seconds": 0.05}},
            {"id": "wf", "type": "wait", "x": 240, "y": 60, "params": {"seconds": 0.05}},
            {"id": "e", "type": "end", "x": 360, "y": 0, "params": {}},
        ],
        "edges": [
            {"id": "e1", "from": "s", "from_port": "out", "to": "c"},
            {"id": "e2", "from": "c", "from_port": "true", "to": "wt"},
            {"id": "e3", "from": "c", "from_port": "false", "to": "wf"},
            {"id": "e4", "from": "wt", "from_port": "out", "to": "e"},
            {"id": "e5", "from": "wf", "from_port": "out", "to": "e"},
        ],
    }


def _loop_graph() -> dict[str, Any]:
    return {
        "name": "循环流程",
        "nodes": [
            {"id": "s", "type": "start", "x": 0, "y": 0, "params": {}},
            {"id": "lp", "type": "loop", "x": 120, "y": 0, "params": {"count": 2}},
            {"id": "wb", "type": "wait", "x": 240, "y": 0, "params": {"seconds": 0.02}},
            {"id": "e", "type": "end", "x": 360, "y": 0, "params": {}},
        ],
        "edges": [
            {"id": "e1", "from": "s", "from_port": "out", "to": "lp"},
            {"id": "e2", "from": "lp", "from_port": "body", "to": "wb"},
            {"id": "e3", "from": "wb", "from_port": "out", "to": "lp"},
            {"id": "e4", "from": "lp", "from_port": "done", "to": "e"},
        ],
    }


def _error_graph() -> dict[str, Any]:
    return {
        "name": "不可达流程",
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


@pytest.fixture()
def make_lab(tmp_path: Path):
    """构造不启动引擎线程的 Laboratory（每个测试独立的临时数据库）。"""
    created: list[Laboratory] = []

    def _make(*, shim: bool = True, scene_name: str = "pick_place") -> Laboratory:
        db = Database(tmp_path / f"flows_{len(created)}.sqlite3")
        lab = Laboratory(scene_name=scene_name, realtime=False, start_engine=False, db=db)
        if shim:
            # 见模块 docstring：app bug 的测试侧兼容别名
            lab.controller = lab.engine.controller  # type: ignore[attr-defined]
        created.append(lab)
        return lab

    yield _make

    for lab in created:
        if lab.flows.status()["running"]:
            lab.flows.state.stopped = True
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and lab.flows.status()["running"]:
                time.sleep(0.02)
        lab.shutdown()
        lab.db.close()


def _run_flow(lab: Laboratory, graph: dict[str, Any], *,
              variables: dict[str, Any] | None = None,
              timeout: float = 60.0) -> dict[str, Any]:
    """启动流程并驱动仿真，直到 running=False。

    variables 通过监听器在第一个节点开始执行的同一线程内注入，避免与
    FlowEngine.start() 清空变量的行为竞争（start 会新建空 variables）。
    """
    engine = lab.flows
    seeded: list[bool] = []
    if variables is not None:
        def _seed(payload: dict[str, Any]) -> None:
            if not seeded and payload.get("status") == "running":
                engine.state.variables.update(variables)
                seeded.append(True)

        engine.add_listener(_seed)

    engine.start(graph)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        lab.engine.step_manual(1)
        status = engine.status()
        if not status["running"]:
            if variables is not None:
                assert seeded, "变量预置监听器未在节点执行前触发"
            return status
        time.sleep(0.005)
    raise AssertionError(f"流程执行超时（>{timeout:.0f}s）：{engine.status()}")


def _step_until_idle(lab: Laboratory, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        lab.engine.step_manual(1)
        if not lab.engine.controller.state()["active"]:
            return
        time.sleep(0.002)
    raise AssertionError("关节运动未在超时内结束")


# ---------------------------------------------------------------- 校验
def test_flow_validate_reports_chinese_errors() -> None:
    assert FlowEngine.validate({"nodes": [], "edges": []}) == ["流程图是空的"]

    missing_start = FlowEngine.validate({"nodes": [{"id": "e", "type": "end"}], "edges": []})
    assert any("缺少开始节点" in e for e in missing_start)

    missing_end = FlowEngine.validate({"nodes": [{"id": "s", "type": "start"}], "edges": []})
    assert any("缺少结束节点" in e for e in missing_end)

    unknown = FlowEngine.validate({
        "nodes": [{"id": "s", "type": "start"}, {"id": "x", "type": "foo"},
                  {"id": "e", "type": "end"}],
        "edges": [],
    })
    assert any("未知节点类型" in e and "foo" in e for e in unknown)

    broken_to = FlowEngine.validate({
        "nodes": [{"id": "s", "type": "start"}, {"id": "e", "type": "end"}],
        "edges": [{"id": "a", "from": "s", "from_port": "out", "to": "missing"}],
    })
    assert any("连线终点不存在" in e and "missing" in e for e in broken_to)

    broken_from = FlowEngine.validate({
        "nodes": [{"id": "s", "type": "start"}, {"id": "e", "type": "end"}],
        "edges": [{"id": "a", "from": "ghost", "from_port": "out", "to": "e"}],
    })
    assert any("连线起点不存在" in e and "ghost" in e for e in broken_from)

    assert FlowEngine.validate(_sequential_graph()) == []


# ------------------------------------------------------------ 顺序流程执行
def test_sequential_flow_moves_robot(make_lab) -> None:
    lab = make_lab()
    status = _run_flow(lab, _sequential_graph())

    assert status["running"] is False
    assert status["error"] is None, status["error"]
    # start/end 只是边界节点，执行记录里是三个真实动作节点
    for node_id in ("j", "w", "g"):
        assert node_id in status["executed"], status["executed"]
    assert status["current_node"] == "e"

    # 流程结束后继续步进，直到轨迹执行完毕，再检查关节确实到达目标
    _step_until_idle(lab)
    arrived = lab.engine.sim.joint_positions()
    error = float(np.max(np.abs(arrived - np.asarray(SEQUENTIAL_TARGET))))
    assert error < 0.05, f"关节到位误差 {error:.4f} rad（{arrived}）"

    # 夹爪节点真实闭合
    assert lab.engine.sim.snapshot()["gripper"]["opening_m"] < 0.005


# ------------------------------------------------------------ 条件分支
def test_condition_flow_takes_false_branch(make_lab) -> None:
    lab = make_lab()
    status = _run_flow(lab, _condition_graph(), variables={"detected": False})

    assert status["running"] is False
    assert status["error"] is None
    assert "c" in status["executed"]
    assert "wf" in status["executed"], status["executed"]
    assert "wt" not in status["executed"], status["executed"]


def test_condition_flow_takes_true_branch(make_lab) -> None:
    lab = make_lab()
    status = _run_flow(lab, _condition_graph(), variables={"detected": True})

    assert status["running"] is False
    assert status["error"] is None
    assert "c" in status["executed"]
    assert "wt" in status["executed"], status["executed"]
    assert "wf" not in status["executed"], status["executed"]


# ------------------------------------------------------------ 循环
def test_loop_flow_runs_body_twice(make_lab) -> None:
    lab = make_lab()
    status = _run_flow(lab, _loop_graph())

    assert status["running"] is False
    assert status["error"] is None
    assert status["executed"].count("wb") == 2, status["executed"]
    # loop 节点本身执行 3 次：2 次进循环体 + 1 次走 done 出口
    assert status["executed"].count("lp") == 3, status["executed"]


# ------------------------------------------------------------ 错误处理
def test_error_flow_reports_chinese_error_without_thread_exception(make_lab) -> None:
    lab = make_lab()
    escaped: list[Any] = []
    old_hook = threading.excepthook
    threading.excepthook = lambda args: escaped.append(args)
    try:
        status = _run_flow(lab, _error_graph(), timeout=30.0)
    finally:
        threading.excepthook = old_hook

    assert status["running"] is False
    assert status["error"] is not None
    assert CHINESE_RE.search(status["error"]), status["error"]
    assert "IK" in status["error"] or "笛卡尔" in status["error"], status["error"]
    assert escaped == [], f"FlowError/异常逃逸到线程外：{escaped}"
    assert status["executed"] == []


def test_flow_stop_works_with_lab_controller(make_lab) -> None:
    """FlowEngine.stop() 必须能通过 Laboratory.controller 访问控制器并停止流程。

    （原缺陷：FlowEngine 使用了 Laboratory 上不存在的 controller 属性，stop/错误
    路径会抛 AttributeError；已通过给 Laboratory 增加 controller 属性修复。）
    """
    lab = make_lab(shim=False)
    assert hasattr(lab, "controller"), "Laboratory 必须暴露 controller 属性"
    assert lab.controller is lab.engine.controller

    graph = {
        "name": "长等待",
        "nodes": [
            {"id": "s", "type": "start", "x": 0, "y": 0, "params": {}},
            {"id": "w", "type": "wait", "x": 100, "y": 0, "params": {"seconds": 3.0}},
            {"id": "e", "type": "end", "x": 200, "y": 0, "params": {}},
        ],
        "edges": [
            {"id": "e1", "from": "s", "from_port": "out", "to": "w"},
            {"id": "e2", "from": "w", "from_port": "out", "to": "e"},
        ],
    }
    lab.flows.start(graph)
    assert lab.flows.status()["running"] is True

    lab.flows.stop()   # 修复前这里会抛 AttributeError

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline and lab.flows.status()["running"]:
        time.sleep(0.02)
    assert lab.flows.status()["running"] is False


# ------------------------------------------------------------ 代码生成
def test_to_python_generates_robot_calls() -> None:
    code = FlowEngine.to_python(_sequential_graph())

    assert code.startswith("from robotics_api import robot")
    assert "robot.move_j(" in code
    assert "robot.gripper.close()" in code
    assert "robot.sleep(" in code
