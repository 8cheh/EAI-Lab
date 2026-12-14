import os
"""后端鲁棒性混沌测试：异常输入、错误类型、并发、WS 畸形消息。

只调用真实运行中的后端（默认 8765），记录非 2xx/500/非 JSON 响应，不修改数据。
"""
from __future__ import annotations

import asyncio
import json
import random
import urllib.error
import urllib.request
from pathlib import Path

import websockets

BASE = f"http://127.0.0.1:{os.environ.get('EAI_PORT', '8765')}"
issues: list[str] = []
ok = 0


def req(method: str, path: str, body=None, timeout: float = 30.0):
    global ok
    data = None if body is None else json.dumps(body).encode()
    r = urllib.request.Request(BASE + path, data=data,
                               headers={"Content-Type": "application/json"}, method=method)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            status = resp.status
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        status = exc.code
    except Exception as exc:  # noqa: BLE001
        issues.append(f"{method} {path} -> EXC {type(exc).__name__}: {exc}")
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        issues.append(f"{method} {path} -> {status} 非 JSON: {raw[:120]}")
        return None
    if status >= 500:
        issues.append(f"{method} {path} -> {status} 500: {raw[:200]}")
    elif status >= 400:
        # 4xx 合法，但必须是中文可读错误
        msg = str(parsed.get("error", {}).get("message", "")) if isinstance(parsed, dict) else ""
        if not any("\u4e00" <= ch <= "\u9fff" for ch in msg):
            issues.append(f"{method} {path} -> {status} 错误信息非中文: {raw[:160]}")
    else:
        ok += 1
    return parsed


print("== HTTP 异常输入 ==")
# 机器人控制
for q in (None, [], [0], [1] * 5, [1] * 7, ["a"] * 6, [float("nan")] * 6,
          [1e9] * 6, {"x": 1}, "abc"):
    req("POST", "/api/robot/joints", {"q": q})
req("POST", "/api/robot/joints", {"q": [0, 0.9, 2, 0, 0.24, 0], "speed": "fast"})
req("POST", "/api/robot/joints", {"q": [0, 0.9, 2, 0, 0.24, 0], "speed": -5})
req("POST", "/api/robot/joints", {"q": [0, 0.9, 2, 0, 0.24, 0], "speed": 1e9})
req("POST", "/api/robot/joint", {"index": 9, "value": 0.1})
req("POST", "/api/robot/joint", {"index": -1, "value": 0.1})
req("POST", "/api/robot/cartesian", {})
req("POST", "/api/robot/cartesian", {"position": [9, 9, 9]})
req("POST", "/api/robot/cartesian", {"position": [0.3, 0, 0.2], "euler": "bad"})
req("POST", "/api/robot/velocity", {"velocities": [9] * 6})
req("POST", "/api/robot/gripper", {"opening_m": 999})
req("POST", "/api/robot/gripper", {"opening_m": "wide", "action": "open"})
# 场景
req("POST", "/api/scene/preset", {"name": "not_a_scene"})
req("POST", "/api/scene/object", {"op": "add"})
req("POST", "/api/scene/object", {"op": "add", "kind": "cube", "color": "rainbow"})
req("POST", "/api/scene/object", {"op": "add", "kind": "cube", "color": "red", "x": 0, "y": 0})
req("POST", "/api/scene/object", {"op": "remove", "object_id": "nope"})
req("POST", "/api/scene/object", {"op": "move", "object_id": "nope", "pos": [0.3, 0.1, 0.02]})
req("POST", "/api/scene/object", {"op": "move", "object_id": "nope", "pos": [1]})
req("POST", "/api/scene/object", {"op": "explode"})
# 视觉 / 规划 / 回放 / 课程 / 基准 / 节点 / IDE / 训练 / RL
req("POST", "/api/vision/servo", {"color": "rainbow", "shape": "torus"})
req("POST", "/api/vision/servo", {"color": "red", "iterations": -3, "tolerance": -1})
req("GET", "/api/replays/999999/frames")
req("GET", "/api/replays/999999/frames?start=-5&count=-5")
req("POST", "/api/courses/not_a_lesson/check", {})
req("POST", "/api/benchmarks/run", {"task": "not_a_task"})
req("POST", "/api/flows", {"name": "", "graph": {}})
req("POST", "/api/flows", {"name": "../../evil", "graph": {"nodes": "x", "edges": []}})
req("POST", "/api/flows/run", {"name": "nope"})
req("POST", "/api/ide/run", {"code": 123})
req("POST", "/api/ide/run", {"code": ""})
req("POST", "/api/ide/stop", {})
req("POST", "/api/training/start", {"demo_ids": []})
req("POST", "/api/training/start", {"demo_ids": [999999], "config": {"epochs": -5}})
req("POST", "/api/training/start", {"demo_ids": [1], "config": "bad"})
req("POST", "/api/training/stop", {})
req("POST", "/api/training/commit", {})
req("POST", "/api/rl/start", {"task": "fly"})
req("POST", "/api/rl/start", {"task": "reach", "config": {"total_updates": -1}})
req("POST", "/api/rl/infer", {"model_id": 999999})
req("POST", "/api/rl/play", {"model_id": 999999})
req("GET", "/api/models/999999")
req("DELETE", "/api/models/999999")
req("DELETE", "/api/demos/999999")
req("GET", "/api/nonexistent/route/xyz")
req("POST", "/api/settings", {"low_end_mode": "maybe"})
req("POST", "/api/settings", {"state_hz": 0})
req("POST", "/api/settings", {"state_hz": 9999})
# 并发
print("== 并发 ==")
for i in range(12):
    req("GET", "/api/state")
    req("POST", "/api/robot/joints", {"q": [0, 0.9, 2, 0, 0.24, 0], "speed": 1.0})

print("== WS 畸形消息 ==")


async def ws_chaos():
    async with websockets.connect("ws://127.0.0.1:8765/ws", max_size=8_000_000) as ws:
        hello = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
        assert hello["type"] == "hello"
        sent = 0
        for raw in ("not json", "{}", json.dumps({"type": "cmd"}),
                    json.dumps({"type": "cmd", "cmd": "nope", "args": {}}),
                    json.dumps({"type": "cmd", "cmd": "robot.move_j", "args": {"q": "x"}}),
                    json.dumps({"type": "cmd", "cmd": "sim.step", "args": {"n": -5}}),
                    json.dumps({"type": "ping"}),
                    json.dumps({"type": 123}), "[1,2,3]"):
            await ws.send(raw)
            sent += 1
        await ws.send(b'{"type":"ping","id":"bin1"}')  # 二进制帧
        sent += 1
        got = 0
        closed = False
        try:
            for _ in range(sent + 8):
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=3))
                got += 1
                if msg.get("type") == "pong":
                    break
        except Exception as exc:  # noqa: BLE001
            closed = True
            issues.append(f"WS 畸形消息后连接异常: {type(exc).__name__}: {exc}")
        if not closed:
            # 继续发 300 条命令确认仍可用
            for i in range(300):
                await ws.send(json.dumps({"type": "cmd", "id": f"c{i}",
                                          "cmd": "state", "args": {}}))
            alive = 0
            for _ in range(400):
                try:
                    msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=2))
                    alive += 1
                except asyncio.TimeoutError:
                    break
            if alive < 10:
                issues.append(f"WS 压力后几乎收不到响应: alive={alive}")
        print(f"WS 响应 {got} 条，压力响应 {alive} 条")


try:
    asyncio.run(ws_chaos())
except Exception as exc:  # noqa: BLE001
    issues.append(f"WS 会话中断: {type(exc).__name__}: {exc}")
    print("[warn] WS 会话中断:", type(exc).__name__, exc)

print(f"\n正常请求 {ok} 次，发现问题 {len(issues)} 个")
for item in issues:
    print(" -", item)
with open(Path(__file__).resolve().parent.parent.parent / "Data" / "logs" / "robust_http_report.json", "w", encoding="utf-8") as f:
    json.dump({"ok": ok, "issues": issues}, f, ensure_ascii=False, indent=2)
