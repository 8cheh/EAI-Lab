"""图形化节点编程：可执行的节点流程图。

节点流程与 Python 脚本使用同一套机器人 API（app/robot/controller.py 与
app/vision），节点执行是真实调用，不是播放动画。支持保存/加载 JSON、
执行状态回显、错误定位，以及把流程转换为等价的 Python 脚本。

图结构：
    {"name": "...", "nodes": [{"id","type","x","y","params"}...],
     "edges": [{"id","from","from_port","to"}...]}
端口约定：普通节点出口 "out"；条件节点 "true"/"false"；循环节点 "body"/"done"。
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

NODE_DEFS: dict[str, dict[str, Any]] = {
    "start": {"label": "开始", "color": "#2fa36b", "outputs": ["out"], "inputs": [],
              "params": {}},
    "end": {"label": "结束", "color": "#7a7f87", "outputs": [], "inputs": ["in"],
            "params": {}},
    "joint_move": {"label": "关节运动", "color": "#4a90d9", "outputs": ["out"], "inputs": ["in"],
                   "params": {"q": [0.0, 0.9, 2.0, 0.0, 0.24, 0.0], "speed": 1.0}},
    "cartesian_move": {"label": "末端运动", "color": "#4a90d9", "outputs": ["out"], "inputs": ["in"],
                       "params": {"position": [0.35, 0.0, 0.20], "orientation": None,
                                  "speed": 0.1}},
    "gripper": {"label": "夹爪控制", "color": "#2fa36b", "outputs": ["out"], "inputs": ["in"],
                "params": {"action": "open"}},
    "wait": {"label": "等待", "color": "#c08a2e", "outputs": ["out"], "inputs": ["in"],
             "params": {"seconds": 0.5}},
    "detect": {"label": "物体识别", "color": "#c08a2e", "outputs": ["out"], "inputs": ["in"],
               "params": {"color": None, "shape": None, "camera": "top_cam"}},
    "get_object_pos": {"label": "获取物体位置", "color": "#c08a2e", "outputs": ["out"],
                       "inputs": ["in"], "params": {"source": "last_detection"}},
    "vision_pick": {"label": "视觉引导抓取", "color": "#8a5cd1", "outputs": ["out"],
                    "inputs": ["in"], "params": {"color": None, "shape": None, "approach_h": 0.12}},
    "condition": {"label": "条件判断", "color": "#8a5cd1", "outputs": ["true", "false"],
                  "inputs": ["in"],
                  "params": {"variable": "detected", "op": "==", "value": True}},
    "loop": {"label": "循环", "color": "#8a5cd1", "outputs": ["body", "done"], "inputs": ["in"],
             "params": {"count": 2}},
    "place_at": {"label": "放置到目标", "color": "#4a90d9", "outputs": ["out"], "inputs": ["in"],
                 "params": {"position": [0.32, -0.20, 0.14], "release_height": 0.05}},
}

OPS = {"==": lambda a, b: a == b, "!=": lambda a, b: a != b,
       ">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
       "<": lambda a, b: a < b, "<=": lambda a, b: a <= b}


class FlowError(RuntimeError):
    def __init__(self, message: str, node_id: str | None = None):
        super().__init__(message)
        self.node_id = node_id


@dataclass
class FlowState:
    running: bool = False
    stopped: bool = False
    current_node: str | None = None
    executed: list[str] = field(default_factory=list)
    error: str | None = None
    step: int = 0
    variables: dict[str, Any] = field(default_factory=dict)


class FlowEngine:
    """节点流程执行器。lab 需提供 move_j / move_l / gripper / detect / vision_pick 等方法。"""

    def __init__(self, lab) -> None:
        self.lab = lab
        self.lock = threading.RLock()
        self.state = FlowState()
        self._thread: threading.Thread | None = None
        self._listeners: list[Callable[[dict[str, Any]], None]] = []
        self.last_graph: dict[str, Any] | None = None

    def add_listener(self, fn: Callable[[dict[str, Any]], None]) -> None:
        self._listeners.append(fn)

    def remove_listener(self, fn: Callable[[dict[str, Any]], None]) -> None:
        if fn in self._listeners:
            self._listeners.remove(fn)

    def _emit(self, node_id: str | None, status: str, message: str = "",
              extra: dict[str, Any] | None = None) -> None:
        payload = {"node_id": node_id, "status": status, "message": message,
                   "step": self.state.step, "error": self.state.error}
        if extra:
            payload.update(extra)
        for fn in list(self._listeners):
            try:
                fn(payload)
            except Exception:
                pass

    # ------------------------------------------------------------ 校验
    @staticmethod
    def validate(graph: dict[str, Any]) -> list[str]:
        errors: list[str] = []
        if not isinstance(graph, dict):
            return ["流程图必须是 JSON 对象"]
        nodes = graph.get("nodes") or []
        if not isinstance(nodes, list):
            return ["nodes 必须是节点数组"]
        for n in nodes:
            if not isinstance(n, dict):
                return ["每个节点必须是 JSON 对象"]
        edges = graph.get("edges") or []
        if not isinstance(edges, list):
            return ["edges 必须是连线数组"]
        for e in edges:
            if not isinstance(e, dict):
                return ["每条连线必须是 JSON 对象"]
        if not nodes:
            return ["流程图是空的"]
        ids: set[str] = set()
        for n in nodes:
            nid = n.get("id")
            if not nid or not isinstance(nid, str):
                errors.append(f"节点缺少有效的 id：{n}")
            elif nid in ids:
                errors.append(f"节点 id 重复：{nid}")
            else:
                ids.add(nid)
            if n.get("type") not in NODE_DEFS:
                errors.append(f"未知节点类型：{n.get('type')}")
        types = [n.get("type") for n in nodes]
        if "start" not in types:
            errors.append("缺少开始节点")
        if "end" not in types:
            errors.append("缺少结束节点")
        for e in graph.get("edges") or []:
            if e.get("from") not in ids:
                errors.append(f"连线起点不存在：{e.get('from')}")
            if e.get("to") not in ids:
                errors.append(f"连线终点不存在：{e.get('to')}")
        # 从 start 出发的可达性（忽略条件边语义，只看拓扑）
        if "start" in types and not errors:
            start_ids = [n["id"] for n in nodes if n.get("type") == "start" and isinstance(n.get("id"), str)]
            adj: dict[str, list[str]] = {i: [] for i in ids}
            for e in edges:
                frm, to = e.get("from"), e.get("to")
                if frm in adj and to in ids:
                    adj[frm].append(to)
            seen: set[str] = set()
            stack = list(start_ids)
            while stack:
                cur = stack.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                stack.extend(adj.get(cur, []))
            unreachable = [n.get("id") for n in nodes
                           if isinstance(n.get("id"), str) and n["id"] not in seen]
            if unreachable:
                errors.append("以下节点从开始节点不可达：" + ", ".join(unreachable[:8]))
            end_ids = [n["id"] for n in nodes if n.get("type") == "end" and isinstance(n.get("id"), str)]
            if end_ids and not any(eid in seen for eid in end_ids):
                errors.append("结束节点从开始节点不可达")
        return errors

    # ------------------------------------------------------------ 执行
    def start(self, graph: dict[str, Any]) -> dict[str, Any]:
        errors = self.validate(graph)
        if errors:
            raise FlowError("；".join(errors))
        with self.lock:
            if self.state.running:
                raise FlowError("已有流程在运行，请先停止")
            self.state = FlowState(running=True, variables={})
            self.last_graph = graph
            self._thread = threading.Thread(target=self._run, args=(graph,), daemon=True)
            self._thread.start()
        return self.status()

    def stop(self) -> dict[str, Any]:
        with self.lock:
            if not self.state.running:
                return self.status()
            self.state.stopped = True
        self._controller().stop()
        self._emit(self.state.current_node, "stopped", "流程已被用户停止")
        return self.status()

    def _controller(self):
        """取底层机器人控制器（Laboratory 有 controller 属性，这里做兼容兜底）。"""
        ctrl = getattr(self.lab, "controller", None)
        if ctrl is None:
            ctrl = getattr(getattr(self.lab, "engine", None), "controller", None)
        if ctrl is None:
            raise FlowError("无法访问机器人控制器（Lab 未正确初始化）")
        return ctrl

    def status(self) -> dict[str, Any]:
        with self.lock:
            s = self.state
            return {
                "running": s.running,
                "current_node": s.current_node,
                "executed": list(s.executed),
                "error": s.error,
                "step": s.step,
                "variables": {k: v for k, v in s.variables.items() if k != "detections"},
            }

    def _run(self, graph: dict[str, Any]) -> None:
        nodes = {n["id"]: n for n in graph["nodes"]}
        edges = graph.get("edges") or []
        out_edges: dict[tuple[str, str], str] = {}
        for e in edges:
            out_edges[(e["from"], e.get("from_port", "out"))] = e["to"]
        start = next((n for n in nodes.values() if n["type"] == "start"), None)
        if start is None:
            self._fail(None, "缺少开始节点")
            return
        current = out_edges.get((start["id"], "out"))
        loop_counts: dict[str, int] = {}
        max_steps = 5000
        try:
            while current is not None and not self.state.stopped:
                node = nodes.get(current)
                if node is None:
                    raise FlowError(f"连线指向了不存在的节点：{current}", current)
                with self.lock:
                    self.state.step += 1
                    self.state.current_node = current
                    if self.state.step > max_steps:
                        raise FlowError(f"执行步数超过上限 {max_steps}，可能存在无限循环", current)
                if node["type"] == "end":
                    self._emit(current, "done", "流程结束")
                    break
                self._emit(current, "running")
                nxt_port = self._exec_node(node, nodes, loop_counts)
                self.state.executed.append(current)
                self._emit(current, "done")
                if nxt_port is None:
                    break
                current = out_edges.get((node["id"], nxt_port))
            with self.lock:
                self.state.running = False
                was_stopped = self.state.stopped
            if not was_stopped:
                self._emit(None, "finished", "流程执行完成" if not self.state.error else self.state.error)
        except FlowError as exc:
            self._fail(exc.node_id, str(exc))
        except Exception as exc:  # pragma: no cover - 兜底
            self._fail(self.state.current_node, f"节点执行异常：{type(exc).__name__}: {exc}")

    def _fail(self, node_id: str | None, message: str) -> None:
        try:
            self._controller().stop()
        except Exception:
            pass
        with self.lock:
            self.state.error = message
            self.state.running = False
        self._emit(node_id, "error", message)

    def _wait_motion(self, timeout: float = 60.0) -> None:
        ctrl = getattr(self.lab, "controller", None) or getattr(
            getattr(self.lab, "engine", None), "controller", None
        )
        if ctrl is None:
            return
        t0 = time.monotonic()
        while ctrl.state().get("active") and not self.state.stopped:
            if time.monotonic() - t0 > timeout:
                raise FlowError("等待机器人运动超时", self.state.current_node)
            time.sleep(0.01)

    def _exec_node(self, node: dict[str, Any], nodes: dict[str, dict[str, Any]],
                   loop_counts: dict[str, int]) -> str | None:
        ntype = node["type"]
        p = node.get("params") or {}
        lab = self.lab

        if ntype == "joint_move":
            q = p.get("q") or [0, 0.9, 2.0, 0, 0.24, 0]
            lab.move_j(q, speed=float(p.get("speed", 1.0)), label="节点：关节运动")
            self._wait_motion()
            return "out"
        if ntype == "cartesian_move":
            pos = p.get("position") or [0.35, 0.0, 0.2]
            orientation = p.get("orientation")
            lab.move_l(pos, euler=orientation, speed=float(p.get("speed", 0.1)),
                       label="节点：末端运动")
            self._wait_motion()
            return "out"
        if ntype == "gripper":
            action = p.get("action", "open")
            if action == "open":
                lab.gripper_open()
            elif action == "close":
                lab.gripper_close()
            else:
                lab.gripper(p.get("opening_mm", 30) / 1000.0)
            time.sleep(0.2)
            return "out"
        if ntype == "wait":
            seconds = float(p.get("seconds", 0.5))
            t0 = time.monotonic()
            while time.monotonic() - t0 < seconds and not self.state.stopped:
                time.sleep(0.02)
            return "out"
        if ntype == "detect":
            result = lab.detect(color=p.get("color"), shape=p.get("shape"),
                                camera=p.get("camera", "top_cam"))
            self.state.variables["last_detection"] = result[0] if result else None
            self.state.variables["detected"] = bool(result)
            self.state.variables["detections"] = result
            self._emit(node["id"], "running", f"识别到 {len(result)} 个物体")
            return "out"
        if ntype == "get_object_pos":
            det = self.state.variables.get("last_detection")
            if not det:
                raise FlowError("没有可用的识别结果：请先运行“物体识别”节点", node["id"])
            self.state.variables["target_pos"] = list(det["pos_world"])
            self._emit(node["id"], "running",
                       f"目标位置 ({det['pos_world'][0]:.3f}, {det['pos_world'][1]:.3f}, "
                       f"{det['pos_world'][2]:.3f}) m")
            return "out"
        if ntype == "vision_pick":
            r = lab.vision_pick(color=p.get("color"), shape=p.get("shape"),
                                approach_h=float(p.get("approach_h", 0.12)))
            self.state.variables["last_pick"] = r
            return "out"
        if ntype == "place_at":
            pos = p.get("position") or [0.32, -0.2, 0.14]
            rh = float(p.get("release_height", 0.05))
            lab.move_l([pos[0], pos[1], pos[2] + rh], speed=0.1, label="节点：移动到放置点上方")
            self._wait_motion()
            lab.move_l(pos, speed=0.06, label="节点：下降到放置点")
            self._wait_motion()
            lab.gripper_open()
            time.sleep(0.3)
            lab.move_l([pos[0], pos[1], pos[2] + rh], speed=0.1, label="节点：抬升")
            self._wait_motion()
            return "out"
        if ntype == "condition":
            var = p.get("variable", "detected")
            value = self.state.variables.get(var)
            op = p.get("op", "==")
            ok = OPS.get(op, OPS["=="])(value, p.get("value"))
            self._emit(node["id"], "running", f"条件 {var} {op} {p.get('value')} → {ok}")
            return "true" if ok else "false"
        if ntype == "loop":
            count = max(1, int(p.get("count", 1)))
            done = loop_counts.get(node["id"], 0)
            if done < count:
                loop_counts[node["id"]] = done + 1
                self._emit(node["id"], "running", f"第 {done + 1}/{count} 次循环")
                return "body"
            loop_counts[node["id"]] = 0
            return "done"
        if ntype == "start":
            return "out"
        raise FlowError(f"节点类型未实现：{ntype}", node["id"])

    # -------------------------------------------------------- 代码生成
    @staticmethod
    def to_python(graph: dict[str, Any]) -> str:
        """把流程图转换为等价的 Python 脚本（同一套 robotics_api）。"""
        if not isinstance(graph, dict):
            raise FlowError("流程图必须是 JSON 对象")
        raw_nodes = graph.get("nodes") or []
        raw_edges = graph.get("edges") or []
        if not isinstance(raw_nodes, list) or not all(isinstance(n, dict) for n in raw_nodes):
            raise FlowError("节点列表格式不合法（必须是 JSON 对象数组）")
        if not isinstance(raw_edges, list) or not all(isinstance(e, dict) for e in raw_edges):
            raise FlowError("连线列表格式不合法（必须是 JSON 对象数组）")
        nodes = {n["id"]: n for n in raw_nodes}
        edges = raw_edges
        out_edges: dict[tuple[str, str], str] = {(e["from"], e.get("from_port", "out")): e["to"]
                                                 for e in edges}
        start = next((n for n in nodes.values() if n["type"] == "start"), None)
        lines = ["from robotics_api import robot", "", "# 由图形化节点流程自动生成", ""]
        if start is None:
            return "\n".join(lines + ["# 流程图缺少开始节点"]) + "\n"

        current = out_edges.get((start["id"], "out"))
        visited = 0
        indent = 0
        pending_loops: list[tuple[str, int]] = []
        while current is not None and visited < 200:
            visited += 1
            node = nodes.get(current)
            if node is None:
                break
            p = node.get("params") or {}
            t = node["type"]
            pad = "    " * indent
            if t == "end":
                break
            if t == "joint_move":
                q = p.get("q") or [0, 0.9, 2.0, 0, 0.24, 0]
                spd = float(p.get("speed", 1.0))
                lines.append(f"{pad}robot.move_j({[round(float(v), 4) for v in q]}, speed={spd})")
            elif t == "cartesian_move":
                pos = [round(float(v), 4) for v in (p.get("position") or [0.35, 0, 0.2])]
                ori = p.get("orientation")
                spd = float(p.get("speed", 0.1))
                if ori:
                    lines.append(
                        f"{pad}robot.move_l(position={pos}, orientation={[round(float(v), 4) for v in ori]}, speed={spd})"
                    )
                else:
                    lines.append(f"{pad}robot.move_l(position={pos}, speed={spd})")
            elif t == "gripper":
                action = p.get("action", "open")
                if action == "close":
                    lines.append(f"{pad}robot.gripper.close()")
                elif action == "open":
                    lines.append(f"{pad}robot.gripper.open()")
                else:
                    lines.append(f"{pad}robot.gripper.set({p.get('opening_mm', 30)})")
            elif t == "wait":
                lines.append(f"{pad}robot.sleep({float(p.get('seconds', 0.5))})")
            elif t == "detect":
                args = []
                if p.get("camera"):
                    args.append(f"camera={p['camera']!r}")
                if p.get("color"):
                    args.append(f"color={p['color']!r}")
                if p.get("shape"):
                    args.append(f"shape={p['shape']!r}")
                lines.append(f"{pad}detections = robot.detect({', '.join(args)})")
                lines.append(f"{pad}_flow_vars = {{'detections': detections, 'detected': bool(detections), 'last_detection': detections[0] if detections else None}}")
            elif t == "get_object_pos":
                lines.append(f"{pad}target = detections[0]['pos_world'] if detections else None")
                lines.append(f"{pad}print('目标位置:', target)")
            elif t == "vision_pick":
                args = []
                if p.get("color"):
                    args.append(f"color={p['color']!r}")
                if p.get("shape"):
                    args.append(f"shape={p['shape']!r}")
                if p.get("approach_h") is not None:
                    args.append(f"approach_h={float(p['approach_h'])}")
                if p.get("camera"):
                    args.append(f"camera={p['camera']!r}")
                lines.append(f"{pad}robot.vision_pick({', '.join(args)})")
            elif t == "place_at":
                pos = [round(float(v), 4) for v in (p.get("position") or [0.32, -0.2, 0.14])]
                rh = float(p.get("release_height", 0.05))
                lines.append(f"{pad}robot.move_l(position=[{pos[0]}, {pos[1]}, {pos[2] + rh}])")
                lines.append(f"{pad}robot.move_l(position={pos})")
                lines.append(f"{pad}robot.gripper.open()")
                lines.append(f"{pad}robot.move_l(position=[{pos[0]}, {pos[1]}, {pos[2] + rh}])")
            elif t == "loop":
                count = max(1, int(p.get("count", 1)))
                lines.append(f"{pad}for _i_{visited} in range({count}):")
                indent += 1
                pending_loops.append((node["id"], count))
                current = out_edges.get((node["id"], "body"))
                continue
            elif t == "condition":
                var = p.get("variable", "detected")
                op = p.get("op", "==")
                value = p.get("value")
                lines.append(f"{pad}if locals().get('_flow_vars', {{}}).get({var!r}) {op} {value!r}:")
                indent += 1
                t_nxt = out_edges.get((node["id"], "true"))
                if t_nxt is None:
                    lines.append(f"{pad}    pass  # 条件成立分支")
                    indent -= 1
                    current = out_edges.get((node["id"], "false"))
                    continue
                current = t_nxt
                continue
            # 前进
            nxt = out_edges.get((node["id"], "out")) or out_edges.get((node["id"], "true"))
            if nxt is None and t == "loop":
                nxt = out_edges.get((node["id"], "done"))
            if nxt is None:
                nxt = out_edges.get((node["id"], "false")) or out_edges.get((node["id"], "done"))
            # 循环体执行完回到循环节点时退出循环缩进
            if nxt in [lid for lid, _ in pending_loops] and indent > 0:
                indent -= 1
                pending_loops.pop()
                nxt = out_edges.get((nxt, "done"))
            current = nxt
        lines.append("")
        return "\n".join(lines)


def default_graph() -> dict[str, Any]:
    """默认示例流程：识别红色立方体 → 关节就绪 → 视觉抓取 → 结束。"""
    return {
        "name": "视觉抓取示例",
        "nodes": [
            {"id": "n_start", "type": "start", "x": 40, "y": 160, "params": {}},
            {"id": "n_detect", "type": "detect", "x": 200, "y": 160,
             "params": {"color": "red", "shape": "cube", "camera": "top_cam"}},
            {"id": "n_cond", "type": "condition", "x": 380, "y": 160,
             "params": {"variable": "detected", "op": "==", "value": True}},
            {"id": "n_pick", "type": "vision_pick", "x": 560, "y": 60,
             "params": {"color": "red", "shape": "cube", "approach_h": 0.12}},
            {"id": "n_fail", "type": "wait", "x": 560, "y": 260, "params": {"seconds": 0.2}},
            {"id": "n_end", "type": "end", "x": 760, "y": 160, "params": {}},
        ],
        "edges": [
            {"id": "e1", "from": "n_start", "from_port": "out", "to": "n_detect"},
            {"id": "e2", "from": "n_detect", "from_port": "out", "to": "n_cond"},
            {"id": "e3", "from": "n_cond", "from_port": "true", "to": "n_pick"},
            {"id": "e4", "from": "n_cond", "from_port": "false", "to": "n_fail"},
            {"id": "e5", "from": "n_pick", "from_port": "out", "to": "n_end"},
            {"id": "e6", "from": "n_fail", "from_port": "out", "to": "n_end"},
        ],
    }
