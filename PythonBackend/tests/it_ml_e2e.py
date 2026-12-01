"""it_ml_e2e.py — 具身智能实验室 ML 全链路验收（真实 MuJoCo 仿真 + 真实 PyTorch 训练）。

链路：场景切换 → 示教采集（真实视觉抓取 + 搬运 + 放置）→ 示教文件结构校验 →
行为克隆训练 → 模型提交/加载 → 策略闭环推理（真实物理步进）→ 回放帧校验 →
勋章与科研数据落库 → 后端重启后的 SQLite 持久化验证。

约定
----
* 只使用独立端口 8791（``--port`` 可改），**绝不触碰用户实例 127.0.0.1:8765**；
* 脚本自管后端进程生命周期：端口空闲则启动，占用则接管，重启验证时按「端口 →
  进程命令行」核对后 taskkill，绝不误杀其它进程；
* 所有数值都来自后端真实返回值，不构造、不补写；某一步失败只记错误并跳过依赖它的
  后续步骤，仍会完成其余可做部分（勋章、持久化等）；
* 证据落盘（允许写入 Data/**）：
    - Data/logs/it_ml_e2e_backend_*.log   后端 stdout/stderr
    - Data/logs/it_ml_e2e_result.json     全量结构化证据
    - Data/logs/it_ml_e2e_tables.md       报告用表格（数值与 JSON 完全一致）

运行
----
    cd D:\\github\\EAI_Game
    $env:PYTHONPATH="D:\\github\\EAI_Game\\PythonBackend"
    & "PythonBackend\\.venv\\Scripts\\python.exe" PythonBackend\\tests\\it_ml_e2e.py
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import statistics
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
PY_BACKEND = REPO_ROOT / "PythonBackend"
DATA_DIR = REPO_ROOT / "Data"
LOG_DIR = DATA_DIR / "logs"
if str(PY_BACKEND) not in sys.path:
    sys.path.insert(0, str(PY_BACKEND))

from app.userapi.robotics_api import RobotAPI, RobotError  # noqa: E402

DEFAULT_PORT = 8791
DEFAULT_BASE = "http://127.0.0.1:8791"
FORBIDDEN_BASE = "http://127.0.0.1:8765"   # 用户正在使用的实例，脚本拒绝连接

# pick_place 预置：红色立方体在 (0.46, 0.0)，放置区中心 (0.32, -0.20) 半径 0.06
PLACE_XY = (0.32, -0.20)
TRANSIT_Z = 0.20
RELEASE_Z = 0.045
LIFT_Z = 0.16


# --------------------------------------------------------------------------- 输出
def say(msg: str = "", indent: int = 4) -> None:
    print(" " * indent + msg, flush=True)


def fmt_vec(values: Any, nd: int = 3) -> str:
    try:
        return "[" + ", ".join(f"{float(v):.{nd}f}" for v in values) + "]"
    except TypeError:
        return str(values)


def fmt_epoch(ts: float | None) -> str:
    if not ts:
        return "-"
    return datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d %H:%M:%S")


# --------------------------------------------------------------------------- 证据
class Evidence:
    """收集每一步的真实返回值，最后落盘 JSON + Markdown 表格。"""

    def __init__(self) -> None:
        self.started_at = time.time()
        self.steps: list[dict[str, Any]] = []
        self.facts: dict[str, Any] = {}
        self.failures: list[dict[str, Any]] = []

    def record(self, key: str, title: str, ok: bool, data: Any, duration: float,
               error: str | None = None) -> dict[str, Any]:
        rec = {"key": key, "title": title, "ok": bool(ok),
               "duration_s": round(float(duration), 2), "error": error, "data": data}
        self.steps.append(rec)
        if not ok:
            self.failures.append({"step": key, "title": title, "error": error})
        return rec

    def as_dict(self) -> dict[str, Any]:
        return {
            "script": "PythonBackend/tests/it_ml_e2e.py",
            "started_at": self.started_at,
            "started_at_local": fmt_epoch(self.started_at),
            "finished_at": time.time(),
            "finished_at_local": fmt_epoch(time.time()),
            "total_s": round(time.time() - self.started_at, 2),
            "steps": self.steps,
            "facts": self.facts,
            "failures": self.failures,
        }


def stage(ev: Evidence, key: str, title: str, fn) -> Any:
    """执行一个阶段：成功返回数据，失败记录错误并返回 None（不中断后续阶段）。"""
    print(f"\n{'=' * 78}\n[{key}] {title}\n{'=' * 78}", flush=True)
    t0 = time.time()
    try:
        data = fn()
        dur = time.time() - t0
        ev.record(key, title, True, data, dur)
        say(f"✓ 通过（{dur:.2f} s）")
        return data
    except Exception as exc:  # noqa: BLE001 - 失败必须进报告，不能让脚本崩掉
        dur = time.time() - t0
        err = f"{type(exc).__name__}: {exc}"
        ev.record(key, title, False, None, dur, error=err)
        say(f"✗ 失败（{dur:.2f} s）：{err}")
        return None


# ----------------------------------------------------------------------- 后端进程
def http_json(url: str, timeout: float = 3.0) -> Any:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:  # noqa: BLE001 - 连不上就是没起来
        return None


def health(base_url: str) -> dict[str, Any] | None:
    body = http_json(base_url + "/api/health", timeout=4.0)
    return body if isinstance(body, dict) and body.get("ok") else None


def wait_health(base_url: str, timeout: float = 180.0, interval: float = 0.5) -> dict[str, Any]:
    t0 = time.time()
    while time.time() - t0 < timeout:
        body = health(base_url)
        if body:
            return body
        time.sleep(interval)
    raise RuntimeError(f"后端 {base_url} 在 {timeout:.0f} s 内没有就绪（/api/health 不可用）")


def listening_pids(port: int) -> list[int]:
    """通过 netstat 找出监听指定端口的进程 PID（避免依赖 psutil）。"""
    try:
        out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True,
                             text=True, encoding="utf-8", errors="replace", timeout=30).stdout
    except Exception:  # noqa: BLE001
        return []
    pids: set[int] = set()
    for line in (out or "").splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[0].upper().startswith("TCP") and \
                parts[3].upper() == "LISTENING" and parts[1].upper().endswith(f":{port}"):
            try:
                pids.add(int(parts[4]))
            except ValueError:
                continue
    return sorted(pids)


def proc_cmdline(pid: int) -> str:
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command",
             f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30).stdout
        return (out or "").strip()
    except Exception:  # noqa: BLE001
        return ""


def proc_image(pid: int) -> str:
    """tasklist 兜底：拿不到命令行时，至少确认进程映像名。"""
    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True, encoding="utf-8",
                             errors="replace", timeout=30).stdout or ""
        for line in out.splitlines():
            parts = [p.strip('"') for p in line.split('","')]
            if parts and parts[0].lower().endswith(".exe"):
                return parts[0]
    except Exception:  # noqa: BLE001
        pass
    return ""


def python_exe() -> str:
    venv_py = PY_BACKEND / ".venv" / "Scripts" / "python.exe"
    return str(venv_py) if venv_py.exists() else sys.executable


def start_backend(port: int, log_path: Path) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("PYTHONPATH", str(PY_BACKEND))
    handle = open(log_path, "ab")
    proc = subprocess.Popen(
        [python_exe(), str(PY_BACKEND / "main.py"), "--port", str(port), "--log-level", "warning"],
        cwd=str(REPO_ROOT), stdout=handle, stderr=subprocess.STDOUT, env=env)
    say(f"已启动后端进程：pid={proc.pid}，日志 → {log_path}")
    return proc


def stop_backend(port: int) -> list[dict[str, Any]]:
    """停掉监听该端口的后端进程（先核对命令行/映像名，绝不误杀）。"""
    pids = listening_pids(port)
    killed: list[dict[str, Any]] = []
    for pid in pids:
        cmd = proc_cmdline(pid)
        image = proc_image(pid)
        verified_by = ""
        if "main.py" in cmd and str(port) in cmd:
            verified_by = "命令行含 main.py 且含目标端口"
        elif not cmd and image.lower().startswith("python"):
            # PowerShell 被限制时退化为映像名判断：独占端口且是 python 后端
            verified_by = f"命令行不可读，映像名 {image} + 独占端口 {port}"
        else:
            raise RuntimeError(
                f"端口 {port} 的监听进程 PID={pid} 无法确认为本项目后端，拒绝终止："
                f"命令行={cmd!r} 映像名={image!r}")
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                       capture_output=True, text=True, timeout=60)
        killed.append({"pid": pid, "cmdline": cmd, "image": image, "verified_by": verified_by})
        say(f"已终止后端进程 pid={pid}（{verified_by}）")
    t0 = time.time()
    while time.time() - t0 < 20:
        if not listening_pids(port):
            return killed
        time.sleep(0.3)
    raise RuntimeError(f"停止后端 20 s 后端口 {port} 仍被占用")


def ensure_backend(port: int, base_url: str, log_path: Path) -> dict[str, Any]:
    body = health(base_url)
    if body:
        say(f"接管已运行的后端：{base_url}（uptime {body['sim']['uptime_s']:.1f} s）")
        return {"mode": "adopted", "health_summary": _health_summary(body)}
    proc = start_backend(port, log_path)
    body = wait_health(base_url)
    say(f"后端就绪：{base_url}（uptime {body['sim']['uptime_s']:.1f} s）")
    return {"mode": "started", "pid": proc.pid, "health_summary": _health_summary(body)}


def _health_summary(body: dict[str, Any]) -> dict[str, Any]:
    sim = body.get("sim") or {}
    return {"server_version": body.get("server_version"),
            "protocol_version": body.get("protocol_version"),
            "scene": sim.get("scene"), "objects": sim.get("objects"),
            "control_hz": sim.get("control_hz"), "physics_dt": sim.get("physics_dt"),
            "uptime_s": round(float(sim.get("uptime_s") or 0.0), 2),
            "features": body.get("features"), "low_end_mode": body.get("low_end_mode")}


def code_snapshot() -> dict[str, str]:
    """记录后端源码的修改时间，用于说明本轮验收跑的是哪一版代码。"""
    out: dict[str, str] = {}
    for path in sorted(PY_BACKEND.glob("app/**/*.py")):
        try:
            out[path.relative_to(PY_BACKEND).as_posix()] = datetime.fromtimestamp(
                path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        except OSError:
            continue
    return out


# ------------------------------------------------------------------------- HTTP 封装
def api_get(robot: RobotAPI, path: str) -> Any:
    """GET 并兼容两种返回：裸 JSON 与 {"ok":true,"result":...} 包装。

    后端并不统一：/api/demos、/api/models 等直接返回裸结构，而
    /api/replays/{id}/frames、/api/vision/* 走 _ok() 包装。脚本两种都接受。
    """
    body = robot._get(path)
    if isinstance(body, dict) and body.get("ok") is True and "result" in body:
        res = body["result"]
        return res if isinstance(res, dict) else {"value": res}
    return body


def api_post(robot: RobotAPI, path: str, payload: dict | None = None) -> Any:
    return robot._post(path, payload if payload is not None else {})


# ------------------------------------------------------------------ 步骤 1 场景/复位
def do_scene(robot: RobotAPI) -> dict[str, Any]:
    before = api_get(robot, "/api/scene")
    say(f"切换前场景：{before.get('name')}，物体 {[o.get('name') for o in before.get('objects', [])]}")
    scene = api_post(robot, "/api/scene/preset", {"name": "pick_place"})
    say(f"切换后场景：{scene.get('name')}，物体 "
        f"{[(o.get('name'), [round(v, 3) for v in o.get('pos', [])]) for o in scene.get('objects', [])]}")
    say(f"放置区：{[(z.get('name'), [round(v, 3) for v in z.get('pos', [])], z.get('radius')) for z in scene.get('zones', [])]}")

    home = robot.home()
    say(f"home 指令已下发：{home.get('label')}，轨迹时长 {home.get('duration')} s")
    st = robot.status()
    q = [j["pos"] for j in st["joints"]]
    say(f"复位后关节 q = {fmt_vec(q, 4)}")
    say(f"复位后 TCP   = {fmt_vec(st['tcp']['pos'], 4)} m，夹爪开口 "
        f"{st['gripper']['opening_m'] * 1000:.1f} mm")
    return {"scene": {"name": scene.get("name"),
                      "objects": [{"name": o.get("name"), "pos": o.get("pos")} for o in scene.get("objects", [])],
                      "zones": scene.get("zones")},
            "home": {"label": home.get("label"), "duration_s": home.get("duration")},
            "q_after_home": [round(float(v), 6) for v in q],
            "tcp_after_home": [round(float(v), 6) for v in st["tcp"]["pos"]],
            "gripper_opening_mm": round(float(st["gripper"]["opening_m"]) * 1000.0, 2)}


# -------------------------------------------------------------------- 步骤 2 示教采集
def _object_by_name(robot: RobotAPI, name: str) -> dict[str, Any] | None:
    for obj in robot.objects():
        if obj.get("name") == name:
            return obj
    return None


def _demo_frames(robot: RobotAPI) -> int:
    return int(api_get(robot, "/api/demos/status").get("frames") or 0)


def do_demo(robot: RobotAPI, min_frames: int = 300) -> dict[str, Any]:
    status = api_get(robot, "/api/demos/status")
    if status.get("recording"):
        say(f"发现残留录制（{status.get('frames')} 帧），先取消")
        api_post(robot, "/api/demos/cancel", {})

    before = _object_by_name(robot, "red_cube")
    if before is None:
        raise RobotError("场景里没有 red_cube 物体，无法示教抓取")
    say(f"示教开始前：red_cube 位置 {fmt_vec(before['pos'], 4)} m")
    tcp0 = robot.tcp()["pos"]
    say(f"示教开始前：TCP {fmt_vec(tcp0, 4)} m")

    api_post(robot, "/api/demos/start", {
        "task": "pick_place",
        "meta": {"operator": "PythonBackend/tests/it_ml_e2e.py",
                 "purpose": "ML 全链路验收：视觉抓取→搬运→放置"},
    })
    say("POST /api/demos/start {task: 'pick_place'} → 录制中")

    actions: list[dict[str, Any]] = []
    t0 = time.time()

    def mark(name: str, info: dict[str, Any] | None = None) -> None:
        item = {"action": name, "t_s": round(time.time() - t0, 2),
                "frames": _demo_frames(robot)}
        if info:
            item["info"] = info
        actions.append(item)
        say(f"  · t={item['t_s']:6.2f}s  帧数={item['frames']:5d}  {name}")

    try:
        # 1) 真实视觉引导抓取（识别 → 深度定位 → IK → 接近 → 夹紧 → 抬升）
        pick = robot.vision_pick(color="red", shape="cube")
        grasp = pick.get("grasp_check") or {}
        mark("vision_pick(red, cube)", {"grasp_check": grasp, "log": pick.get("log")})
        if not grasp.get("lifted"):
            raise RobotError(f"视觉抓取未抬起物体（grasp_check={grasp}），示教动作不成立",
                             code="grasp_failed")
        mid = _object_by_name(robot, "red_cube")
        say(f"    抓取后物体位置 {fmt_vec(mid['pos'], 4)} m（抬升 {float(mid['pos'][2]) - float(before['pos'][2]):.4f} m）")

        # 2) 抬到搬运高度后横移到放置区上方
        cur = robot.tcp()["pos"]
        robot.move_l([cur[0], cur[1], TRANSIT_Z], speed=0.10)
        mark(f"move_l 抬升到 z={TRANSIT_Z}")
        robot.move_l([PLACE_XY[0], PLACE_XY[1], TRANSIT_Z], speed=0.10)
        mark(f"move_l 搬运到放置区上方 {PLACE_XY}")

        # 3) 下降到释放高度、张开夹爪放下、再抬升
        robot.move_l([PLACE_XY[0], PLACE_XY[1], RELEASE_Z], speed=0.05)
        mark(f"move_l 下降到释放高度 z={RELEASE_Z}")
        robot.gripper.open()
        mark("gripper.open 释放物体")
        robot.move_l([PLACE_XY[0], PLACE_XY[1], LIFT_Z], speed=0.06)
        mark(f"move_l 抬升到 z={LIFT_Z}")

        # 4) 保险：录制帧数必须 ≥ 要求值，不足就用真实的腕部往复动作补足
        frames = _demo_frames(robot)
        guard = 0
        while frames < min_frames and guard < 20:
            guard += 1
            q = robot.positions()
            up = list(q)
            up[4] = q[4] + 0.12
            robot.move_j(up, speed=0.6)
            down = list(q)
            down[4] = q[4] - 0.12
            robot.move_j(down, speed=0.6)
            mark("move_j 腕部往复（补足帧数）")
            frames = _demo_frames(robot)
        if frames < min_frames:
            raise RobotError(f"录制帧数不足：{frames} < {min_frames}", code="too_few_frames")
    except Exception:
        try:
            api_post(robot, "/api/demos/cancel", {})
            say("示教动作失败，已取消录制（不落库）")
        except Exception:  # noqa: BLE001
            pass
        raise

    st = api_get(robot, "/api/demos/status")
    say(f"录制状态：{st.get('frames')} 帧，仿真时长 {st.get('duration_s'):.2f} s")
    info = api_post(robot, "/api/demos/stop", {"success": True})
    say(f"POST /api/demos/stop {{success: true}} → demo id={info.get('id')}，"
        f"{info.get('n_frames')} 帧，{info.get('duration_s'):.2f} s")
    say(f"示教文件：{info.get('path')}（{Path(info['path']).stat().st_size} 字节）")

    after = _object_by_name(robot, "red_cube")
    say(f"示教结束后：red_cube 位置 {fmt_vec(after['pos'], 4)} m")
    rows = api_get(robot, "/api/demos")
    row = next((x for x in rows if int(x.get("id")) == int(info["id"])), None)
    if row is None:
        raise RuntimeError(f"/api/demos 中找不到刚保存的示教 {info['id']}")

    return {
        "demo_id": int(info["id"]),
        "name": info.get("name"),
        "task": info.get("task"),
        "path": info.get("path"),
        "n_frames": int(info["n_frames"]),
        "duration_s": round(float(info["duration_s"]), 3),
        "success": bool(info.get("success")),
        "file_bytes": int(Path(info["path"]).stat().st_size),
        "wall_time_s": round(time.time() - t0, 2),
        "frame_rate_hz": round(int(info["n_frames"]) / max(float(info["duration_s"]), 1e-6), 2),
        "actions": actions,
        "grasp_check": (actions[0].get("info") or {}).get("grasp_check") if actions else None,
        "object_before": [round(float(v), 6) for v in before["pos"]],
        "object_after": [round(float(v), 6) for v in after["pos"]],
        "db_row": {k: row.get(k) for k in ("id", "name", "task", "n_frames", "duration_s",
                                            "success", "created_at", "file_path")},
    }


# ---------------------------------------------------------------- 步骤 3 示教文件结构
FRAME_KEYS = ("t", "q", "qd", "tcp", "gripper", "action_q", "action_gripper", "objects", "bodies")


def do_inspect_demo(path: str, n_frames_expected: int) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"示教文件不存在：{p}")
    lines: list[str] = []
    with gzip.open(p, "rt", encoding="utf-8") as handle:
        first = handle.readline()
        second = handle.readline()
        lines = [first, second]
        total = 2
        prev_last = second
        last = second
        for line in handle:
            total += 1
            prev_last = last
            last = line
    if total < 3:
        raise RuntimeError(f"示教文件只有 {total} 行，缺少 header/frame/footer 结构")

    header = json.loads(first)
    frame1 = json.loads(second)
    footer = json.loads(last)

    say(f"文件行数：{total}（header 1 + frame {total - 2} + footer 1）")
    say(f"第 1 行 header 键：{sorted(header.keys())}")
    say(f"    type={header.get('type')} task={header.get('task')} name={header.get('name')} "
        f"n_hint={header.get('n_hint')} robot={header.get('robot')}")
    say(f"    scene：{header.get('scene', {}).get('name')}，物体 "
        f"{[o.get('name') for o in header.get('scene', {}).get('objects', [])]}")
    say(f"第 2 行 frame 键：{sorted(frame1.keys())}")
    say(f"    t={frame1.get('t')} q={fmt_vec(frame1.get('q', []), 4)}")
    say(f"    qd={fmt_vec(frame1.get('qd', []), 4)} gripper={frame1.get('gripper')}")
    say(f"    tcp.pos={fmt_vec(frame1.get('tcp', {}).get('pos', []), 4)} "
        f"tcp.quat={fmt_vec(frame1.get('tcp', {}).get('quat', []), 4)} "
        f"tcp.euler={fmt_vec(frame1.get('tcp', {}).get('euler', []), 4)}")
    say(f"    action_q={fmt_vec(frame1.get('action_q', []), 4)} "
        f"action_gripper={frame1.get('action_gripper')}")
    say(f"    objects={[(o.get('id'), fmt_vec(o.get('pos', []), 4)) for o in frame1.get('objects', [])]}")
    bodies = frame1.get("bodies") or []
    say(f"    bodies 数量={len(bodies)}，前 3 个："
        f"{[(b.get('name'), fmt_vec(b.get('pos', []), 3)) for b in bodies[:3]]}")
    say(f"最后 1 行 footer：{json.dumps(footer, ensure_ascii=False)}")

    # 结构校验
    problems: list[str] = []
    if header.get("type") != "header":
        problems.append("第 1 行不是 header")
    for key in ("task", "created_at", "scene", "robot", "n_hint"):
        if key not in header:
            problems.append(f"header 缺字段 {key}")
    if not (isinstance(header.get("robot"), dict) and len((header.get("robot") or {}).get("joints") or []) == 6):
        problems.append("header.robot.joints 不是 6 个关节名")
    if footer.get("type") != "footer":
        problems.append("最后 1 行不是 footer")
    if footer.get("success") is not True:
        problems.append(f"footer.success={footer.get('success')} 不是 true")
    if int(footer.get("n") or -1) != int(n_frames_expected):
        problems.append(f"footer.n={footer.get('n')} 与接口 n_frames={n_frames_expected} 不一致")
    for key in FRAME_KEYS:
        if key not in frame1:
            problems.append(f"frame 缺字段 {key}")
    dims = {"q": 6, "qd": 6, "action_q": 6}
    for key, want in dims.items():
        if len(frame1.get(key) or []) != want:
            problems.append(f"frame.{key} 长度 {len(frame1.get(key) or [])} != {want}")
    tcp = frame1.get("tcp") or {}
    for sub, want in (("pos", 3), ("quat", 4), ("euler", 3)):
        if len(tcp.get(sub) or []) != want:
            problems.append(f"frame.tcp.{sub} 长度 {len(tcp.get(sub) or [])} != {want}")
    if not frame1.get("objects"):
        problems.append("frame.objects 为空")
    if not frame1.get("bodies"):
        problems.append("frame.bodies 为空")
    if not isinstance(frame1.get("gripper"), (int, float)):
        problems.append("frame.gripper 不是数值")
    if not isinstance(frame1.get("action_gripper"), (int, float)):
        problems.append("frame.action_gripper 不是数值")
    last_frame = json.loads(prev_last) if total >= 4 else frame1
    if last_frame.get("type") == "footer":
        last_frame = frame1
    if problems:
        raise RuntimeError("示教文件结构校验未通过：" + "；".join(problems))

    return {
        "path": str(p), "total_lines": total,
        "n_frames_in_file": total - 2, "n_frames_api": int(n_frames_expected),
        "header": {k: header.get(k) for k in ("type", "name", "task", "created_at", "n_hint")},
        "header_robot": header.get("robot"),
        "header_scene_name": (header.get("scene") or {}).get("name"),
        "header_scene_objects": [o.get("name") for o in (header.get("scene") or {}).get("objects", [])],
        "frame_keys": sorted(frame1.keys()),
        "frame_dims": {"q": len(frame1.get("q") or []), "qd": len(frame1.get("qd") or []),
                       "action_q": len(frame1.get("action_q") or []),
                       "tcp_pos": len(tcp.get("pos") or []), "tcp_quat": len(tcp.get("quat") or []),
                       "tcp_euler": len(tcp.get("euler") or []),
                       "objects": len(frame1.get("objects") or []),
                       "bodies": len(frame1.get("bodies") or [])},
        "frame1_t": frame1.get("t"),
        "footer": footer,
        "first_frame_tcp_pos": frame1.get("tcp", {}).get("pos"),
        "first_frame_objects": [{"id": o.get("id"), "pos": o.get("pos")} for o in frame1.get("objects", [])],
        "bodies_sample": [{"name": b.get("name"), "pos": b.get("pos")}
                          for b in (frame1.get("bodies") or [])[:5]],
        "last_frame_t": (last_frame.get("t") if isinstance(last_frame, dict) else None),
        "checks_passed": True,
    }


# --------------------------------------------------------------------- 步骤 4 训练
def do_train(robot: RobotAPI, demo_id: int, epochs: int = 8, batch_size: int = 64,
             lr: float = 0.001, timeout: float = 600.0) -> dict[str, Any]:
    pre = api_get(robot, "/api/training/status")
    if pre.get("state") == "running":
        raise RuntimeError(f"后端已有训练在进行中：{pre.get('message')}")

    started = api_post(robot, "/api/training/start", {
        "demo_ids": [int(demo_id)],
        "config": {"epochs": epochs, "batch_size": batch_size, "lr": lr},
    })
    run_id = int(started["run_id"])
    say(f"POST /api/training/start → run_id={run_id}，demo_count={started.get('demo_count')}，"
        f"config={json.dumps(started.get('config'), ensure_ascii=False)}")

    polls: list[dict[str, Any]] = []
    t0 = time.time()
    last_state = None
    while True:
        st = api_get(robot, "/api/training/status")
        polls.append({
            "t_s": round(time.time() - t0, 2),
            "state": st.get("state"), "epoch": st.get("epoch"), "epochs": st.get("epochs"),
            "train_loss": st.get("train_loss"), "val_loss": st.get("val_loss"),
            "elapsed_s": st.get("elapsed_s"), "message": st.get("message"),
            "curve_len": len(st.get("curve") or []),
        })
        if st.get("state") != last_state:
            say(f"  状态 → {st.get('state')}：{st.get('message')}")
            last_state = st.get("state")
        if st.get("state") != "running":
            final = st
            break
        if time.time() - t0 > timeout:
            raise TimeoutError(f"训练 {timeout:.0f} s 未结束（state={st.get('state')}, "
                               f"epoch={st.get('epoch')}/{st.get('epochs')}）")
        time.sleep(0.5)

    train_wall = time.time() - t0
    curve = final.get("curve") or []
    say(f"训练结束：state={final.get('state')}，epoch={final.get('epoch')}/{final.get('epochs')}，"
        f"train_loss={final.get('train_loss')}, val_loss={final.get('val_loss')}，"
        f"轮询 {len(polls)} 次，墙钟 {train_wall:.2f} s，后端计时 {final.get('elapsed_s')} s")
    if not curve:
        raise RuntimeError(f"训练没有产生 loss 曲线（state={final.get('state')}, message={final.get('message')}）")
    for item in curve:
        say(f"  epoch {int(item['epoch']):2d}  train_loss={item['train_loss']:.6f}  "
            f"val_loss={item['val_loss']:.6f}")
    if final.get("state") != "done":
        raise RuntimeError(f"训练未正常完成：state={final.get('state')}，{final.get('message')}")

    commit = api_post(robot, "/api/training/commit", {})
    if not commit.get("saved"):
        # 提交失败时收现场：status 里其实已经有 model_path，却没有落库
        st2 = api_get(robot, "/api/training/status")
        models_now = api_get(robot, "/api/models")
        runs_now = api_get(robot, "/api/training/runs")
        run_row = next((r for r in runs_now if int(r.get("id")) == run_id), None)
        cand = st2.get("model_path")
        scene = {
            "commit_response_keys": sorted(commit.keys()),
            "commit_response": {k: commit.get(k) for k in commit if k != "status"},
            "status_has_model_path": cand,
            "status_model_path_exists": bool(cand and Path(cand).exists()),
            "models_count": len(models_now),
            "run_status": (run_row or {}).get("status"),
            "run_model_id": (run_row or {}).get("model_id"),
        }
        raise RuntimeError(
            "/api/training/commit 未保存模型（saved=false）：" +
            json.dumps(scene, ensure_ascii=False, default=str))
    result = commit.get("result") or {}
    model_id = int(commit["model_id"])
    model_path = commit.get("model_path") or result.get("model_path")
    say(f"POST /api/training/commit → model_id={model_id}，模型文件 {model_path}")
    if not (model_path and Path(model_path).exists()):
        raise FileNotFoundError(f"提交后模型文件不存在：{model_path}")

    return {
        "run_id": run_id, "model_id": model_id, "model_path": model_path,
        "model_bytes": int(Path(model_path).stat().st_size),
        "state": final.get("state"), "epochs_done": int(final.get("epoch") or 0),
        "epochs_config": epochs, "batch_size": batch_size, "lr": lr,
        "train_loss": final.get("train_loss"), "val_loss": final.get("val_loss"),
        "curve": [{"epoch": int(i["epoch"]), "train_loss": float(i["train_loss"]),
                   "val_loss": float(i["val_loss"])} for i in curve],
        "train_wall_s": round(train_wall, 2), "backend_elapsed_s": final.get("elapsed_s"),
        "poll_count": len(polls),
        "polls": polls,
        "commit": {k: commit.get(k) for k in ("saved", "model_id", "model_path", "train_loss",
                                            "val_loss", "epochs", "curve_points")},
        "result": {k: (result.get(k) if result else commit.get(k))
                   for k in ("train_loss", "val_loss", "epochs", "n_train", "n_val", "device",
                             "obs_dim", "act_dim", "n_episodes", "elapsed_s", "early_stopped")},
    }


# --------------------------------------------------------------- 步骤 5 模型/推理
def do_model(robot: RobotAPI, model_id: int, steps: int = 60, hz: float = 10.0) -> dict[str, Any]:
    models = api_get(robot, "/api/models")
    rec = next((m for m in models if int(m.get("id")) == int(model_id)), None)
    if rec is None:
        raise RuntimeError(f"GET /api/models 中找不到 model_id={model_id}")
    say(f"GET /api/models 命中：id={rec.get('id')} name={rec.get('name')} kind={rec.get('kind')} "
        f"epochs={rec.get('epochs')} train_loss={rec.get('train_loss')} val_loss={rec.get('val_loss')}")
    say(f"    文件：{rec.get('path')}（{Path(rec['path']).stat().st_size} 字节，存在="
        f"{Path(rec['path']).exists()}）")
    meta = rec.get("meta") or {}
    say(f"    meta：obs_dim={meta.get('obs_dim')} act_dim={meta.get('act_dim')} "
        f"n_train={meta.get('n_train')} n_val={meta.get('n_val')} demo_ids={meta.get('demo_ids')}")

    loaded = api_post(robot, f"/api/models/{model_id}/load", {})
    say(f"POST /api/models/{model_id}/load → obs_dim={loaded.get('obs_dim')} "
        f"act_dim={loaded.get('act_dim')} val_loss={loaded.get('val_loss')}")

    objs_before = [{"id": o.get("id"), "pos": o.get("pos")} for o in robot.objects()]
    say(f"推理前场景物体：{[(o['id'], fmt_vec(o['pos'], 4)) for o in objs_before]}")
    robot.http.timeout = 300.0   # 推理按 hz 真跑，放宽客户端超时
    infer_t0 = time.time()
    infer = api_post(robot, f"/api/models/{model_id}/infer", {"steps": steps, "hz": hz})
    wall = time.time() - infer_t0
    objs_after = [{"id": o.get("id"), "pos": o.get("pos")} for o in robot.objects()]
    moved = infer.get("object_displacement") or {}
    say(f"POST /api/models/{model_id}/infer {{steps:{steps}, hz:{hz}}} → "
        f"steps={infer.get('steps')} success={infer.get('success')} "
        f"elapsed_s={infer.get('elapsed_s')}（客户端墙钟 {wall:.2f} s）")
    say(f"    object_displacement={ {k: round(float(v), 4) for k, v in moved.items()} } m")
    same_ids = [o["id"] for o in objs_before] == [o["id"] for o in objs_after]
    if not same_ids:
        say(f"    ⚠ 推理期间场景物体 id 变化：{ [o['id'] for o in objs_before] } → "
            f"{ [o['id'] for o in objs_after] }（场景被外部重建，位移统计会失真）")
    if not moved:
        say("    ⚠ object_displacement 为空字典：后端只在 id 完全对得上时统计位移")
    replay = infer.get("replay") or {}
    say(f"    回放：id={replay.get('id')} 文件={replay.get('path')} "
        f"帧数={replay.get('n_frames')}")
    return {
        "model_id": int(model_id), "model_record": {
            "id": rec.get("id"), "name": rec.get("name"), "path": rec.get("path"),
            "kind": rec.get("kind"), "epochs": rec.get("epochs"),
            "train_loss": rec.get("train_loss"), "val_loss": rec.get("val_loss"),
            "file_bytes": int(Path(rec["path"]).stat().st_size),
        },
        "meta": {k: meta.get(k) for k in ("obs_dim", "act_dim", "n_train", "n_val", "demo_ids",
                                          "epochs_completed", "include_velocity")},
        "load": {"model_id": loaded.get("model_id"), "name": loaded.get("name"),
                 "obs_dim": loaded.get("obs_dim"), "act_dim": loaded.get("act_dim"),
                 "val_loss": loaded.get("val_loss")},
        "infer": {"steps": infer.get("steps"), "success": bool(infer.get("success")),
                  "object_displacement": {k: round(float(v), 6) for k, v in moved.items()},
                  "elapsed_s": infer.get("elapsed_s"), "wall_s": round(wall, 2),
                  "objects_before": objs_before, "objects_after": objs_after,
                  "scene_rebuilt_during_infer": not same_ids,
                  "replay": replay},
    }


# -------------------------------------------------------------------- 步骤 6 回放
REPLAY_REQUIRED = ("t", "q", "qd", "tcp", "gripper", "action_q", "action_gripper", "objects", "bodies")


def do_replay(robot: RobotAPI, replay_id: int, page_count: int = 50) -> dict[str, Any]:
    replays = api_get(robot, "/api/replays")
    rec = next((x for x in replays if int(x.get("id")) == int(replay_id)), None)
    if rec is None:
        raise RuntimeError(f"GET /api/replays 中找不到 replay_id={replay_id}")
    say(f"GET /api/replays 命中：id={rec.get('id')} name={rec.get('name')} "
        f"n_frames={rec.get('n_frames')} 文件={rec.get('file_path')}")
    say(f"    meta：model_id={(rec.get('meta') or {}).get('model_id')} "
        f"success={(rec.get('meta') or {}).get('success')} steps={(rec.get('meta') or {}).get('steps')}")

    page = api_get(robot, f"/api/replays/{replay_id}/frames?start=0&count={page_count}")
    frames = page.get("frames") or []
    if not frames:
        raise RuntimeError(f"回放 {replay_id} 前 {page_count} 帧为空（total={page.get('total')}，"
                           f"header={json.dumps(page.get('header'), ensure_ascii=False)[:200]}）")
    need = min(page_count, int(rec.get("n_frames") or len(frames)))
    if len(frames) < need:
        raise RuntimeError(f"回放 {replay_id} 只有 {len(frames)} 帧可读，少于请求的 {need} 帧")
    missing_fields: list[str] = []
    for fr in frames:
        for key in REPLAY_REQUIRED:
            if key not in fr:
                missing_fields.append(key)
    if missing_fields:
        raise RuntimeError(f"回放帧缺字段：{sorted(set(missing_fields))}")
    say(f"GET /api/replays/{replay_id}/frames?start=0&count={page_count} → "
        f"返回 {len(frames)} 帧，total={page.get('total')}，字段齐全 "
        f"{list(REPLAY_REQUIRED)}")
    f0 = frames[0]
    say(f"    首帧：t={f0.get('t')} q={fmt_vec(f0.get('q', []), 4)}")
    say(f"           tcp.pos={fmt_vec(f0.get('tcp', {}).get('pos', []), 4)} "
        f"objects={[(o.get('id'), fmt_vec(o.get('pos', []), 4)) for o in f0.get('objects', [])]}")
    say(f"           bodies 数量={len(f0.get('bodies') or [])} 帧内还有 obs/model_action 字段："
        f"{'obs' in f0}/{'model_action' in f0}")

    # 随机抽查一帧（整段回放里随机取）
    full = api_get(robot, f"/api/replays/{replay_id}/frames?start=0&count=300")
    all_frames = full.get("frames") or frames
    rng = random.Random()
    idx = rng.randrange(len(all_frames))
    pick = all_frames[idx]
    say(f"随机抽查第 {idx} 帧：q 长度={len(pick.get('q') or [])} "
        f"bodies 数量={len(pick.get('bodies') or [])} objects={len(pick.get('objects') or [])}")
    if len(pick.get("q") or []) != 6:
        raise RuntimeError(f"抽查帧 q 长度 {len(pick.get('q') or [])} != 6")
    if not pick.get("bodies"):
        raise RuntimeError("抽查帧 bodies 为空")
    if len(pick.get("action_q") or []) != 6:
        raise RuntimeError(f"抽查帧 action_q 长度 {len(pick.get('action_q') or [])} != 6")

    tcp_path = [fr.get("tcp", {}).get("pos") for fr in all_frames]
    lead = []
    for fr in all_frames:
        qv, av = fr.get("q") or [], fr.get("action_q") or []
        if len(qv) == 6 and len(av) == 6:
            lead.append(statistics.mean(abs(float(a) - float(b)) for a, b in zip(av, qv)))
    q_first, q_last = all_frames[0].get("q") or [], all_frames[-1].get("q") or []
    joint_travel = max((abs(float(b) - float(a)) for a, b in zip(q_first, q_last)), default=0.0)
    say(f"策略动作统计：|action_q - q| 均值={statistics.mean(lead):.5f} rad（max {max(lead):.5f}），"
        f"整段关节最大位移={joint_travel:.4f} rad")

    # 回放期间物体 id 是否稳定；不稳定说明推理途中场景被外部重建
    first_ids = [o.get("id") for o in (all_frames[0].get("objects") or [])]
    changed_at = None
    for i, fr in enumerate(all_frames):
        if [o.get("id") for o in (fr.get("objects") or [])] != first_ids:
            changed_at = i
            break
    stable_until = len(all_frames) - 1 if changed_at is None else changed_at - 1
    obj_move = None
    if first_ids and stable_until >= 0:
        p0 = (all_frames[0].get("objects") or [{}])[0].get("pos")
        p1 = (all_frames[stable_until].get("objects") or [{}])[0].get("pos")
        if p0 and p1:
            obj_move = round(max(abs(float(b) - float(a)) for a, b in zip(p1, p0)), 6)
    if changed_at is not None:
        say(f"    ⚠ 回放第 {changed_at} 帧物体 id 变化（{first_ids} → "
            f"{[o.get('id') for o in (all_frames[changed_at].get('objects') or [])]}），"
            f"说明推理途中场景被外部重建；位移统计以 id 稳定的前 {stable_until + 1} 帧为准")
    if obj_move is not None:
        say(f"    回放帧内物体最大坐标变化（前 {stable_until + 1} 帧）={obj_move} m")

    return {
        "replay_id": int(replay_id),
        "record": {"id": rec.get("id"), "name": rec.get("name"), "n_frames": rec.get("n_frames"),
                   "file_path": rec.get("file_path"), "meta": rec.get("meta")},
        "page": {"start": page.get("start"), "count": page.get("count"), "total": page.get("total"),
                 "returned": len(frames), "fields_ok": True,
                 "first_frame_objects": [{"id": o.get("id"), "pos": o.get("pos")}
                                         for o in f0.get("objects", [])],
                 "first_frame_bodies": len(f0.get("bodies") or []),
                 "first_frame_tcp": f0.get("tcp"),
                 "first_frame_t": f0.get("t")},
        "random_frame": {"index": idx, "q_len": len(pick.get("q") or []),
                         "q": pick.get("q"), "bodies_len": len(pick.get("bodies") or []),
                         "objects_len": len(pick.get("objects") or []),
                         "actions_len": len(pick.get("action_q") or []),
                         "tcp": pick.get("tcp")},
        "diagnostics": {"mean_abs_action_minus_q": round(statistics.mean(lead), 6) if lead else None,
                        "max_abs_action_minus_q": round(max(lead), 6) if lead else None,
                        "joint_travel_rad": round(joint_travel, 6),
                        "tcp_start": tcp_path[0], "tcp_end": tcp_path[-1],
                        "object_ids_first": first_ids,
                        "object_id_changed_at": changed_at,
                        "object_move_m": obj_move},
    }


# -------------------------------------------------------- 步骤 7 勋章与科研数据
REQUIRED_MEDALS = ("first_demo", "first_bc_train", "first_model_load")


def do_medals(robot: RobotAPI, demo_id: int | None, run_id: int | None,
              model_id: int | None, infer_success: bool | None) -> dict[str, Any]:
    wall = api_get(robot, "/api/medals")
    items = wall.get("items") or []
    by_key = {i.get("key"): i for i in items}
    earned = [{"key": i.get("key"), "name": i.get("name"), "category": i.get("category"),
               "awarded_at": i.get("awarded_at"), "note": i.get("note")}
              for i in items if i.get("earned")]
    say(f"GET /api/medals → 已获得 {len(earned)}/{len(items)}：{wall.get('summary')}")
    for key in REQUIRED_MEDALS:
        item = by_key.get(key) or {}
        say(f"  · {key:<22} earned={bool(item.get('earned'))} "
            f"awarded_at={fmt_epoch(item.get('awarded_at'))} note={item.get('note')!r}")
    infer_item = by_key.get("first_model_inference") or {}
    say(f"  · {'first_model_inference':<22} earned={bool(infer_item.get('earned'))} "
        f"awarded_at={fmt_epoch(infer_item.get('awarded_at'))} "
        f"（本次推理 success={infer_success}）")
    missing = [k for k in REQUIRED_MEDALS if not (by_key.get(k) or {}).get("earned")]
    if missing:
        raise RuntimeError(f"必需勋章未获得：{missing}")

    runs = api_get(robot, "/api/training/runs")
    run = next((r for r in runs if int(r.get("id")) == int(run_id)), None) if run_id else None
    if run_id and run is None:
        raise RuntimeError(f"GET /api/training/runs 中找不到 run_id={run_id}")
    if run:
        say(f"GET /api/training/runs 命中 run_id={run_id}：status={run.get('status')} "
            f"curve={len(run.get('curve') or [])} 轮 train_loss={run.get('final_train_loss')} "
            f"val_loss={run.get('final_val_loss')} model_id={run.get('model_id')}")

    bench = api_get(robot, "/api/benchmarks")
    records = bench.get("records") or []
    mine = [r for r in records
            if (r.get("metrics") or {}).get("model_id") == model_id] if model_id else []
    say(f"GET /api/benchmarks → 共 {len(records)} 条记录，其中 model_id={model_id} 的 "
        f"policy_inference 记录 {len(mine)} 条")
    if mine:
        latest = mine[0]
        say(f"    最新：id={latest.get('id')} task={latest.get('task')} success={latest.get('success')} "
            f"duration_s={round(float(latest.get('duration_s') or 0), 3)} "
            f"metrics={json.dumps(latest.get('metrics'), ensure_ascii=False)}")
    return {
        "earned": earned, "summary": wall.get("summary"),
        "required": {k: {"earned": bool((by_key.get(k) or {}).get("earned")),
                         "awarded_at": (by_key.get(k) or {}).get("awarded_at"),
                         "note": (by_key.get(k) or {}).get("note")} for k in
                     (*REQUIRED_MEDALS, "first_model_inference")},
        "training_run": None if run is None else {
            "id": run.get("id"), "status": run.get("status"),
            "final_train_loss": run.get("final_train_loss"),
            "final_val_loss": run.get("final_val_loss"),
            "model_id": run.get("model_id"),
            "n_curve": len(run.get("curve") or []),
            "config": run.get("config"),
        },
        "benchmarks": {"total": len(records), "policy_inference_for_model": len(mine),
                       "latest": None if not mine else {
                           "id": mine[0].get("id"), "task": mine[0].get("task"),
                           "success": mine[0].get("success"),
                           "duration_s": mine[0].get("duration_s"),
                           "metrics": mine[0].get("metrics")}},
    }


# ------------------------------------------------------------------ 步骤 8 持久化
def do_persistence(port: int, base_url: str, expect: dict[str, Any], log_path: Path) -> dict[str, Any]:
    body0 = health(base_url)
    uptime_before = (body0 or {}).get("sim", {}).get("uptime_s")
    if body0 is None:
        say("后端当前不可达（可能已被终止）→ 先重新启动，再验证持久化")
        start_backend(port, log_path)
        wait_health(base_url)
        killed: list[dict[str, Any]] = []
        restarted_from_dead = True
    else:
        say(f"重启前后端 uptime={float(uptime_before):.1f} s")
        killed = stop_backend(port)
        if health(base_url) is not None:
            raise RuntimeError("停止后端后 /api/health 仍然可达")
        say("后端已停止（/api/health 不可达），开始重启…")
        start_backend(port, log_path)
        restarted_from_dead = False
    body = wait_health(base_url)
    uptime_after = (body.get("sim") or {}).get("uptime_s")
    say(f"重启完成：uptime={(float(uptime_after) if uptime_after is not None else -1):.1f} s，"
        f"scene={(body.get('sim') or {}).get('scene')}")

    robot = RobotAPI(base_url=base_url)
    robot.http.timeout = 120.0
    demos = api_get(robot, "/api/demos")
    models = api_get(robot, "/api/models")
    runs = api_get(robot, "/api/training/runs")
    wall = api_get(robot, "/api/medals")
    replays = api_get(robot, "/api/replays")

    demo_row = next((d for d in demos if int(d.get("id")) == int(expect["demo_id"])), None) \
        if expect.get("demo_id") else None
    model_row = next((m for m in models if int(m.get("id")) == int(expect["model_id"])), None) \
        if expect.get("model_id") else None
    run_row = next((r for r in runs if int(r.get("id")) == int(expect["run_id"])), None) \
        if expect.get("run_id") else None
    medal_items = {i.get("key"): i for i in (wall.get("items") or [])}

    say(f"GET /api/demos → {len(demos)} 条；" + (
        f"目标 demo {expect.get('demo_id')} 存在={demo_row is not None}"
        + (f"，n_frames={demo_row.get('n_frames')}，success={demo_row.get('success')}" if demo_row else "")
        if expect.get("demo_id") else "本次没有示教记录可校验"))
    say(f"GET /api/models → {len(models)} 条；" + (
        f"目标 model {expect.get('model_id')} 存在={model_row is not None}"
        + (f"，path={model_row.get('path')}" if model_row else "")
        if expect.get("model_id") else "本次没有模型记录可校验"))
    say(f"GET /api/training/runs → {len(runs)} 条；" + (
        f"目标 run {expect.get('run_id')} 存在={run_row is not None}"
        + (f"，status={run_row.get('status')}，curve={len(run_row.get('curve') or [])} 轮"
           if run_row else "")
        if expect.get("run_id") else "本次没有训练记录可校验"))
    persisted_medals = {k: bool((medal_items.get(k) or {}).get("earned"))
                        for k in (*REQUIRED_MEDALS, "first_model_inference")}
    say(f"GET /api/medals → 已获得 {wall.get('summary', {}).get('earned')}/{wall.get('summary', {}).get('total')}；"
        f"关键勋章 {persisted_medals}")
    say(f"GET /api/replays → {len(replays)} 条；" + (
        f"目标 replay {expect.get('replay_id')} 存在="
        f"{any(int(r.get('id')) == int(expect.get('replay_id')) for r in replays)}"
        if expect.get("replay_id") else "本次没有回放可校验"))

    demo_file = (demo_row or {}).get("file_path")
    model_file = (model_row or {}).get("path")
    problems: list[str] = []
    if expect.get("demo_id") and demo_row is None:
        problems.append("示教记录丢失")
    if expect.get("model_id") and model_row is None:
        problems.append("模型记录丢失")
    if expect.get("run_id") and run_row is None:
        problems.append("训练记录丢失")
    for key, ok in persisted_medals.items():
        if key in REQUIRED_MEDALS and not ok:
            problems.append(f"勋章 {key} 丢失")
    if demo_file and not Path(demo_file).exists():
        problems.append(f"示教文件丢失：{demo_file}")
    if model_file and not Path(model_file).exists():
        problems.append(f"模型文件丢失：{model_file}")
    if problems:
        raise RuntimeError("重启后持久化校验失败：" + "；".join(problems))

    awarded_after = {k: (medal_items.get(k) or {}).get("awarded_at")
                     for k in persisted_medals if persisted_medals[k]}
    return {
        "uptime_before_s": round(float(uptime_before), 2) if uptime_before is not None else None,
        "uptime_after_s": round(float(uptime_after), 2) if uptime_after is not None else None,
        "restarted_from_dead": restarted_from_dead,
        "killed": killed,
        "health_after_restart": _health_summary(body),
        "counts": {"demos": len(demos), "models": len(models),
                   "training_runs": len(runs), "replays": len(replays)},
        "demo": None if demo_row is None else {
            "id": demo_row.get("id"), "name": demo_row.get("name"), "task": demo_row.get("task"),
            "n_frames": demo_row.get("n_frames"), "duration_s": demo_row.get("duration_s"),
            "success": demo_row.get("success"), "file_path": demo_file,
            "file_exists": Path(demo_file).exists() if demo_file else False},
        "model": None if model_row is None else {
            "id": model_row.get("id"), "name": model_row.get("name"), "path": model_file,
            "epochs": model_row.get("epochs"), "val_loss": model_row.get("val_loss"),
            "file_exists": Path(model_file).exists() if model_file else False},
        "training_run": None if run_row is None else {
            "id": run_row.get("id"), "status": run_row.get("status"),
            "n_curve": len(run_row.get("curve") or []),
            "model_id": run_row.get("model_id")},
        "medals": {"persisted": persisted_medals, "awarded_at": awarded_after,
                   "summary": wall.get("summary")},
        "replay_present": (any(int(r.get("id")) == int(expect.get("replay_id")) for r in replays)
                           if expect.get("replay_id") else None),
    }


# --------------------------------------------------------------------- 证据落盘
def write_artifacts(ev: Evidence, args: argparse.Namespace) -> tuple[Path, Path]:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    payload = ev.as_dict()
    payload["base_url"] = args.base_url
    payload["port"] = args.port
    json_path = LOG_DIR / "it_ml_e2e_result.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                         encoding="utf-8")

    lines: list[str] = []
    lines.append("### 步骤总览（脚本真实输出）\n")
    lines.append("| # | 步骤 | 结果 | 耗时 (s) | 备注 |")
    lines.append("|---|---|---|---|---|")
    for i, step in enumerate(ev.steps, start=1):
        note = "" if step["ok"] else str(step["error"]).replace("|", "/")[:160]
        lines.append(f"| {i} | {step['title']} | {'通过' if step['ok'] else '失败'} | "
                     f"{step['duration_s']:.2f} | {note} |")
    lines.append("")

    demo = ev.facts.get("demo") or {}
    if demo.get("n_frames"):
        lines.append("### 示教\n")
        lines.append("| 项目 | 值 |")
        lines.append("|---|---|")
        lines.append(f"| demo id | {demo['demo_id']} |")
        lines.append(f"| 任务 | {demo['task']} |")
        lines.append(f"| 帧数 | {demo['n_frames']} |")
        lines.append(f"| 时长 | {demo['duration_s']:.3f} s |")
        lines.append(f"| 采样率 | {demo['frame_rate_hz']:.2f} 帧/秒 |")
        lines.append(f"| 文件 | `{demo['path']}` |")
        lines.append(f"| 文件大小 | {demo['file_bytes']} 字节 |")
        lines.append("")

    train = ev.facts.get("train") or {}
    if train.get("curve"):
        lines.append("### loss 曲线（真实训练，每个 epoch）\n")
        lines.append("| epoch | train_loss | val_loss |")
        lines.append("|---|---|---|")
        for item in train["curve"]:
            lines.append(f"| {item['epoch']} | {item['train_loss']:.6f} | {item['val_loss']:.6f} |")
        lines.append("")

    model = ev.facts.get("model") or {}
    if model.get("model_record"):
        rec = model["model_record"]
        infer = model.get("infer") or {}
        lines.append("### 模型与推理\n")
        lines.append("| 项目 | 值 |")
        lines.append("|---|---|")
        lines.append(f"| model_id | {rec['id']} |")
        lines.append(f"| 名称 | {rec['name']} |")
        lines.append(f"| 路径 | `{rec['path']}` |")
        lines.append(f"| 大小 | {rec['file_bytes']} 字节 |")
        lines.append(f"| epochs | {rec['epochs']} |")
        lines.append(f"| train_loss | {rec['train_loss']} |")
        lines.append(f"| val_loss | {rec['val_loss']} |")
        lines.append(f"| 推理 success | {infer.get('success')} |")
        lines.append(f"| 物体位移 | {json.dumps(infer.get('object_displacement'), ensure_ascii=False)} m |")
        lines.append(f"| 推理步数 | {infer.get('steps')} |")
        lines.append("")

    replay = ev.facts.get("replay") or {}
    if replay.get("record"):
        lines.append("### 回放\n")
        lines.append("| 项目 | 值 |")
        lines.append("|---|---|")
        lines.append(f"| replay id | {replay['replay_id']} |")
        lines.append(f"| 帧数 | {replay['record']['n_frames']} |")
        lines.append(f"| 文件 | `{replay['record']['file_path']}` |")
        lines.append(f"| 抽查帧序号 | {replay['random_frame']['index']}（q 长度 "
                     f"{replay['random_frame']['q_len']}，bodies {replay['random_frame']['bodies_len']}） |")
        lines.append("")

    medals = ev.facts.get("medals") or {}
    if medals.get("earned"):
        lines.append("### 勋章（本次运行后的真实状态）\n")
        lines.append("| key | 名称 | 分类 | 获得时间 | 备注 |")
        lines.append("|---|---|---|---|---|")
        for item in medals["earned"]:
            lines.append(f"| {item['key']} | {item['name']} | {item['category']} | "
                         f"{fmt_epoch(item['awarded_at'])} | {item.get('note') or ''} |")
        lines.append("")

    persist = ev.facts.get("persistence") or {}
    if persist.get("counts"):
        lines.append("### 重启持久化\n")
        lines.append("| 检查项 | 重启后结果 |")
        lines.append("|---|---|")
        lines.append(f"| 重启前 uptime | {persist['uptime_before_s']} s |")
        lines.append(f"| 重启后 uptime | {persist['uptime_after_s']} s |")
        d = persist.get("demo") or {}
        m = persist.get("model") or {}
        r = persist.get("training_run") or {}
        lines.append(f"| /api/demos | {persist['counts']['demos']} 条，目标 demo "
                     f"{d.get('id')}（{d.get('n_frames')} 帧，success={d.get('success')}，"
                     f"文件存在={d.get('file_exists')}） |")
        lines.append(f"| /api/models | {persist['counts']['models']} 条，目标 model "
                     f"{m.get('id')}（文件存在={m.get('file_exists')}） |")
        lines.append(f"| /api/training/runs | {persist['counts']['training_runs']} 条，目标 run "
                     f"{r.get('id')}（status={r.get('status')}，{r.get('n_curve')} 轮曲线） |")
        lines.append(f"| /api/replays | {persist['counts']['replays']} 条，目标 replay 存在="
                     f"{persist.get('replay_present')} |")
        lines.append(f"| /api/medals | 已获得 {persist['medals']['summary'].get('earned')}/"
                     f"{persist['medals']['summary'].get('total')}，关键勋章 "
                     f"{json.dumps(persist['medals']['persisted'], ensure_ascii=False)} |")
        lines.append("")

    if ev.failures:
        lines.append("### 失败步骤\n")
        for item in ev.failures:
            lines.append(f"- **{item['step']} {item['title']}**：{item['error']}")
        lines.append("")

    md_path = LOG_DIR / "it_ml_e2e_tables.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


# ------------------------------------------------------------------------- 主流程
def main() -> int:
    parser = argparse.ArgumentParser(description="ML 全链路验收（真实仿真，独立端口）")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--base-url", default=DEFAULT_BASE)
    parser.add_argument("--min-frames", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--infer-steps", type=int, default=60)
    parser.add_argument("--infer-hz", type=float, default=10.0)
    parser.add_argument("--keep-backend", action="store_true", help="结束后保留后端进程（调试用）")
    args = parser.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

    if args.base_url.rstrip("/") == FORBIDDEN_BASE:
        print(f"拒绝连接用户实例 {FORBIDDEN_BASE}；请使用独立端口（默认 8791）", flush=True)
        return 2

    base = args.base_url.rstrip("/")
    ev = Evidence()
    print("=" * 78, flush=True)
    print(f" 具身智能实验室 · ML 全链路验收（{datetime.now():%Y-%m-%d %H:%M:%S}）", flush=True)
    print(f" 目标后端：{base}   端口：{args.port}   用户实例 8765 不参与", flush=True)
    print("=" * 78, flush=True)

    log1 = LOG_DIR / "it_ml_e2e_backend_1.log"
    log2 = LOG_DIR / "it_ml_e2e_backend_2.log"
    robot = RobotAPI(base_url=base)
    robot.http.timeout = 120.0

    ev.facts["code_before"] = code_snapshot()
    say(f"后端源码快照：共 {len(ev.facts['code_before'])} 个 .py，关键文件 "
        f"lab.py={ev.facts['code_before'].get('app/lab.py')}，"
        f"trainer.py={ev.facts['code_before'].get('app/learning/trainer.py')}")

    ev.facts["backend"] = stage(ev, "0", "后端就绪检查", lambda: ensure_backend(args.port, base, log1))
    if ev.facts["backend"] is None:
        print("\n后端不可用，无法继续。", flush=True)
        write_artifacts(ev, args)
        return 1

    scene = stage(ev, "1", "场景切换 pick_place + 机械臂复位 home", lambda: do_scene(robot))
    ev.facts["scene"] = scene

    demo = stage(ev, "2", "示教采集（视觉抓取 → 搬运 → 放置，帧数 ≥ %d）" % args.min_frames,
                 lambda: do_demo(robot, min_frames=args.min_frames))
    ev.facts["demo"] = demo

    inspect = None
    if demo:
        inspect = stage(ev, "3", "示教文件结构校验（gzip 前 2 行 + 最后 1 行）",
                        lambda: do_inspect_demo(demo["path"], demo["n_frames"]))
        ev.facts["demo_file"] = inspect
    else:
        say("跳过步骤 3：没有示教文件")

    train = None
    if demo:
        train = stage(ev, "4", "行为克隆训练（epochs=%d, batch=%d, lr=%s）"
                     % (args.epochs, args.batch_size, args.lr),
                     lambda: do_train(robot, demo["demo_id"], epochs=args.epochs,
                                      batch_size=args.batch_size, lr=args.lr))
        ev.facts["train"] = train
    else:
        say("跳过步骤 4：没有示教数据")

    model_info = None
    if train:
        model_info = stage(ev, "5", "模型记录 / 加载 / 闭环推理",
                           lambda: do_model(robot, train["model_id"], steps=args.infer_steps,
                                            hz=args.infer_hz))
        ev.facts["model"] = model_info
    else:
        say("跳过步骤 5：没有训练好的模型")

    replay_info = None
    replay_id = None
    if model_info:
        replay_id = (model_info.get("infer", {}).get("replay") or {}).get("id")
    if replay_id:
        replay_info = stage(ev, "6", "回放帧校验（字段 / 随机帧 q 长度 / bodies）",
                            lambda: do_replay(robot, int(replay_id)))
        ev.facts["replay"] = replay_info
    else:
        say("跳过步骤 6：没有产生回放")

    infer_success = None
    if model_info:
        infer_success = bool(model_info.get("infer", {}).get("success"))
    medals = stage(ev, "7", "勋章与科研数据落库检查",
                   lambda: do_medals(robot, demo["demo_id"] if demo else None,
                                     train["run_id"] if train else None,
                                     train["model_id"] if train else None,
                                     infer_success))
    ev.facts["medals"] = medals

    expect = {"demo_id": demo["demo_id"] if demo else None,
              "model_id": train["model_id"] if train else None,
              "run_id": train["run_id"] if train else None,
              "replay_id": int(replay_id) if replay_id else None}
    persist = stage(ev, "8", "后端重启后的 SQLite 持久化验证",
                    lambda: do_persistence(args.port, base, expect, log2))
    ev.facts["persistence"] = persist

    if not args.keep_backend:
        try:
            killed = stop_backend(args.port)
            ev.facts["cleanup"] = {"stopped": True, "killed": killed}
            say(f"验收结束，已停止后端（{len(killed)} 个进程）")
        except Exception as exc:  # noqa: BLE001
            ev.facts["cleanup"] = {"stopped": False, "error": f"{type(exc).__name__}: {exc}"}
            say(f"停止后端失败：{exc}")
    else:
        ev.facts["cleanup"] = {"stopped": False, "kept": True}
        say("按 --keep-backend 保留后端进程")

    ev.facts["code_after"] = code_snapshot()
    changed = sorted(k for k, v in ev.facts["code_after"].items()
                     if ev.facts["code_before"].get(k) != v)
    ev.facts["code_changed_during_run"] = changed
    if changed:
        say(f"⚠ 本轮运行期间有 {len(changed)} 个后端源码文件被其它会话修改：{changed}")

    json_path, md_path = write_artifacts(ev, args)

    # ---------------------------------------------------------------- 汇总
    print("\n" + "=" * 78, flush=True)
    print(" 验收汇总", flush=True)
    print("=" * 78, flush=True)
    passed = sum(1 for s in ev.steps if s["ok"])
    print(f" 步骤：{passed}/{len(ev.steps)} 通过，总耗时 {ev.as_dict()['total_s']:.1f} s", flush=True)
    if demo:
        print(f" 示教：demo id={demo['demo_id']}  {demo['n_frames']} 帧  {demo['duration_s']:.2f} s  "
              f"{demo['path']}", flush=True)
    if inspect:
        print(f" 示教文件：{inspect['total_lines']} 行（帧 {inspect['n_frames_in_file']}），"
              f"footer={json.dumps(inspect['footer'], ensure_ascii=False)}", flush=True)
    if train:
        print(f" 训练：run_id={train['run_id']}  {train['epochs_done']} epochs  "
              f"train_loss={train['train_loss']:.6f}  val_loss={train['val_loss']:.6f}  "
              f"{train['train_wall_s']:.2f} s", flush=True)
        print(f" 模型：model_id={train['model_id']}  {train['model_path']}", flush=True)
    if model_info:
        infer = model_info["infer"]
        print(f" 推理：steps={infer['steps']} success={infer['success']} "
              f"displacement={json.dumps(infer['object_displacement'], ensure_ascii=False)} "
              f"elapsed={infer['elapsed_s']} s replay={json.dumps(infer['replay'], ensure_ascii=False)}",
              flush=True)
    if replay_info:
        print(f" 回放：id={replay_info['replay_id']} 总帧={replay_info['record']['n_frames']} "
              f"抽查帧={replay_info['random_frame']['index']} "
              f"q_len={replay_info['random_frame']['q_len']} "
              f"bodies={replay_info['random_frame']['bodies_len']}", flush=True)
    if medals:
        print(f" 勋章：已获得 {len(medals['earned'])} 个；"
              f"关键勋章={json.dumps({k: v['earned'] for k, v in medals['required'].items()}, ensure_ascii=False)}",
              flush=True)
    if persist:
        print(f" 持久化：重启前 uptime={persist['uptime_before_s']} s → 重启后 "
              f"{persist['uptime_after_s']} s；demo={'✓' if persist['demo'] else '✗'} "
              f"model={'✓' if persist['model'] else '✗'} "
              f"training_run={'✓' if persist['training_run'] else '✗'} "
              f"replay={'✓' if persist['replay_present'] else '✗'}", flush=True)
    if ev.failures:
        print("\n 失败步骤：", flush=True)
        for item in ev.failures:
            print(f"   - {item['step']} {item['title']}：{item['error']}", flush=True)
    print(f"\n 证据：{json_path}\n 表格：{md_path}", flush=True)
    print("=" * 78, flush=True)
    return 0 if not ev.failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
