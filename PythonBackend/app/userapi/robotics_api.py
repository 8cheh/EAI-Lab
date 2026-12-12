"""用户脚本可用的机器人 API（客户端库）。

用户 Python 脚本通过本库把指令发给本机后端（HTTP/127.0.0.1），后端再驱动
MuJoCo 仿真。所有方法都是真实调用：例如 move_j 会等待 MuJoCo 真的把机械臂
运动到目标关节角附近才返回。

用法（脚本内）：
    from robotics_api import robot
    robot.move_j([0, 0.9, 2.0, 0, 0.24, 0])
    robot.gripper.open()
    print(robot.positions())
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Iterable


class RobotError(RuntimeError):
    """后端返回的错误（关节限位、不可达、规划失败、通信失败等）。"""

    def __init__(self, message: str, *, code: str = "robot_error", detail: dict | None = None):
        super().__init__(message)
        self.code = code
        self.detail = detail or {}


class _Http:
    def __init__(self, base_url: str, timeout: float = 40.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def request(self, method: str, path: str, payload: dict | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            try:
                err = json.loads(body)
            except json.JSONDecodeError:
                raise RobotError(f"HTTP {exc.code}: {body[:400]}", code="http_error") from exc
            err_obj = err.get("error") if isinstance(err, dict) else None
            if isinstance(err_obj, dict):
                raise RobotError(
                    err_obj.get("message", str(err_obj)),
                    code=err_obj.get("code", "robot_error"),
                    detail=err_obj.get("detail") or err_obj,
                ) from exc
            detail = err.get("detail") if isinstance(err, dict) else None
            if isinstance(detail, dict):
                raise RobotError(detail.get("message", str(detail)), code=detail.get("code", "robot_error"),
                                 detail=detail) from exc
            raise RobotError(str(err), code="robot_error") from exc
        except urllib.error.URLError as exc:
            raise RobotError(f"无法连接后端 {self.base_url}：{exc.reason}", code="connection_failed") from exc
        try:
            out = json.loads(body) if body else {}
        except json.JSONDecodeError as exc:
            raise RobotError(f"后端返回了非 JSON 内容：{body[:200]}", code="bad_response") from exc
        if isinstance(out, dict) and out.get("ok") is False:
            err_val = out.get("error", "未知错误")
            if isinstance(err_val, dict):
                raise RobotError(
                    err_val.get("message", str(err_val)),
                    code=err_val.get("code", "robot_error"),
                    detail=err_val.get("detail") or err_val,
                )
            raise RobotError(str(err_val), code=out.get("code", "robot_error"))
        return out


class Gripper:
    def __init__(self, api: "RobotAPI") -> None:
        self._api = api

    def open(self, wait: bool = True) -> dict[str, Any]:
        """张开夹爪（最大开口约 56 mm）。"""
        r = self._api._post("/api/robot/gripper", {"action": "open"})
        if wait:
            time.sleep(0.35)
        return r

    def close(self, wait: bool = True) -> dict[str, Any]:
        """闭合夹爪；若夹住物体会在接触力限制内夹紧。"""
        r = self._api._post("/api/robot/gripper", {"action": "close"})
        if wait:
            time.sleep(0.45)
        return r

    def set(self, opening_mm: float, wait: bool = True) -> dict[str, Any]:
        """设置两指总开口（毫米，0~56）。"""
        r = self._api._post("/api/robot/gripper", {"opening_m": opening_mm / 1000.0})
        if wait:
            time.sleep(0.25)
        return r


class RobotAPI:
    def __init__(self, base_url: str | None = None) -> None:
        self.base_url = base_url or os.environ.get("EAI_SERVER", "http://127.0.0.1:8765")
        self.http = _Http(self.base_url)
        self.gripper = Gripper(self)

    # ------------------------------------------------------------ 基础
    def _post(self, path: str, payload: dict) -> dict[str, Any]:
        return self._unwrap(self.http.request("POST", path, payload))

    def _get(self, path: str) -> dict[str, Any]:
        return self.http.request("GET", path)

    @staticmethod
    def _unwrap(body: dict[str, Any]) -> dict[str, Any]:
        """把 {"ok":true,"result":...} 拆成 result；未包装的响应原样返回。"""
        if isinstance(body, dict) and "result" in body and body.get("ok") is True:
            res = body["result"]
            return res if isinstance(res, dict) else {"value": res}
        return body

    def status(self) -> dict[str, Any]:
        """仿真状态快照（关节、末端、物体、碰撞、运动状态）。"""
        return self._get("/api/state")

    def positions(self) -> list[float]:
        """当前六个关节角（弧度）。"""
        return [j["pos"] for j in self.status()["joints"]]

    def velocities(self) -> list[float]:
        return [j["vel"] for j in self.status()["joints"]]

    def tcp(self) -> dict[str, Any]:
        """末端 TCP 位姿 {pos:[x,y,z], quat:[w,x,y,z], euler:[r,p,y]}。"""
        return self.status()["tcp"]

    def objects(self) -> list[dict[str, Any]]:
        return self.status()["objects"]

    # ------------------------------------------------------------ 运动
    def move_j(self, q: Iterable[float], speed: float = 1.0, wait: bool = True,
               timeout: float = 30.0) -> dict[str, Any]:
        """关节空间运动到目标角（弧度）。speed 为 0.1~2 的速度倍率。"""
        r = self._post("/api/robot/joints", {"q": list(q), "speed": speed})
        if wait:
            self.wait_idle(timeout=timeout)
        return r

    def move_l(self, position: Iterable[float], orientation: Iterable[float] | None = None,
               speed: float = 0.1, wait: bool = True, timeout: float = 40.0) -> dict[str, Any]:
        """末端直线运动到目标位置（米），orientation 为欧拉角 (roll,pitch,yaw) 弧度。"""
        payload: dict[str, Any] = {"position": list(position), "speed": speed}
        if orientation is not None:
            payload["euler"] = list(orientation)
        r = self._post("/api/robot/cartesian", payload)
        if wait:
            self.wait_idle(timeout=timeout)
        return r

    def home(self, wait: bool = True) -> dict[str, Any]:
        r = self._post("/api/robot/home", {})
        if wait:
            self.wait_idle(timeout=30.0)
        return r

    def move_velocity(self, velocities: Iterable[float], wait: bool = False) -> dict[str, Any]:
        """关节速度控制（弧度/秒），到限位自动停止。"""
        return self._post("/api/robot/velocity", {"velocities": list(velocities)})

    def stop(self) -> dict[str, Any]:
        """立即中断当前运动，并保持当前位置。"""
        return self._post("/api/robot/stop", {})

    def jog(self, joint_index: int, delta_deg: float) -> dict[str, Any]:
        """单关节点动（角度增量，度）。"""
        import math
        return self._post("/api/robot/joint", {"index": joint_index,
                                               "delta": math.radians(delta_deg)})

    def pause(self) -> dict[str, Any]:
        return self._post("/api/sim/pause", {"paused": True})

    def resume(self) -> dict[str, Any]:
        return self._post("/api/sim/pause", {"paused": False})

    def reset(self) -> dict[str, Any]:
        return self._post("/api/sim/reset", {})

    def wait_idle(self, timeout: float = 30.0, poll: float = 0.02) -> bool:
        """等待当前运动结束。超时抛 RobotError。"""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            st = self.status()
            if not st.get("motion", {}).get("active", False):
                return True
            err = st.get("motion", {}).get("error")
            if err:
                raise RobotError(f"运动失败：{err}", code="motion_failed")
            time.sleep(poll)
        raise RobotError(f"等待运动结束超时（{timeout:.0f} s）", code="timeout")

    # ------------------------------------------------------------ 运动学
    def fk(self, q: Iterable[float] | None = None) -> dict[str, Any]:
        """正运动学：不传 q 则用当前关节角。"""
        payload = {} if q is None else {"q": list(q)}
        return self._post("/api/kinematics/fk", payload)

    def ik(self, position: Iterable[float], orientation: Iterable[float] | None = None) -> dict[str, Any]:
        """逆运动学（阻尼最小二乘）。失败抛 RobotError（不可达/奇异）。"""
        payload: dict[str, Any] = {"position": list(position)}
        if orientation is not None:
            payload["euler"] = list(orientation)
        return self._post("/api/kinematics/ik", payload)

    # ------------------------------------------------------------ 视觉
    def capture(self, camera: str = "top_cam", width: int = 320, height: int = 240,
                detect: bool = True) -> dict[str, Any]:
        """抓取一帧真实 RGB-D（MuJoCo 渲染），返回含检测结果与图像 base64。"""
        body = self._get(f"/api/vision/capture?camera={camera}&width={width}&height={height}&detect={str(detect).lower()}")
        return self._unwrap(body)

    def detect(self, camera: str = "top_cam", color: str | None = None,
               shape: str | None = None) -> list[dict[str, Any]]:
        """RGB-D 物体识别（HSV 颜色分割 + 轮廓形状判定）。"""
        q = [f"camera={camera}"]
        if color:
            q.append(f"color={color}")
        if shape:
            q.append(f"shape={shape}")
        body = self._unwrap(self._get("/api/vision/detect?" + "&".join(q)))
        return body.get("detections", [])

    def find_object(self, color: str | None = None, shape: str | None = None) -> dict[str, Any]:
        """找出第一个匹配的物体检测结果；找不到抛 RobotError。"""
        dets = self.detect(color=color, shape=shape)
        if not dets:
            raise RobotError(f"视觉未找到目标（颜色={color}, 形状={shape}）", code="not_found")
        return dets[0]

    def vision_pick(self, color: str | None = None, shape: str | None = None,
                    approach_h: float = 0.12, grasp_depth: float = 0.012,
                    camera: str = "top_cam") -> dict[str, Any]:
        """视觉引导抓取：识别 → 三维定位 → IK → 接近 → 闭合夹爪 → 抬起。"""
        payload = {"color": color, "shape": shape, "approach_h": approach_h,
                   "grasp_depth": grasp_depth, "camera": camera}
        r = self._post("/api/vision/pick", payload)
        self.wait_idle(timeout=60.0)
        return r

    def vision_servo(self, color: str, shape: str | None = None, iterations: int = 4,
                     tolerance: float = 0.01, camera: str = "top_cam") -> dict[str, Any]:
        """简单视觉伺服：基于图像反馈迭代微调末端到目标上方。"""
        r = self._post("/api/vision/servo", {"color": color, "shape": shape,
                                             "iterations": iterations, "tolerance": tolerance,
                                             "camera": camera})
        self.wait_idle(timeout=60.0)
        return r

    # ------------------------------------------------------------ 其它
    def sleep(self, seconds: float) -> None:
        time.sleep(max(0.0, float(seconds)))

    def log(self, message: str) -> None:
        """把一行日志写到 IDE 控制台（与 print 等效，但会带来源标记）。"""
        print(f"[API] {message}", flush=True)

    def benchmark(self, task: str) -> dict[str, Any]:
        """运行一个标准 Benchmark 任务并返回真实结果。"""
        r = self._post("/api/benchmarks/run", {"task": task})
        self.wait_idle(timeout=120.0)
        return r


robot = RobotAPI()
