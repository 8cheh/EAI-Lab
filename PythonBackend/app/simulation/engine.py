"""仿真引擎：以固定控制频率推进 MuJoCo，并把状态广播给上层。

一个进程只有一个引擎实例（见 app.api.server 中的 app.state）。所有外部
控制命令最终都写入这里的 controller / simulator，物理状态只有一份。
"""
from __future__ import annotations

import queue
import threading
import time
from collections import deque
from typing import Any, Callable

import numpy as np

from ..kinematics.kinematics import Kinematics
from ..robot.controller import RobotController
from .renderer import RGBDRenderer
from .scene import SceneSpec
from .simulator import Simulator


class SimulationEngine:
    def __init__(
        self,
        scene: SceneSpec,
        *,
        control_hz: float = 100.0,
        physics_dt: float = 0.002,
        realtime: bool = True,
        state_hz: float = 30.0,
    ) -> None:
        self.sim = Simulator(scene, control_hz=control_hz, physics_dt=physics_dt, realtime=realtime)
        self.kin = Kinematics(self.sim.model)
        self.controller = RobotController(self.sim, self.kin, control_hz=control_hz)
        self.renderer: RGBDRenderer | None = None
        self._render_queue: queue.Queue = queue.Queue(maxsize=8)
        self._render_thread: threading.Thread | None = None
        self._render_lock = threading.RLock()
        self.control_hz = control_hz
        self.state_hz = state_hz
        self.realtime = realtime
        self._thread: threading.Thread | None = None
        self._running = False
        self._tick_listeners: list[Callable[[int], None]] = []
        self._state_listeners: list[Callable[[dict[str, Any]], None]] = []
        self._event_listeners: list[Callable[[dict[str, Any]], None]] = []
        self.events: deque[dict[str, Any]] = deque(maxlen=500)
        self._lock = threading.RLock()
        self._step_counter = 0
        self.controller.add_listener(self._on_controller_event)

    # ------------------------------------------------------------ 生命周期
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="mujoco-sim", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._stop_render_thread()

    @property
    def running(self) -> bool:
        return self._running and self._thread is not None and self._thread.is_alive()

    def _loop(self) -> None:
        period = 1.0 / self.control_hz
        next_t = time.perf_counter()
        publish_every = max(1, int(round(self.control_hz / max(self.state_hz, 1.0))))
        last_state_hz = self.state_hz
        while self._running:
            if self.state_hz != last_state_hz:
                last_state_hz = self.state_hz
                publish_every = max(1, int(round(self.control_hz / max(self.state_hz, 1.0))))
            now = time.perf_counter()
            if now < next_t and self.realtime:
                time.sleep(min(next_t - now, period))
                continue
            next_t += period
            if next_t < now - period * 5:   # 落后太多时重置节拍，避免追帧雪崩
                next_t = now + period
            try:
                if not self.sim.paused:
                    self.controller.tick()
                    self.sim.step_once()
            except Exception as exc:  # pragma: no cover - 循环不能死
                self.log("error", "sim", f"仿真循环异常: {exc}")
                time.sleep(0.05)
                continue
            self._step_counter += 1
            if not self.sim.paused:
                for fn in list(self._tick_listeners):
                    try:
                        fn(self._step_counter)
                    except Exception:
                        pass
            if publish_every > 0 and self._step_counter % publish_every == 0:
                self._publish()

    def step_manual(self, n: int = 1) -> None:
        """手动推进（暂停时用于单步调试与测试）。"""
        for _ in range(n):
            self.controller.tick()
            self.sim.step_once(force=True)
            self._step_counter += 1
        self._publish()

    def _publish(self) -> None:
        if not self._state_listeners:
            return
        try:
            snap = self.sim.snapshot()
        except Exception as exc:  # pragma: no cover
            self.log("error", "sim", f"状态快照失败: {exc}")
            return
        snap["motion"] = self.controller.state()
        snap["engine"] = {
            "control_hz": self.control_hz,
            "ui_hz": self.state_hz,
            "realtime": self.realtime,
            "running": self.running,
        }
        for fn in list(self._state_listeners):
            try:
                fn(snap)
            except Exception:
                pass

    # -------------------------------------------------------------- 订阅
    def add_state_listener(self, fn: Callable[[dict[str, Any]], None]) -> None:
        self._state_listeners.append(fn)

    def remove_state_listener(self, fn: Callable[[dict[str, Any]], None]) -> None:
        if fn in self._state_listeners:
            self._state_listeners.remove(fn)

    def add_tick_listener(self, fn: Callable[[int], None]) -> None:
        self._tick_listeners.append(fn)

    def remove_tick_listener(self, fn: Callable[[int], None]) -> None:
        if fn in self._tick_listeners:
            self._tick_listeners.remove(fn)

    def add_event_listener(self, fn: Callable[[dict[str, Any]], None]) -> None:
        self._event_listeners.append(fn)

    def remove_event_listener(self, fn: Callable[[dict[str, Any]], None]) -> None:
        if fn in self._event_listeners:
            self._event_listeners.remove(fn)

    # -------------------------------------------------------------- 事件
    def log(self, level: str, source: str, message: str, **extra: Any) -> None:
        evt = {
            "type": "log",
            "level": level,
            "source": source,
            "message": message,
            "sim_time": float(self.sim.data.time),
            "ts": time.time(),
        }
        evt.update(extra)
        self.events.append(evt)
        for fn in list(self._event_listeners):
            try:
                fn(evt)
            except Exception:
                pass

    def _on_controller_event(self, event: str, payload: dict[str, Any]) -> None:
        if event == "motion_error":
            self.log("error", "robot", payload.get("error", "运动失败"), code=payload.get("code"))
        elif event == "motion_start":
            self.log("info", "robot", f"开始运动：{payload.get('label')}")
        elif event == "motion_done":
            self.log("info", "robot", f"运动完成：{payload.get('label')}")
        elif event == "motion_stopped":
            self.log("warn", "robot", "运动已中断")
        elif event == "gripper":
            state = "闭合" if payload.get("opening_m", 0) < 0.005 else "张开"
            self.log("info", "robot", f"夹爪{state}（开口 {payload.get('opening_m', 0) * 1000:.0f} mm）")

    # ------------------------------------------------------------ 场景管理
    def rebuild_scene(self, scene: SceneSpec) -> None:
        with self._lock:
            self.controller.stop()
            self._stop_render_thread()   # 模型变了，渲染器必须在新线程里重建
            self.sim.rebuild_scene(scene)
            self.kin = Kinematics(self.sim.model)
            self.controller.kin = self.kin
            self.log("info", "scene", f"场景已重建：{scene.name}，物体 {len(scene.objects)} 个")

    def get_renderer(self) -> RGBDRenderer:
        """仅供单线程脚本/测试直接使用；服务进程请用 render_rgbd（专用线程）。"""
        if self.renderer is None:
            self.renderer = RGBDRenderer(self.sim.model)
        return self.renderer

    # ------------------------------------------------- 离屏渲染（专用线程）
    # OpenGL 上下文是线程绑定的：不能在不同 FastAPI 工作线程里轮流调用同一个
    # mujoco.Renderer，否则会出现黑图/0 检测。这里把所有渲染集中到一个线程。
    def camera_intrinsics(self, camera: str, width: int, height: int) -> dict[str, float]:
        import mujoco
        cid = mujoco.mj_name2id(self.sim.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        if cid < 0:
            raise KeyError(f"未知相机: {camera}")
        fovy_deg = float(self.sim.model.cam_fovy[cid])
        fy = (height / 2.0) / np.tan(np.deg2rad(fovy_deg) / 2.0)
        return {"fx": float(fy), "fy": float(fy), "cx": width / 2.0, "cy": height / 2.0,
                "width": width, "height": height, "fovy_deg": fovy_deg}

    def _start_render_thread(self) -> None:
        if self._render_thread is not None and self._render_thread.is_alive():
            return
        self._render_thread = threading.Thread(target=self._render_loop, name="mujoco-render",
                                               daemon=True)
        self._render_thread.start()

    def _render_loop(self) -> None:
        renderer = RGBDRenderer(self.sim.model)
        try:
            while True:
                job = self._render_queue.get()
                if job is None:
                    break
                camera, width, height, event, box = job
                with_depth = True
                if isinstance(box, dict) and "with_depth" in box:
                    with_depth = bool(box.pop("with_depth", True))
                try:
                    import mujoco
                    # 只在锁内拷贝物理状态，真正的 GL 渲染在锁外，避免卡住 100 Hz 控制环
                    with self.sim.lock:
                        data = mujoco.MjData(self.sim.model)
                        data.qpos[:] = self.sim.data.qpos
                        data.qvel[:] = self.sim.data.qvel
                        data.act[:] = self.sim.data.act
                        data.ctrl[:] = self.sim.data.ctrl
                        data.time = float(self.sim.data.time)
                        if self.sim.model.nmocap:
                            data.mocap_pos[:] = self.sim.data.mocap_pos
                            data.mocap_quat[:] = self.sim.data.mocap_quat
                        mujoco.mj_forward(self.sim.model, data)
                    rgb, depth = renderer.render(
                        data, camera, width, height, with_depth=with_depth)
                    cam_pos, cam_rot = renderer.camera_pose(data, camera)
                    box["result"] = {
                        "rgb": rgb, "depth": depth,
                        "intrinsics": renderer.intrinsics_for(camera, width, height),
                        "cam_pos": cam_pos, "cam_rot": cam_rot,
                        "camera": camera, "width": width, "height": height,
                    }
                except Exception as exc:  # pragma: no cover - 渲染失败要显式上报
                    box["error"] = exc
                finally:
                    event.set()
        finally:
            renderer.close()

    def render_rgbd(self, camera: str, width: int, height: int,
                    timeout: float = 30.0, *, with_depth: bool = True) -> dict[str, Any]:
        """取一帧真实 RGB-D；若拿到空帧/黑帧则重建渲染器重试一次，仍失败则显式报错。"""
        result: dict[str, Any] | None = None
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                result = self._render_once(camera, width, height, timeout, with_depth=with_depth)
            except Exception as exc:
                last_error = exc
                self._stop_render_thread()
                continue
            if self._frame_looks_valid(result, with_depth=with_depth):
                return result
            last_error = RuntimeError("渲染返回空帧/黑帧")
            self._stop_render_thread()   # 重建 GL 上下文与渲染器后再试
        raise RuntimeError(f"MuJoCo 离屏渲染连续失败：{last_error}")

    def _render_once(self, camera: str, width: int, height: int,
                     timeout: float, *, with_depth: bool = True) -> dict[str, Any]:
        # 启动线程仍需锁；等待渲染完成时释放锁，让多个请求可以排队进专用渲染线程
        with self._render_lock:
            self._start_render_thread()
            event = threading.Event()
            box: dict[str, Any] = {"with_depth": with_depth}
            self._render_queue.put((camera, width, height, event, box))
        if not event.wait(timeout):
            raise TimeoutError(f"MuJoCo 离屏渲染超时（{timeout:.0f} s）")
        if "error" in box:
            raise RuntimeError(f"MuJoCo 离屏渲染失败: {box['error']}")
        return box["result"]

    @staticmethod
    def _frame_looks_valid(result: dict[str, Any], *, with_depth: bool = True) -> bool:
        rgb = result.get("rgb")
        depth = result.get("depth")
        if rgb is None or getattr(rgb, "size", 0) == 0:
            return False
        # 全黑 RGB 说明这一帧没有渲染出任何东西（上下文/场景异常）
        if int(rgb.max()) == 0:
            return False
        if with_depth:
            if depth is None or getattr(depth, "size", 0) == 0:
                return False
            return np.isfinite(depth).any()
        return True

    def _stop_render_thread(self) -> None:
        with self._render_lock:
            if self._render_thread is not None and self._render_thread.is_alive():
                try:
                    self._render_queue.put_nowait(None)
                except Exception:
                    pass
                self._render_thread.join(timeout=3.0)
            self._render_thread = None
            if self.renderer is not None:
                self.renderer.close()
                self.renderer = None

    def reset(self) -> None:
        with self._lock:
            self.controller.stop()
            self.sim.reset(keep_objects=True)
            self.controller.gripper_target_m = 0.056
            self.log("info", "sim", "仿真已重置")

    def set_paused(self, paused: bool) -> None:
        self.sim.set_paused(paused)
        self.log("info", "sim", "仿真已暂停" if paused else "仿真已恢复")
