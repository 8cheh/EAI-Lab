"""仿真引擎：以固定控制频率推进 MuJoCo，并把状态广播给上层。

核心特性：
- 单一物理权威（100 Hz 物理循环，精确频率控制）；
- 物理与 OpenGL 离屏渲染锁解耦：渲染线程持有独立私有 ``_render_data``，仅在
  极短临界区（<0.05 ms）拷贝 ``qpos/qvel/mocap/ctrl``，锁外执行 ``mj_forward``
  与 OpenGL 渲染，彻底消除视觉采帧对 100 Hz 物理主循环的阻塞；
- 场景重建时向渲染线程投递平滑重载指令，无需杀线程；
- 维护 ``scene_revision`` 单调递增版本号，供前端精准同步 3D 模型。
"""
from __future__ import annotations

import queue
import threading
import time
from collections import deque
from typing import Any, Callable

import mujoco
import numpy as np

from ..kinematics.kinematics import Kinematics
from ..robot.controller import RobotController
from .renderer import RGBDRenderer, compute_camera_intrinsics, depth_to_pointcloud
from .robot_profile import RobotProfile
from .scene import SceneSpec
from .simulator import Simulator


class SimulationEngine:
    def __init__(
        self,
        scene: SceneSpec,
        *,
        profile: RobotProfile | None = None,
        control_hz: float = 100.0,
        physics_dt: float = 0.002,
        realtime: bool = True,
        state_hz: float = 30.0,
    ) -> None:
        self.sim = Simulator(
            scene,
            profile=profile,
            control_hz=control_hz,
            physics_dt=physics_dt,
            realtime=realtime,
        )
        self.kin = Kinematics(self.sim.model, profile=self.sim.profile, binding=self.sim.binding)
        self.controller = RobotController(self.sim, self.kin, control_hz=control_hz)
        self.renderer: RGBDRenderer | None = None
        self._render_queue: queue.Queue = queue.Queue(maxsize=16)
        self._render_thread: threading.Thread | None = None
        self._render_lock = threading.RLock()
        self.control_hz = control_hz
        self.state_hz = state_hz
        self.realtime = realtime
        self.scene_revision: int = 1
        self._debug_markers: dict[str, Any] = {}
        self._include_debug_contacts: bool = False
        self._thread: threading.Thread | None = None
        self._running = False
        self._tick_listeners: list[Callable[[int], None]] = []
        self._state_listeners: list[Callable[[dict[str, Any]], None]] = []
        self._event_listeners: list[Callable[[dict[str, Any]], None]] = []
        self._scene_listeners: list[Callable[[int], None]] = []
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
                self._dispatch_tick_listeners()
            if publish_every > 0 and self._step_counter % publish_every == 0:
                self._publish()

    def _dispatch_tick_listeners(self) -> None:
        for fn in list(self._tick_listeners):
            try:
                fn(self._step_counter)
            except Exception:
                pass

    def step_manual(self, n: int = 1) -> None:
        """手动推进（暂停时用于单步调试与测试）。"""
        for _ in range(n):
            self.controller.tick()
            self.sim.step_once(force=True)
            self._step_counter += 1
            self._dispatch_tick_listeners()
        self._publish()

    def set_debug_contacts_enabled(self, enabled: bool) -> None:
        self._include_debug_contacts = bool(enabled)

    def _publish(self) -> None:
        if not self._state_listeners:
            return
        try:
            snap = self.sim.snapshot(include_debug=self._include_debug_contacts)
        except Exception as exc:  # pragma: no cover
            self.log("error", "sim", f"状态快照失败: {exc}")
            return
        snap["scene_revision"] = self.scene_revision
        snap["server_ts"] = time.monotonic()
        snap["motion"] = self.controller.state()
        snap["engine"] = {
            "control_hz": self.control_hz,
            "ui_hz": self.state_hz,
            "realtime": self.realtime,
            "running": self.running,
        }
        if self._debug_markers:
            snap["debug_markers"] = dict(self._debug_markers)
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

    def add_scene_listener(self, fn: Callable[[int], None]) -> None:
        self._scene_listeners.append(fn)

    def remove_scene_listener(self, fn: Callable[[int], None]) -> None:
        if fn in self._scene_listeners:
            self._scene_listeners.remove(fn)

    def _notify_scene_changed(self) -> None:
        rev = self.scene_revision
        for fn in list(self._scene_listeners):
            try:
                fn(rev)
            except Exception:
                pass

    def set_debug_marker(self, key: str, value: Any) -> None:
        with self._lock:
            self._debug_markers[key] = value
            payload = {"type": "debug", "markers": dict(self._debug_markers), "ts": time.time()}
        for fn in list(self._event_listeners):
            try:
                fn(payload)
            except Exception:
                pass

    def clear_debug_marker(self, key: str) -> None:
        with self._lock:
            if key not in self._debug_markers:
                return
            self._debug_markers.pop(key, None)
            payload = {"type": "debug", "markers": dict(self._debug_markers), "ts": time.time()}
        for fn in list(self._event_listeners):
            try:
                fn(payload)
            except Exception:
                pass

    def debug_markers(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._debug_markers)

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
    def rebuild_scene(self, scene: SceneSpec, *, profile: RobotProfile | None = None) -> None:
        with self._lock:
            self.controller.stop()
            self.sim.rebuild_scene(scene, profile=profile)
            self.kin = Kinematics(self.sim.model, profile=self.sim.profile, binding=self.sim.binding)
            self.controller.kin = self.kin
            self.controller.gripper_target_m = self.controller.max_gripper_open_m
            self._reload_render_model(self.sim.model)
            self.scene_revision += 1
            self.log("info", "scene", f"场景已重建：{scene.name}，物体 {len(scene.objects)} 个")
        self._notify_scene_changed()

    def notify_scene_updated(self) -> int:
        """热更新目标区位姿/半径等场景元信息后递增 scene_revision 并广播 scene_model。"""
        with self._lock:
            self.scene_revision += 1
            rev = self.scene_revision
        self._notify_scene_changed()
        return rev

    def load_robot(self, profile: RobotProfile, scene: SceneSpec | None = None) -> None:
        target_scene = scene if scene is not None else self.sim.scene
        self.rebuild_scene(target_scene, profile=profile)
        self.log("info", "robot", f"已切换机器人模型：{profile.name}（{profile.dof} 自由度）")

    def get_renderer(self) -> RGBDRenderer:
        """仅供单线程脚本/测试直接使用；服务进程请用 render_rgbd（专用线程）。"""
        if self.renderer is None:
            self.renderer = RGBDRenderer(self.sim.model)
        elif self.renderer.model is not self.sim.model:
            self.renderer.update_model(self.sim.model)
        return self.renderer

    # ------------------------------------------------- 离屏渲染（锁解耦专用线程）
    def camera_intrinsics(self, camera: str, width: int, height: int) -> dict[str, Any]:
        with self.sim.lock:
            cid = mujoco.mj_name2id(self.sim.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
            if cid < 0:
                raise KeyError(f"未知相机: {camera}")
            return compute_camera_intrinsics(self.sim.model, cid, width, height)

    def _start_render_thread(self) -> None:
        if self._render_thread is not None and self._render_thread.is_alive():
            return
        self._render_thread = threading.Thread(
            target=self._render_loop,
            name="mujoco-render",
            daemon=True,
        )
        self._render_thread.start()

    def _reload_render_model(self, new_model: mujoco.MjModel) -> None:
        """向渲染线程平滑投递模型切换指令；若渲染线程未运行则只清理本地缓存。"""
        with self._render_lock:
            if self.renderer is not None:
                self.renderer.close()
                self.renderer = None
            if self._render_thread is None or not self._render_thread.is_alive():
                return
            event = threading.Event()
            box: dict[str, Any] = {}
            self._render_queue.put(("rebuild", new_model, event, box))
            if not event.wait(5.0):
                # 兜底：极端情况下线程无响应则重启
                self._stop_render_thread()

    def _copy_sim_state_for_render(
        self,
        expected_model: mujoco.MjModel,
        render_data: mujoco.MjData,
    ) -> mujoco.MjModel:
        """在极短 sim.lock 内拷贝物理状态到私有 MjData（典型耗时 <0.05 ms）。"""
        with self.sim.lock:
            if self.sim.model is not expected_model:
                # 极少数并发窗口下模型已更新，返回新模型让渲染线程同步切换
                return self.sim.model
            src = self.sim.data
            render_data.time = src.time
            render_data.qpos[:] = src.qpos
            render_data.qvel[:] = src.qvel
            if expected_model.nmocap > 0:
                render_data.mocap_pos[:] = src.mocap_pos
                render_data.mocap_quat[:] = src.mocap_quat
            if expected_model.nu > 0:
                render_data.ctrl[:] = src.ctrl
            if expected_model.na > 0:
                render_data.act[:] = src.act
            return expected_model

    def _render_loop(self) -> None:
        cur_model = self.sim.model
        renderer = RGBDRenderer(cur_model)
        render_data = mujoco.MjData(cur_model)
        try:
            while True:
                job = self._render_queue.get()
                if job is None:
                    break
                kind = job[0]
                if kind == "rebuild":
                    _, new_model, event, box = job
                    try:
                        cur_model = new_model
                        renderer.update_model(cur_model)
                        render_data = mujoco.MjData(cur_model)
                    except Exception as exc:  # pragma: no cover
                        box["error"] = exc
                    finally:
                        event.set()
                    continue

                if kind == "render":
                    _, req, event, box = job
                    try:
                        latest_model = self._copy_sim_state_for_render(cur_model, render_data)
                        if latest_model is not cur_model:
                            cur_model = latest_model
                            renderer.update_model(cur_model)
                            render_data = mujoco.MjData(cur_model)
                            self._copy_sim_state_for_render(cur_model, render_data)

                        # 锁外完成正运动学与 OpenGL 离屏渲染，100 Hz 物理主循环完全不被阻塞！
                        mujoco.mj_forward(cur_model, render_data)
                        out = renderer.render_bundle(
                            render_data,
                            camera=req["camera"],
                            width=req["width"],
                            height=req["height"],
                            with_rgb=req.get("with_rgb", True),
                            with_depth=req.get("with_depth", True),
                            with_segmentation=req.get("with_segmentation", False),
                            scene_option=req.get("scene_option"),
                        )
                        out["sim_time"] = float(render_data.time)
                        box["result"] = out
                    except Exception as exc:  # pragma: no cover
                        box["error"] = exc
                    finally:
                        event.set()
        finally:
            renderer.close()

    def _submit_render(self, req: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
        # 启动线程与入队持锁；等待渲染完成时释放锁，允许多个请求并发排队进专用渲染线程
        with self._render_lock:
            self._start_render_thread()
            event = threading.Event()
            box: dict[str, Any] = {}
            self._render_queue.put(("render", req, event, box))
        if not event.wait(timeout):
            raise TimeoutError(f"MuJoCo 离屏渲染超时（{timeout:.0f} s）")
        if "error" in box:
            raise RuntimeError(f"MuJoCo 离屏渲染失败: {box['error']}")
        return box["result"]

    def render_rgbd(
        self,
        camera: str,
        width: int,
        height: int,
        timeout: float = 30.0,
        *,
        with_depth: bool = True,
    ) -> dict[str, Any]:
        """取一帧真实 RGB-D；若拿到空帧/黑帧则重建渲染器重试一次，仍失败则显式报错。"""
        req = {
            "camera": camera,
            "width": int(width),
            "height": int(height),
            "with_rgb": True,
            "with_depth": bool(with_depth),
            "with_segmentation": False,
        }
        last_error: Exception | None = None
        for _attempt in range(2):
            try:
                result = self._submit_render(req, timeout)
            except Exception as exc:
                last_error = exc
                self._stop_render_thread()
                continue
            if self._frame_looks_valid(result, with_depth=with_depth):
                return result
            last_error = RuntimeError("渲染返回空帧/黑帧")
            self._stop_render_thread()
        raise RuntimeError(f"MuJoCo 离屏渲染连续失败：{last_error}")

    def render_rgb(
        self,
        camera: str,
        width: int,
        height: int,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        """仅渲染 RGB 通道（供低延迟实时视频预览流，省去深度通道开销）。"""
        req = {
            "camera": camera,
            "width": int(width),
            "height": int(height),
            "with_rgb": True,
            "with_depth": False,
            "with_segmentation": False,
        }
        last_error: Exception | None = None
        for _attempt in range(2):
            try:
                res = self._submit_render(req, timeout)
            except Exception as exc:
                last_error = exc
                self._stop_render_thread()
                continue
            rgb = res.get("rgb")
            if rgb is not None and getattr(rgb, "size", 0) > 0 and int(rgb.max()) > 0:
                return res
            last_error = RuntimeError("RGB 渲染返回空帧/黑帧")
            self._stop_render_thread()
        raise RuntimeError(f"MuJoCo RGB 渲染连续失败：{last_error}")

    def render_segmentation(
        self,
        camera: str,
        width: int,
        height: int,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        """渲染实例分割掩膜（geom id + objtype），附带语义角色标签映射。"""
        req = {
            "camera": camera,
            "width": int(width),
            "height": int(height),
            "with_rgb": False,
            "with_depth": False,
            "with_segmentation": True,
        }
        res = self._submit_render(req, timeout)
        seg = res["segmentation"]
        unique_gids = [int(g) for g in np.unique(seg[:, :, 0]) if int(g) >= 0]
        labels: dict[int, dict[str, Any]] = {}
        with self.sim.lock:
            roles = self.sim.binding.geom_roles
            obj_ids = self.sim.binding.geom_object_id
            for gid in unique_gids:
                gname = (
                    mujoco.mj_id2name(self.sim.model, mujoco.mjtObj.mjOBJ_GEOM, gid)
                    or f"geom{gid}"
                )
                bid = int(self.sim.model.geom_bodyid[gid]) if gid < self.sim.model.ngeom else 0
                bname = (
                    mujoco.mj_id2name(self.sim.model, mujoco.mjtObj.mjOBJ_BODY, bid)
                    or f"body{bid}"
                )
                labels[gid] = {
                    "geom": gname,
                    "body": bname,
                    "role": roles.get(gid, "decor"),
                    "object_id": obj_ids.get(gid),
                }
        res["labels"] = labels
        return res

    def render_pointcloud(
        self,
        camera: str,
        width: int,
        height: int,
        *,
        stride: int = 2,
        max_depth: float = 3.0,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        """渲染 RGB-D 并直接反投影为世界系降采样彩色点云。"""
        frame = self.render_rgbd(camera, width, height, timeout=timeout)
        pc = depth_to_pointcloud(
            frame["depth"],
            frame["rgb"],
            frame["intrinsics"],
            frame["cam_pos"],
            frame["cam_rot"],
            stride=stride,
            max_depth=max_depth,
        )
        pc["camera"] = camera
        pc["width"] = frame["width"]
        pc["height"] = frame["height"]
        pc["intrinsics"] = frame["intrinsics"]
        pc["sim_time"] = frame.get("sim_time", 0.0)
        return pc

    @staticmethod
    def _frame_looks_valid(result: dict[str, Any], *, with_depth: bool = True) -> bool:
        rgb = result.get("rgb")
        depth = result.get("depth")
        if rgb is None or getattr(rgb, "size", 0) == 0:
            return False
        if int(rgb.max()) == 0:
            return False
        if with_depth:
            if depth is None or getattr(depth, "size", 0) == 0:
                return False
            return bool(np.isfinite(depth).any())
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
            self.controller.gripper_target_m = self.controller.max_gripper_open_m
            self.log("info", "sim", "仿真已重置")

    def set_paused(self, paused: bool) -> None:
        self.sim.set_paused(paused)
        self.log("info", "sim", "仿真已暂停" if paused else "仿真已恢复")
